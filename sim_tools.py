"""Integrated calibration, comparison-against-live, and day/span ranking tools for POB."""
#!/usr/bin/env python3
"""Rank the days of simulator runs by result and by peak, two ways.

  python day_rank.py --whole runs_whole/base --fresh runs_fresh --csv days.csv

--whole  ONE run over all the days, never stopped (the balance carries from day to day),
         or a folder of longer pieces (weeks or months, from `sim_many.py --split-days 7`), put end to end.
--fresh  a folder of runs, one per day, each started with the starting balance
         (what `sim_many.py --split-days 1` writes).
Either one may be left out.

For every day and each of the two balances (live = the simulated wallet, paper = the bot's paper book):
  start   the balance when the day began
  end     the balance when it ended
  pnl     end - start, in dollars and as a share of start
  peak    the highest balance inside the day, as a share of start
  low     the lowest balance inside the day, as a share of start
  wins, losses, win %   bets opened that day that made money and that lost money (--kinds EV: regular bets only)
Good days: pnl above zero. Bad days: pnl below zero.

--span 4h (or 15m, 1h, 12h, 7d, 2w, any length) makes every line that long instead of a day; --anchor says
where the spans are counted from. A span shorter than a minute has nothing to read: equity.csv is by the minute.
With --fresh, a run no longer than the span is one line; a longer run is cut into spans inside itself
(its first span starts at the starting balance, the next ones where the span before ended).

Options you can change: --day-start HH:MM (UTC; when a day begins), --side live|paper|both,
--good-pct X (a day is good above +X %, bad below -X %; 0 as it comes), --csv FILE (every number, to keep).
It reads equity.csv, summary.json and trades.csv of each run. It needs nothing but Python.
"""
import argparse, csv, datetime as dt, json, os, sys

UTC = dt.timezone.utc


def ts(s):
    s = s.strip().replace("Z", "+00:00")
    d = dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.timestamp()


SPAN = 86400.0          # --span: the length of one line (a day as it comes)
ANCHOR = 0.0            # --anchor: a moment a span begins at (spans are counted from it, both ways)


def length(s):
    """'1d', '4h', '15m', '90s', '2w', or a plain number of seconds."""
    s = s.strip().lower()
    unit = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
    if s[-1] in unit:
        return float(s[:-1]) * unit[s[-1]]
    return float(s)


def day_of(t, shift):
    """The name of the span a moment is in: the moment the span began."""
    a = ANCHOR + shift
    t0 = a + ((t - a) // SPAN) * SPAN
    d = dt.datetime.fromtimestamp(t0, UTC)
    return d.strftime("%Y-%m-%d") if SPAN % 86400 == 0 and (t0 % 86400) == 0 else d.strftime("%Y-%m-%d %H:%M")


def equity(run):
    rows = []
    with open(os.path.join(run, "equity.csv"), newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((ts(r["time"]), float(r["paper_equity"]), float(r["live_equity"])))
            except (KeyError, ValueError):
                continue
    return rows


def summary(run):
    try:
        with open(os.path.join(run, "summary.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def bets_by_day(run, shift):
    out = {}
    p = os.path.join(run, "trades.csv")
    if not os.path.exists(p):
        return out
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        col = next((c for c in (rd.fieldnames or []) if c.lower() in
                    ("time", "timestamp", "opened_at", "entry_time", "open_time", "ts")), None)
        if col is None:
            return out
        for r in rd:
            v = r[col]
            try:
                t = float(v) if v.replace(".", "", 1).isdigit() else ts(v)
                if t > 1e12:
                    t /= 1000.0
            except ValueError:
                continue
            d = day_of(t, shift)
            out[d] = out.get(d, 0) + 1
    return out


KINDS = None            # --kinds: which bets are counted as wins and losses (by opened_by); None: all


def wins_by_day(run, shift):
    """{day: {"paper": [wins, losses], "live": [wins, losses]}}, a bet counted on the day it was opened.
    A win is a bet whose result is above zero, a loss one below zero; a bet with no live copy is not a live bet."""
    out = {}
    p = os.path.join(run, "trades.csv")
    if not os.path.exists(p):
        return out
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if KINDS and (r.get("opened_by") or "").upper() not in KINDS:
                continue
            try:
                d = day_of(ts(r["entry_time"]), shift)
            except (KeyError, ValueError):
                continue
            o = out.setdefault(d, {"paper": [0, 0, 0.0, 0.0], "live": [0, 0, 0.0, 0.0]})
            for side, col in (("paper", "paper_profit_loss"), ("live", "live_profit_loss")):
                try:
                    v = float(r.get(col) or (r.get("profit_loss") if side == "paper" else "") or 0)
                except ValueError:
                    continue
                if v > 0:
                    o[side][0] += 1
                    o[side][2] += v
                elif v < 0:
                    o[side][1] += 1
                    o[side][3] -= v
    return out


def put_wins(line, wl):
    for side in ("paper", "live"):
        w, l, won, lost = wl.get(side, [0, 0, 0.0, 0.0])
        line[side].update({"wins": w, "losses": l, "net": w - l, "win_pct": 100.0 * w / (w + l) if w + l else 0.0,
                           "won_usd": won, "lost_usd": lost, "net_usd": won - lost})


def stats(vals, start):
    end, hi, lo = vals[-1], max(vals + [start]), min(vals + [start])
    pct = lambda x: 100.0 * (x / start - 1.0) if start > 0 else 0.0
    return {"start": start, "end": end, "pnl": end - start, "pnl_pct": pct(end),
            "peak": hi, "peak_pct": pct(hi), "low": lo, "low_pct": pct(lo)}


def whole_days(run, shift):
    """One line a day out of one long run: the day starts from the balance the day before ended on."""
    rows, s = equity(run), summary(run)
    t0 = ts(s["from"]) if s.get("from") else rows[0][0]
    bets, days, last = bets_by_day(run, shift), {}, {}
    wl = wins_by_day(run, shift)
    before = [r for r in rows if r[0] < t0]
    carry = {"paper": before[-1][1] if before else rows[0][1], "live": before[-1][2] if before else rows[0][2]}
    by = {}
    for t, p, l in rows:
        if t >= t0:
            by.setdefault(day_of(t, shift), []).append((p, l))
    for d in sorted(by):
        line = {"day": d, "bets": bets.get(d, "")}
        for i, side in enumerate(("paper", "live")):
            vals = [v[i] for v in by[d]]
            line[side] = stats(vals, carry[side])
            carry[side] = vals[-1]
        put_wins(line, wl.get(d, {}))
        days[d] = line
    return days


def span_of(run):
    s, rows = summary(run), equity(run)
    if not rows:
        return None
    t0 = ts(s["from"]) if s.get("from") else rows[0][0]
    t1 = ts(s["to"]) if s.get("to") else rows[-1][0]
    return t0, t1


def whole_chain(path, shift):
    """One run, or a folder of longer runs (weeks, months: `sim_many.py --split-days 7`) put end to end:
    each piece began with the starting balance, so its dollars are scaled to begin where the piece before ended."""
    if os.path.exists(os.path.join(path, "equity.csv")):
        return whole_days(path, shift)
    runs = []
    for name in sorted(os.listdir(path)):
        run = os.path.join(path, name)
        if os.path.exists(os.path.join(run, "equity.csv")) and not summary(run).get("error", True if not summary(run) else None):
            sp = span_of(run)
            if sp:
                runs.append((sp[0], run))
    days, x = {}, {"paper": 1.0, "live": 1.0}
    for _, run in sorted(runs):
        part = whole_days(run, shift)
        for d in sorted(part):
            for side in ("paper", "live"):
                for c in ("start", "end", "pnl", "peak", "low"):
                    part[d][side][c] *= x[side]
            days[d] = part[d]
        if part:
            first, last = part[min(part)], part[max(part)]
            for side in ("paper", "live"):
                if first[side]["start"] > 0:
                    x[side] = last[side]["end"] / (first[side]["start"] / x[side])
    return days


def fresh_days(folder, shift):
    """One line a run: every run began with the starting balance."""
    days = {}
    for name in sorted(os.listdir(folder)):
        run = os.path.join(folder, name)
        if not os.path.exists(os.path.join(run, "equity.csv")):
            continue
        s = summary(run)
        if not s or s.get("error"):
            print(f"  left out (no result, or an error): {name}", file=sys.stderr)
            continue
        rows = equity(run)
        if not rows:
            continue
        t0 = ts(s["from"]) if s.get("from") else rows[0][0]
        span = (ts(s["to"]) - t0) if s.get("to") else rows[-1][0] - t0
        if span > SPAN * 1.01:                         # the run is longer than one span: cut inside it
            for d, line in whole_days(run, shift).items():   # (its first span starts at the starting balance)
                line["run"] = name
                days[d] = line
            continue
        d = day_of(t0 + 1.0, shift)
        inside = [r for r in rows if r[0] >= t0] or rows
        line = {"day": d, "bets": sum(bets_by_day(run, shift).values()) or "", "run": name}
        for i, side in enumerate(("paper", "live")):
            line[side] = stats([r[1 + i] for r in inside], rows[0][1 + i])
        tot = {"paper": [0, 0, 0.0, 0.0], "live": [0, 0, 0.0, 0.0]}
        for v in wins_by_day(run, shift).values():
            for side in tot:
                for i in range(4):
                    tot[side][i] += v[side][i]
        put_wins(line, tot)
        days[d] = line
    return days


SPAN_NAME = "1d"


def show(title, days, side, good_pct):
    L = [d for d in days.values() if side in d]
    if not L:
        return
    good = [d for d in L if d[side]["pnl_pct"] > good_pct]
    bad = [d for d in L if d[side]["pnl_pct"] < -good_pct]
    flat = len(L) - len(good) - len(bad)
    print(f"\n=== {title} | {side} | {len(L)} spans of {SPAN_NAME}: {len(good)} good, {len(bad)} bad, {flat} neither ===")

    def table(name, rows, key):
        print(f"\n{name}")
        print("  #  from              start       end       pnl $    pnl %   peak %    low %  wins losses   net  win %    won $   lost $")
        for n, d in enumerate(sorted(rows, key=key, reverse=True), 1):
            x = d[side]
            print(f"{n:3d}  {d['day']:<16} {x['start']:9.2f} {x['end']:9.2f} {x['pnl']:+10.2f} {x['pnl_pct']:+7.1f}% "
                  f"{x['peak_pct']:+7.1f}% {x['low_pct']:+7.1f}% {x['wins']:5d} {x['losses']:6d} {x['net']:+5d} {x['win_pct']:5.1f}% {x['won_usd']:8.2f} {x['lost_usd']:8.2f}")

    table("Every span by result (pnl %, best first)", L, lambda d: d[side]["pnl_pct"])
    table("Every span by peak (highest point inside the day over its start, best first)", L,
          lambda d: d[side]["peak_pct"])
    table("Every span by share of bets won (best first)", L, lambda d: d[side]["win_pct"])
    table("Net-win spans: more bets won than lost, by net wins (most first)",
          [d for d in L if d[side]["net"] > 0], lambda d: d[side]["net"])
    table("Net-loss spans: more bets lost than won, by net losses (most first)",
          [d for d in L if d[side]["net"] < 0], lambda d: -d[side]["net"])
    table("Level spans: as many won as lost", [d for d in L if d[side]["net"] == 0], lambda d: d[side]["pnl_pct"])
    table("Every span by dollars won on winning bets minus dollars lost on losing bets (best first)", L,
          lambda d: d[side]["net_usd"])
    print("\nGood spans: " + (", ".join(d["day"] for d in sorted(good, key=lambda d: -d[side]["pnl_pct"])) or "none"))
    print("Bad spans:  " + (", ".join(d["day"] for d in sorted(bad, key=lambda d: d[side]["pnl_pct"])) or "none"))


def day_rank_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--whole", help="one run's folder: all the days in one piece")
    ap.add_argument("--fresh", help="a folder of one-day runs, each from the starting balance")
    ap.add_argument("--day-start", default="00:00", help="HH:MM UTC, when a day begins (00:00)")
    ap.add_argument("--side", default="both", choices=("live", "paper", "both"))
    ap.add_argument("--good-pct", type=float, default=0.0, help="good above +X %%, bad below -X %% (0)")
    ap.add_argument("--span", default="1d", help="the length of one line: 1d, 12h, 4h, 1h, 15m, 7d, 2w, ... (1d)")
    ap.add_argument("--anchor", help="a date or moment (UTC) a span begins at, e.g. 2026-02-09 for weeks from a Monday")
    ap.add_argument("--csv", help="write every number to this file")
    ap.add_argument("--kinds", help="count wins and losses of these bets only, by opened_by: EV, LONGSHOT, ... (all)")
    a = ap.parse_args(argv)
    if not a.whole and not a.fresh:
        ap.error("give --whole, --fresh, or both")
    global KINDS, SPAN, ANCHOR
    global SPAN_NAME
    SPAN_NAME = a.span
    SPAN = length(a.span)
    if SPAN <= 0:
        ap.error("--span must be longer than nothing")
    if a.anchor:
        ANCHOR = ts(a.anchor)
    KINDS = {k.strip().upper() for k in a.kinds.split(",")} if a.kinds else None
    h, m = a.day_start.split(":")
    shift = int(h) * 3600 + int(m) * 60
    sides = ("live", "paper") if a.side == "both" else (a.side,)
    sets = []
    if a.whole:
        sets.append(("whole", "Never stopped: one run, the balance carries over", whole_chain(a.whole, shift)))
    if a.fresh:
        sets.append(("fresh", "Fresh start: each day from the starting balance", fresh_days(a.fresh, shift)))
    for _, title, days in sets:
        for side in sides:
            show(title, days, side, a.good_pct)
    if len(sets) == 2:
        w, f = sets[0][2], sets[1][2]
        for side in sides:
            both = sorted(set(w) & set(f))
            flip = [d for d in both if (w[d][side]["pnl"] > 0) != (f[d][side]["pnl"] > 0)]
            print(f"\n=== The two measures side by side | {side} | {len(both)} spans in both ===")
            print("Spans good in one and bad in the other: " + (", ".join(flip) or "none"))
    if a.csv:
        cols = ["start", "end", "pnl", "pnl_pct", "peak", "peak_pct", "low", "low_pct", "wins", "losses", "net", "win_pct",
                "won_usd", "lost_usd", "net_usd"]
        with open(a.csv, "w", newline="") as fo:
            wr = csv.writer(fo)
            wr.writerow(["measure", "day", "side", "bets"] + cols)
            for key, _, days in sets:
                for d in sorted(days):
                    for side in ("live", "paper"):
                        wr.writerow([key, d, side, days[d]["bets"]] + [round(days[d][side][c], 4) for c in cols])
        print(f"\nwrote {a.csv}")




# ==== report
#!/usr/bin/env python3
"""Read runs back.

  python sim_report.py runs                         every run, best first (by what the live copies made per dollar; paper
                                                    when live wasn't simulated)
  python sim_report.py runs --by paper_per_dollar
  python sim_report.py runs/base --against 15m-trades.csv     the run's bets against the bot's own record of those days:
                                                    the first check before any run is trusted"""
import argparse
import csv
import json
import os
import sys


def load_run_summary(run):
    p = os.path.join(run, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def table(folder, by, parts=False):
    rows = []
    for name in sorted(os.listdir(folder)):
        if "@" in name and not parts:                  # a part of a split run: its version's joined row stands for it
            continue
        s = load_run_summary(os.path.join(folder, name))
        if s and "paper" in s:
            rows.append(s)
    if not rows:
        print(f"no runs with a summary under {folder}")
        return 1

    def key(s):
        sec, _, field = by.partition("_")
        v = (s.get(sec) or {}).get(field)
        if v is None and sec == "live":
            v = (s.get("paper") or {}).get(field)
        return -1e18 if v is None else v

    rows.sort(key=key, reverse=True)
    for s in rows:
        pa, li = s["paper"], s["live"]
        line = (f"{s['name']}: paper {pa['bets']:g} bets, won {pa['won']:g}, {pa['result']:+,.2f} "
                f"({(pa['per_dollar'] or 0):+.1%} a dollar), balance {pa['balance']:,.2f}"
                + (f" (x{pa['growth']:g} over {len(s['parts'])} parts)" if s.get("parts") else ""))
        if li.get("simulated"):
            f1 = li.get("first_orders_filled") or [0, 0]
            line += (f" | live {li['bets']:g} bets, {li['result']:+,.2f} ({(li['per_dollar'] or 0):+.1%}), wallet and open "
                     f"{li['equity']:,.2f}, fees {li['fees']:,.2f}, paid {li['paid_over_paper_cents']}c over paper, "
                     f"first orders filled {f1[0]:g} of {f1[1]:g}, typical answer {li.get('answer_ms_median')} ms")
        cy = s.get("cycles")
        if cy:
            line += " | cycles " + ", ".join(f"{k}: {v['withdrawals']} withdrawals, {v['blown']} blown, {v['starts_a_day']:+.2f} starts a day"
                                             for k, v in cy.items())
        if s.get("error") or s.get("network_tries") or s.get("unanswered_requests"):
            line += f" | CHECK: error={s.get('error')} network tries={s.get('network_tries')} unanswered={s.get('unanswered_requests')}"
        print(line)
    return 0


def read_trades(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig", errors="replace")))
    out = {}
    for r in rows:
        kind = (r.get("opened_by") or "EV").strip().upper() or "EV"
        px = r.get("paper_entry_price") or r.get("entry_price")
        pl = r.get("paper_profit_loss") or r.get("profit_loss")
        amt = r.get("paper_amount_usd") or r.get("amount_usd")
        try:
            out[(r["market_slug"], kind if kind != "REGULAR" else "EV")] = dict(side=(r.get("side") or "").upper(), px=float(px), pl=float(pl or 0),
                                                                                amt=float(amt or 0))
        except (TypeError, ValueError, KeyError):
            continue
    return out


def against(run, real_path, kinds):
    sim = read_trades(os.path.join(run, "trades.csv"))
    real = read_trades(real_path)
    s = load_run_summary(run)
    lo, hi = s["from"][:19], s["to"][:19]
    import datetime as dt
    t0 = dt.datetime.fromisoformat(lo).replace(tzinfo=dt.timezone.utc).timestamp()
    t1 = dt.datetime.fromisoformat(hi).replace(tzinfo=dt.timezone.utc).timestamp()

    def inside(slug):
        try:
            return t0 <= int(slug.rsplit("-", 1)[1]) < t1
        except (ValueError, IndexError):
            return False

    sim = {k: v for k, v in sim.items() if k[1] in kinds and inside(k[0])}
    real = {k: v for k, v in real.items() if k[1] in kinds and inside(k[0])}
    both = sorted(set(sim) & set(real))
    same_side = [k for k in both if sim[k]["side"] == real[k]["side"]]
    print(f"windows from {lo} to {hi}, bets opened by {', '.join(sorted(kinds))}")
    print(f"  the bot's record: {len(real)} bets; the run: {len(sim)}; in both: {len(both)}, same side in {len(same_side)}")
    print(f"  only in the bot's record: {len(set(real) - set(sim))}; only in the run: {len(set(sim) - set(real))}")
    if same_side:
        d = sorted(abs(sim[k]["px"] - real[k]["px"]) for k in same_side)
        same_res = sum(1 for k in same_side if (sim[k]["pl"] > 0) == (real[k]["pl"] > 0))
        print(f"  entry price, run against record: same to the cent in {sum(1 for x in d if x < 0.005)}, median gap {100 * d[len(d) // 2]:.1f}c, "
              f"worst {100 * d[-1]:.1f}c; same result (won/lost) in {same_res} of {len(same_side)}")
    rr = sum(v["pl"] for v in real.values()) / max(1e-9, sum(v["amt"] for v in real.values()))
    sr = sum(v["pl"] for v in sim.values()) / max(1e-9, sum(v["amt"] for v in sim.values()))
    print(f"  per dollar staked: record {rr:+.1%}, run {sr:+.1%}")
    for k in sorted(set(real) - set(sim))[:8]:
        print(f"    record only: {k[0]} {real[k]['side']} at {real[k]['px']}")
    for k in sorted(set(sim) - set(real))[:8]:
        print(f"    run only:    {k[0]} {sim[k]['side']} at {sim[k]['px']}")
    return 0


def report_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="the runs folder, or one run's folder with --against")
    ap.add_argument("--by", default="live_per_dollar", help="what to sort by: live_per_dollar, paper_per_dollar, live_result, paper_balance, ...")
    ap.add_argument("--parts", action="store_true", help="list the parts of split runs too")
    ap.add_argument("--against", metavar="TRADES.csv", help="the bot's own trades export for the same days")
    ap.add_argument("--kinds", default="EV", help="which bets to compare, by opened_by (comma separated)")
    a = ap.parse_args(argv)
    if a.against:
        return against(a.path, a.against, set(k.strip().upper() for k in a.kinds.split(",")))
    return table(a.path, a.by, a.parts)




# ==== calibrate
#!/usr/bin/env python3
"""The [latency] settings from your bot's own log: how long Polymarket really took to answer your orders.

  python sim_calibrate.py logs/app.log [more logs ...]            prints the settings to paste into settings.toml
  python sim_calibrate.py logs/app.log --write latency.toml       ... and writes them to a file sim_run.py can take
                                                                  (--settings base.toml --settings latency.toml)
  python sim_calibrate.py logs/app.log --since 2026-12-14T08:13   only the orders from that moment (UTC) on. Polymarket
                                                                  changed its matching engine on 14 December 2026 (NEX):
                                                                  orders before it waited inside another engine
  python sim_calibrate.py logs/app.log --outages                  the times your log says Polymarket was not there
                                                                  (HTTP 425, 502, 503, failed connections), as [outages]
                                                                  settings and as --outage flags that replay them
  python sim_calibrate.py --signals logs/signals.csv              (2.1) the bot's passes from its own signals file: how far
                                                                  apart they are, how often a pass waits on a read of the
                                                                  network and how long that read takes (latency.rest_ms),
                                                                  the pass's own work, and the pass at each window's open
  python sim_calibrate.py --think RUN [RUN ...]                   (2.4) the [think] settings (what the bot's own code costs
                                                                  per message, per wake and per timer) from simulator runs
                                                                  made on THIS machine. Make the run alone, with
                                                                  --set think.mode=zero --set feeds.path_spread_ms=3
                                                                  (no cost charged while measuring, the copies apart)
  python sim_calibrate.py --hop                                   (2.4) think.hop_us: how long a hand-over from a thread
                                                                  with a loop of its own to the main loop takes here
  python sim_calibrate.py --feeds logs/app.log [--run RUN]        (2.4) the bot's FEED DELAY summary lines (its
                                                                  inputs.delay_log) as [feeds] settings: address_ms,
                                                                  connection_ms, path_spread_ms; with --run (a simulator
                                                                  run on your data) also binance_ms and book_ms
What it reads: the SPEED lines (one per fill-and-kill order: net ... ms, FILLED or REJECTED) and the "Polymarket
answered in N ms" lines (orders sent through the Python client), with the market name of the bet they belong to. It
reads numbers only: no address, key or order id is read or printed.

How the settings come out of it
  there and back   orders refused at the door (balance) are answered without any wait: their typical answer time is
                   your server's distance to Polymarket and back plus its checks  ->  net_out_ms, net_back_ms, front_ms
  the hold         not measured: Polymarket's own number (taker_hold_ms). The tool only warns when your fastest fill
                   is quicker than the hold would allow
  the wait         what is left of each answer time after "there and back" and the hold: the wait inside Polymarket.
                   Kept as it was measured (a table of its 0%, 10%, ... 100% points) rather than squeezed into a formula,
                   one table per kind of order:
                     <minutes>m_mid          orders above wait_low_price (the regular bets)
                     <minutes>m_low          orders at or under it (long shots)
                     ..._again               an order sent within wait_again_s of the one before on the same market
                                             (a retry: in your Dec 4-6 logs these were answered faster)
                   A kind with fewer than --min orders gets no table (the simulator then uses the nearest one it has)."""
import argparse
import collections
import datetime as dt
import json
import re
import statistics
import sys

SPEED = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] SPEED \[(\w+) (\w+) @([\d.]+) (\w+)\]: .*?net ([\d.]+)ms .*?\(presigned=\w+, (\w+)\)")
ANSWER = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] .*?placing (\w+) limit order for [\d.]+ shares @ ([\d.]+) .*?answered in (\d+) ms")
SLUG = re.compile(r"-updown-(\d+)m-(\d+)")
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]")
HTTP = re.compile(r"HTTP (\d{3}) - ([^\[]{0,90})")
BROKEN = re.compile(r"transport error|transport_error|timed out|error sending request|connection (?:was )?(?:refused|reset|closed)", re.I)
FEED = re.compile(r"WS [Ee]rror|WS reconnecting|Market discovery error|market lookup error")
POINTS = 11


def stamp(s):
    return dt.datetime.fromisoformat(s.replace(" ", "T")).replace(tzinfo=dt.timezone.utc).timestamp()


def quantile_points(xs, n=POINTS):
    xs = sorted(xs)
    out = []
    for k in range(n):
        pos = k / (n - 1) * (len(xs) - 1)
        i = int(pos)
        f = pos - i
        out.append(xs[i] if i + 1 >= len(xs) else xs[i] * (1 - f) + xs[i + 1] * f)
    return out


def read(paths):
    orders, seen = [], set()
    for p in paths:
        tf = None
        lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
        for i, line in enumerate(lines):
            s = SLUG.search(line)
            if s:
                tf = int(s.group(1))
            m = SPEED.search(line)
            if m:
                key = ("S", m.group(1), m.group(6), m.group(4), m.group(3))
                if key in seen:
                    continue                                    # the same line in two logs that overlap
                seen.add(key)
                ms = float(m.group(6))
                orders.append(dict(t=stamp(m.group(1)) + 0.5 - ms / 1000.0, ms=ms, px=float(m.group(4)), otype=m.group(5),
                                   res="filled" if m.group(7) == "FILLED" else "no fill", tf=tf, path="sender"))
                continue
            m = ANSWER.search(line)
            if m:
                key = ("A", m.group(1), m.group(4), m.group(3), m.group(2))
                if key in seen:
                    continue
                seen.add(key)
                nxt = " ".join(lines[i + 1:i + 3])
                s2 = SLUG.search(nxt)
                res = ("refused" if "not enough balance" in nxt or "lower than the minimum" in nxt or "invalid" in nxt
                       else "rests" if "resting on book" in nxt else "filled" if "FILLED" in nxt
                       else "no fill" if "no orders found" in nxt or "no fill" in nxt else "other")
                ms = float(m.group(4))
                orders.append(dict(t=stamp(m.group(1)) + 0.5 - ms / 1000.0, ms=ms, px=float(m.group(3)), otype=m.group(2), res=res,
                                   tf=int(s2.group(1)) if s2 else tf, path="client"))
    orders.sort(key=lambda o: o["t"])
    return orders


def outage_kind(code, text):
    """Which kind of outage ([outages]) an order's failed answer is; None for an answer that is no outage."""
    t = (text or "").lower()
    if code == 425:
        return "engine"
    if code == 429:
        return "rate limit"
    if code == 503 and "post-only" in t:
        return "post_only"
    if code == 503 and "cancel-only" in t:
        return "cancel_only"
    if code == 503 and "disabled" in t:
        return "disabled"
    if code >= 500:
        return "orders"
    return None                                                # a 400 is Polymarket answering: a refusal, not an outage


def outages(paths, gap_s, since):
    """The times a log says Polymarket was not there. Only orders have a time in the bot's log, so this is what the bot
    ran into when it sent one: an outage it sent nothing into is not in it, and one is as long as the bot kept
    running into it. Numbers only: no address, key or order id is read or printed."""
    hits, feed, span, seen = [], collections.Counter(), [None, None], set()
    for p in paths:
        for line in open(p, encoding="utf-8", errors="replace"):
            m = STAMP.search(line)
            t = stamp(m.group(1)) if m else None
            if t is not None:
                span[0] = t if span[0] is None else min(span[0], t)
                span[1] = t if span[1] is None else max(span[1], t)
            f = FEED.search(line)
            if f:
                feed[f.group(0)] += 1
            if t is None or (since is not None and t < since):
                continue
            h = HTTP.search(line)
            kind = outage_kind(int(h.group(1)), h.group(2)) if h else ("orders" if BROKEN.search(line) and "order" in line.lower() else None)
            if kind is None:
                continue
            key = (t, kind, line[22:140])
            if key in seen:
                continue                                       # the same line in two logs that overlap
            seen.add(key)
            hits.append((t, kind, f"HTTP {h.group(1)} {h.group(2).strip()[:40]}" if h else "no answer"))
    if span[0] is None:
        print("no time-stamped lines in these logs")
        return 1
    days = max(1e-9, (span[1] - max(span[0], since or span[0])) / 86400.0)
    iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    print(f"{len(paths)} log(s) from {iso(span[0])} to {iso(span[1])} ({days:.1f} days" + (f" from {iso(since)}" if since else "") + ")")
    hits.sort()
    found = []                                                 # [first, last, kind, lines, what]
    for t, kind, what in hits:
        last = next((x for x in reversed(found) if x[2] == kind), None)
        if last is not None and t - last[1] <= gap_s:
            last[1], last[3] = t, last[3] + 1
        else:
            found.append([t, t, kind, 1, what])
    real = [x for x in found if x[2] != "rate limit"]
    limits = [x for x in found if x[2] == "rate limit"]
    if not found:
        print("  no order in them was answered with HTTP 425, 429, 5xx or not at all")
    for a, b, kind, n, what in found:
        print(f"  {iso(a)}  for {b - a + 1:6,.0f} s  {kind:12s} {n:4d} order(s)  ({what})")
    if limits:
        print(f"  rate limits: {sum(x[3] for x in limits)} order(s) were answered 429 in {len(limits)} stretch(es): not an outage; [rate_limits] is the part for it")
    if feed:
        print("  lines about feeds and reads (they carry no time in this log, so they are only counted): "
              + ", ".join(f"{k} x {v:,}" for k, v in feed.most_common()))
    if real:
        by = collections.defaultdict(list)
        for a, b, kind, n, _ in real:
            by[kind].append(b - a + 1)
        print("\n[outages]\n# from the log(s) above, by sim_calibrate.py --outages: how often a week, and how long one lasted (the middle one)")
        print("per_week = {" + ", ".join(f"{k} = {len(v) / days * 7:.2f}" for k, v in sorted(by.items())) + "}"
              + ("    # (these logs cover less than a day: how often a WEEK cannot be read from them)" if days < 1.0 else ""))
        print("seconds = {" + ", ".join(f"{k} = {statistics.median(v):.0f}" for k, v in sorted(by.items())) + "}")
        print("\nto replay these very outages in a run of the same days:")
        print("  " + " ".join(f"--outage {iso(a)}={b - a + 1:.0f}={kind}" for a, b, kind, _, _ in real))
    print("\nSeen from the bot's side only: an outage the bot sent no order into is not in its log, and one is as long as the bot kept\n"
          "running into it. Polymarket announces its restarts and maintenance beforehand (docs.polymarket.com/trading/matching-engine).")
    return 0


def signals(paths, since=None, write=None):
    """--signals: the bot writes one row of logs/signals.csv per pass of its loop, with the time. From the gaps between
    rows: the loop's own sleep, the pass's own work, how often a pass waited on a read of the network and for how long,
    and whether a pass comes right after each window's opening. Only times are read."""
    import csv
    import datetime as dt
    rows, length = [], None
    for path in paths:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            head = next(rd, None) or []
            try:
                ti, ei, li = head.index("timestamp"), head.index("entry_minute"), head.index("time_left_min")
            except ValueError:
                print(f"{path}: not a signals file of the bot's (no timestamp, entry_minute and time_left_min columns)")
                return 1
            for r in rd:
                try:
                    t = dt.datetime.fromisoformat(r[ti]).replace(tzinfo=dt.timezone.utc).timestamp()
                    rows.append((t, float(r[ei]) + float(r[li])))
                except (ValueError, IndexError):
                    continue
    rows.sort()
    if since is not None:
        rows = [r for r in rows if r[0] >= since]
    if len(rows) < 100:
        print("fewer than 100 rows with a time in them: nothing to measure")
        return 1
    length = 60.0 * round(statistics.median(r[1] for r in rows[:: max(1, len(rows) // 2000)]))      # the window, seconds
    ts = [r[0] for r in rows]
    gaps = [(a, b - a) for a, b in zip(ts, ts[1:])]
    breaks = sum(1 for _, g in gaps if g >= 5.0)
    run = [(a, g) for a, g in gaps if g < 5.0]
    day = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")
    print(f"{len(rows):,} passes from {day(ts[0])} to {day(ts[-1])} ({length / 60:g}-minute windows); {breaks} breaks of 5 s or more (stops, restarts) left out")
    gs = sorted(g for _, g in run)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
    # the loop's sleep: the gap most passes without a read have. It is the first thick place in the gaps
    plain = [g for g in gs if g < 5.0]
    lo = q(plain, 0.02)
    poll = round(lo * 20.0) / 20.0 if abs(round(lo * 20.0) / 20.0 - lo) < 0.02 else round(lo, 2)      # 1.00 as the bot comes
    quick = [g for g in gs if poll <= g < poll + 0.012]
    slow = [g for g in gs if poll + 0.012 <= g < poll + 0.5]
    short = [g for g in gs if g < poll - 0.01]
    work = statistics.median(quick) - poll if quick else float("nan")
    print(f"the loop sleeps {poll:g} s between passes (poll_interval_ms {poll * 1000:.0f})")
    print(f"a pass's own work: {work * 1000:.1f} ms at the median ({len(quick):,} passes that waited on nothing)")
    if slow:
        reads = sorted((g - poll - (work if work == work else 0.0)) * 1000.0 for g in slow)
        mid = statistics.median(reads)
        near = [x for x in reads if 0.3 * mid <= x <= 2.5 * mid]
        sd = statistics.pstdev(near) if len(near) > 5 else 0.0
        print(f"passes that waited on a read of the network: {len(slow):,} ({100.0 * len(slow) / len(gs):.0f}% of all). The read took "
              f"{mid:.0f} ms at the median (a tenth under {q(reads, 0.1):.0f}, a tenth over {q(reads, 0.9):.0f})")
        by = {}
        for a, g in run:
            d = by.setdefault(day(a), [0, []])
            d[0] += 1
            if poll + 0.012 <= g < poll + 0.5:
                d[1].append((g - poll - (work if work == work else 0.0)) * 1000.0)
        print("  by day (passes, share that waited on a read, the read's median ms):")
        for d in sorted(by):
            n, xs = by[d]
            print(f"    {d}  {n:>7,}  {100.0 * len(xs) / max(1, n):>3.0f}%  {statistics.median(xs):>5.0f}" if xs else f"    {d}  {n:>7,}    0%      -")
    else:
        mid = sd = None
        print("no pass waited on a read of the network")
    if short:
        print(f"passes that came sooner than the sleep: {len(short):,} (a wake: the new window's first price, or the opening itself)")
    # the pass at the open: a row within 50 ms after a window's boundary
    wins = {int(t // length) for t in ts}
    at_open = {int(t // length) for t in ts if (t % length) < 0.05}
    first = sorted(t % length for t in ts if (t % length) < 0.05)
    by_chance = 0.05 / max(poll, 0.05)                  # a loop that sleeps through openings lands within 50 ms of one this often
    if len(at_open) >= 0.8 * len(wins):
        print(f"a pass right after a window's opening: in {len(at_open):,} of {len(wins):,} windows, {statistics.median(first) * 1000:.1f} ms after it at the "
              f"median (this bot's loop never sleeps past an opening: main.py _wait_next_pass; the sweep's setting: open_pass 1, as it comes)")
    else:
        print(f"a pass within 50 ms after a window's opening: in {len(at_open):,} of {len(wins):,} windows ({100.0 * len(at_open) / max(1, len(wins)):.0f}%; "
              f"a loop that sleeps its whole {poll:g} s lands there {100.0 * by_chance:.0f}% of the time by chance). This build's loop sleeps "
              "through openings: the sweep's setting for it is open_pass 0. (The builds of UPDATE_1 and of 17 Dec 2026 wake 2 ms after every opening.)")
    out = []
    if mid is not None:
        out = ["[latency]", f"rest_ms = {mid:.0f}        # a read of the network there and back, as {len(slow):,} of your bot's passes saw it",
               f"rest_sd_ms = {sd:.0f}      # ... and how much it varied"]
        print("\nfor settings.toml (or: --set latency.rest_ms=%.0f --set latency.rest_sd_ms=%.0f):\n" % (mid, sd) + "\n".join(out))
        print("\nWhen a pass waits on such a read: the bot reads the price over the network when its sockets have none that is fresh\n"
              "(main.py: need_rest_spot, need_rest_chainlink). The simulator does the same with the data it is given: with a\n"
              "recording whose price stream has the real stream's gaps, its passes wait as yours did. Made-up data has no gaps,\n"
              "so there no pass waits, whatever these two numbers are.")
    if write and out:
        with open(write, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"written: {write}")
    return 0


# ------------------------------------------------------------------------------------------------ (2.4) --think
MSG_KINDS = ("binance", "book", "oracle", "kline", "chain", "hl")


def think(runs, write=None, min_n=20):
    """A [think] block from summary.json speed.bot_work_per_message_us_here of one or more runs (weighed by how many of
    each thing a run had)."""
    import os
    tot, cnt, notes, tied_all = {}, {}, [], set()
    for r in runs:
        path = os.path.join(r, "summary.json") if os.path.isdir(r) else r
        try:
            sm = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"{r}: no summary.json to read ({type(e).__name__})")
            return 1
        fit = (sm.get("speed") or {}).get("bot_work_per_message_us_here")
        if not fit or not fit.get("us"):
            print(f"{r}: this run has no speed.bot_work_per_message_us_here (it was made before 2.4): make it again")
            return 1
        used = {}
        try:
            used = json.load(open(os.path.join(os.path.dirname(path), "settings_used.json"), encoding="utf-8")).get("settings_in_force") or {}
        except (OSError, ValueError):
            pass
        mode = (used.get("think") or {}).get("mode")
        spread = float((used.get("feeds") or {}).get("path_spread_ms", 0.0) or 0.0)
        if mode not in (None, "zero"):
            notes.append(f"{r}: made with think.mode = \"{mode}\": the bot's work was charged to the clock while it was measured, so "
                         "messages queued behind it as they do live. The numbers are still what its code took; a run with "
                         "think.mode = \"zero\" measures each message by itself")
        if mode is not None and spread <= 0:
            notes.append(f"{r}: made with feeds.path_spread_ms = 0: the copies of a message came together, so a copy's cost "
                         "cannot be told from the first copy's (they are split evenly below). Make the run with "
                         "--set feeds.path_spread_ms=3")
        n_of = fit.get("how_many") or {}
        for k, v in fit["us"].items():
            w = float(n_of.get(k, 1) or 1)
            tot[k] = tot.get(k, 0.0) + float(v) * w
            cnt[k] = cnt.get(k, 0.0) + w
        for pair in fit.get("kinds_always_together") or []:
            tied_all.add(tuple(pair))
        print(f"{r}: {int(fit.get('stretches', 0)):,} stretches of work, {sum(int(v) for v in n_of.values()):,} things worked through")
    us = {k: max(0.0, tot[k] / cnt[k]) for k in tot}          # (a cost below zero is the fit's noise around nothing)
    n = {k: int(cnt[k]) for k in cnt}
    out = ["[think]", 'mode = "fixed"']
    for k in MSG_KINDS:
        if k in us:
            out.append(f"{k}_us = {us[k]:.1f}")
    if "book_top" in us:
        out.append(f"top_us = {us['book_top']:.1f}")
    timers = {k[6:]: v for k, v in us.items() if k.startswith("timer:")}
    # a task gets a line of its own when it woke often enough to trust the number, or when it is heavy and woke at least twice
    named = {k: v for k, v in timers.items() if not k.startswith("_weakref") and (n.get("timer:" + k, 0) >= min_n or (v >= 500.0 and n.get("timer:" + k, 0) >= 2))}
    rest = {k: v for k, v in timers.items() if k not in named}
    rest_n = sum(n.get("timer:" + k, 0) for k in rest) + n.get("timer", 0)
    rest_us = (sum(v * n.get("timer:" + k, 0) for k, v in rest.items()) + us.get("timer", 0.0) * n.get("timer", 0)) / rest_n if rest_n else None
    all_n = sum(n.get("timer:" + k, 0) for k in timers) + n.get("timer", 0)
    all_us = (sum(v * n.get("timer:" + k, 0) for k, v in timers.items()) + us.get("timer", 0.0) * n.get("timer", 0)) / all_n if all_n else 0.0
    by_cost, half, mid_us = sorted((v, n.get("timer:" + k, 0)) for k, v in timers.items()), 0, 0.0
    for v, k_n in by_cost:                                    # the typical timer wake: the middle one, each wake counted once
        half += k_n
        mid_us = v
        if half * 2 >= all_n:
            break
    timer_us = rest_us if (rest_us is not None and rest_n >= min_n) else mid_us
    out.append(f"timer_us = {timer_us:.1f}")
    copies = {k[:-5]: v for k, v in us.items() if k.endswith("_copy") and not k.startswith("wake:")}
    if copies:
        out += ["", "[think.copy_us]"] + [f"{k} = {v:.1f}" for k, v in sorted(copies.items())]
    wakes = {k[5:]: v for k, v in us.items() if k.startswith("wake:")}
    if wakes:
        out += ["", "[think.wake_us]"] + [f"{k} = {v:.1f}" for k, v in sorted(wakes.items())]
    if named:
        out += ["", "[think.task_us]"] + [f"{json.dumps(k)} = {v:.1f}" for k, v in sorted(named.items(), key=lambda kv: -kv[1] * n.get("timer:" + kv[0], 0))]
    print()
    print("what one of each costs the bot here, in millionths of a second (how many there were):")
    for k in sorted(us, key=lambda k: (k.split(":")[0] not in MSG_KINDS and not k.endswith(("_copy", "_top")), k)):
        print(f"  {k:58s} {us[k]:10.1f}   ({n[k]:,})")
    print()
    print("\n".join(out))
    print()
    print(f"timer_us is for a timer with no line of its own: " + (f"the average over those here ({rest_n:,} wakes)" if rest_us is not None and rest_n >= min_n
          else f"the typical timer wake here (only {rest_n:,} wakes had no line)") + f". Over every timer the average is {all_us:.1f}.")
    print("A task's timers are its average: a pass that sometimes waits on the network does its heavy part in whichever stretch")
    print("resumes it, so single stretches differ from the average (think.mode = \"measured\" gives each its own real time).")
    if tied_all:
        print(f"{len(tied_all)} pairs of things always came in the same stretches of work; their costs are split evenly between them.")
    for x in notes:
        print("note: " + x)
    print("These are this machine's numbers, in the simulator (no encryption, no kernel). Measure on the server the bot runs on,")
    print("or one like it, one run at a time; a second run beside it shares the processor's cache and the numbers rise.")
    if write:
        with open(write, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"written to {write} (sim_run.py --settings {write})")
    return 0


# ------------------------------------------------------------------------------------------------ (2.4) --hop
def hop(samples=20000, write=None):
    """How long a hand-over from a thread with an event loop of its own to the main loop takes on this machine: from
    loop.call_soon_threadsafe in the feed thread to the callback starting in the main thread, the main loop idle."""
    import asyncio
    import threading
    import time
    lat = []

    async def main():
        home = asyncio.get_running_loop()
        done = home.create_future()
        feed_loop = asyncio.new_event_loop()

        def cb(t0):
            lat.append(time.perf_counter() - t0)
            if len(lat) >= samples and not done.done():
                done.set_result(None)

        async def feeder():
            for _ in range(samples):
                home.call_soon_threadsafe(cb, time.perf_counter())
                await asyncio.sleep(0.0002)               # the next message a little later, the main loop idle again

        def thread():
            asyncio.set_event_loop(feed_loop)
            feed_loop.run_until_complete(feeder())
        threading.Thread(target=thread, daemon=True).start()
        await done
    asyncio.run(main())
    us = sorted(x * 1e6 for x in lat)
    mid = us[len(us) // 2]
    print(f"a hand-over from a thread's own loop to the main loop, millionths of a second, {len(us):,} of them: typical {mid:.1f}, "
          f"on average {statistics.fmean(us):.1f}, 9 in 10 under {us[int(len(us) * 0.9)]:.1f}, 99 in 100 under {us[int(len(us) * 0.99)]:.1f}")
    out = ["[think]", f"hop_us = {mid:.1f}"]
    print()
    print("\n".join(out))
    print()
    print("This is the real thing (two threads, a wake-up through a pipe), measured outside the simulator: inside it a hand-over is")
    print("a function call, which is why a run cannot measure it. Measure on the server the bot runs on.")
    if write:
        with open(write, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"written to {write}")
    return 0


# ------------------------------------------------------------------------------------------------ (2.4) --feeds
FD_LINE = re.compile(r"FEED DELAY, last ([\d.]+) min: (.*)$")
FD_MS = r"(-?[\d,]+(?:\.\d+)?) ms"
FD_SPAN = re.compile(r"^([\d,]+) messages, typical " + FD_MS + r" late(?:, 9 in 10 under " + FD_MS + r", fastest " + FD_MS + r", slowest " + FD_MS + r")?")
FD_RACE = re.compile(r"^first with a message: (.*), by " + FD_MS + r" typically \(([\d,]+) messages that came down both\)")
FD_WHO = re.compile(r"^(.*) (\d+)%$")
FD_LOOP = re.compile(r"^the bot's own loop: typical " + FD_MS + r" late, 9 in 10 under " + FD_MS)


def _num(x):
    return float(str(x).replace(",", ""))


def _gap_samples(n=40000, seed=7):
    """What the difference of two connections' wandering extras looks like, as a share of feeds.path_spread_ms: samples
    of u1 - u2 with each u the simulator's own wander (paths.py: straight lines between knots drawn evenly from 0 to 1)."""
    import random
    rnd = random.Random(seed)
    out = []
    def one():                                             # a path's wander at a moment taken at random: between two knots
        w = rnd.random()
        return (1 - w) * rnd.random() + w * rnd.random()
    for _ in range(n):
        out.append(one() - one())
    out.sort()
    return out


def fit_race(share_first, lead_ms, gaps=None):
    """Two connections to one feed: the first one opened had a message first `share_first` of the time, and the copies
    were typically `lead_ms` apart -> (how many ms the second connection is behind the first on average, the spread of
    each connection's own wander in ms). One-sided (the same connection always first): the spread cannot be told, and the
    lead is the lag."""
    import bisect
    gaps = gaps or _gap_samples()
    n = len(gaps)
    if share_first >= 0.995 or share_first <= 0.005:
        return (lead_ms if share_first > 0.5 else -lead_ms), 0.0
    q = gaps[min(n - 1, max(0, int(share_first * n)))]         # connection 1 first when S (u1 - u2) < L: share = P(d < L / S)
    apart = sorted(abs(q - d) for d in gaps)
    mid = apart[n // 2]
    spread = lead_ms / mid if mid > 0 else 0.0
    return q * spread, spread


def _wander_text(share, spread):
    if share >= 0.995 or share <= 0.005:
        return ("and since the same one was first every time (to the whole percent the line gives), how far each path wanders "
                "cannot be told from it: path_spread_ms is left alone")
    return f"each path wandering over {spread:.1f} ms"


def feeds(paths, run=None, write=None):
    """The bot's FEED DELAY summary lines -> [feeds] address_ms, connection_ms, path_spread_ms (and, with a simulator
    run on the same data to compare with, binance_ms and book_ms)."""
    import os
    agg = collections.defaultdict(lambda: [0.0, 0.0])          # name -> [sum of typical x messages, messages]
    races = collections.defaultdict(lambda: {"n": 0.0, "lead": 0.0, "wins": collections.Counter()})
    lines, loop_ms = 0, []
    for p in paths:
        try:
            fh = open(p, encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"{p}: cannot be read ({type(e).__name__})")
            return 1
        with fh:
            for line in fh:
                m = FD_LINE.search(line)
                if not m:
                    continue
                lines += 1
                feed = None
                for part in m.group(2).split(" | "):
                    part = part.strip()
                    name, _, rest = part.partition(": ")
                    r = FD_RACE.match(part)
                    if r:
                        who = [(x.group(1).strip(), int(x.group(2))) for x in (FD_WHO.match(y.strip()) for y in r.group(1).split(", ")) if x]
                        k = _num(r.group(3))
                        rc = races[feed or "?"]
                        rc["n"] += k
                        rc["lead"] += _num(r.group(2)) * k
                        for w, pc in who:
                            rc["wins"][w] += pc / 100.0 * k
                        continue
                    lp = FD_LOOP.match(part)
                    if lp:
                        loop_ms.append(_num(lp.group(1)))
                        continue
                    sp = FD_SPAN.match(rest)
                    if not sp:
                        continue
                    k = _num(sp.group(1))
                    if name.startswith("Polymarket's book"):
                        feed, key = "book", "book 1"
                    elif name.startswith("its second connection"):
                        key = "book 2"
                    elif name.startswith("Binance trades"):
                        feed, key = "binance", "binance"
                        if "(" in name:                         # one address in use: "Binance trades (host)"
                            agg["host " + name.split("(", 1)[1].rstrip(")")][0] += _num(sp.group(2)) * k
                            agg["host " + name.split("(", 1)[1].rstrip(")")][1] += k
                    elif feed == "binance" and "." in name and " " not in name:
                        key = "host " + name
                    else:
                        continue
                    agg[key][0] += _num(sp.group(2)) * k
                    agg[key][1] += k
    if not lines:
        print("no 'FEED DELAY, last N min:' lines in these logs. The bot writes them with inputs.delay_log on (one every")
        print("inputs.summary_min minutes): turn it on, let it run through busy and quiet hours, and give the log again.")
        return 1
    typ = {k: v[0] / v[1] for k, v in agg.items() if v[1] > 0}
    print(f"{lines} FEED DELAY summary lines read")
    for k in sorted(typ):
        print(f"  {k:44s} typically {typ[k]:8.1f} ms late   ({int(agg[k][1]):,} messages)")
    out, said = ["[feeds]"], []
    gaps = _gap_samples()
    spreads = []
    # --- Binance: the two addresses
    hosts = {k[5:]: v for k, v in typ.items() if k.startswith("host ")}
    addr = {}
    rb = races.get("binance")
    if len(hosts) >= 2:
        fast = min(hosts, key=hosts.get)
        for h, v in hosts.items():
            if h != fast and v - hosts[fast] > 0:
                addr[h] = v - hosts[fast]
        said.append(f"Binance: {fast} is the faster address by its typical delay; the other is {max(addr.values(), default=0.0):.1f} ms behind it")
    if rb and rb["n"] > 0 and rb["wins"]:
        names = sorted(rb["wins"], key=lambda w: -rb["wins"][w])
        share = rb["wins"][names[0]] / rb["n"]
        lag, spread = fit_race(share, rb["lead"] / rb["n"], gaps)
        said.append(f"Binance: {names[0]} had a message first {100 * share:.0f}% of the time, the copies typically {rb['lead'] / rb['n']:.1f} ms "
                    f"apart: that is the other address {lag:.1f} ms behind on average, " + _wander_text(share, spread))
        if len(names) >= 2 and lag > 0:
            addr[names[1]] = lag                               # (which copy came first, message by message, tells more than two typical delays)
        if spread > 0:
            spreads.append((spread, rb["n"]))
    # --- the book: its two connections
    conn = None
    rk = races.get("book")
    if rk and rk["n"] > 0 and rk["wins"]:
        names = sorted(rk["wins"], key=lambda w: -rk["wins"][w])
        share = rk["wins"][names[0]] / rk["n"]
        lag, spread = fit_race(share, rk["lead"] / rk["n"], gaps)
        first_is_first = "second" not in names[0].lower()
        conn = [0.0, max(0.0, lag)] if first_is_first else [max(0.0, lag), 0.0]
        said.append(f"Polymarket's book: '{names[0]}' had a message first {100 * share:.0f}% of the time, the copies typically "
                    f"{rk['lead'] / rk['n']:.1f} ms apart: the other connection {lag:.1f} ms behind on average, " + _wander_text(share, spread))
        if spread > 0:
            spreads.append((spread, rk["n"]))
    elif "book 1" in typ and "book 2" in typ:
        d = typ["book 2"] - typ["book 1"]
        conn = [0.0, d] if d >= 0 else [-d, 0.0]
        said.append(f"Polymarket's book: its second connection is typically {d:+.1f} ms against the first (no count of which was first in these lines)")
    if addr:
        out.append("address_ms = { " + ", ".join(f"{json.dumps(h)} = {v:.1f}" for h, v in sorted(addr.items())) + " }")
    if conn and max(conn) > 0:
        out.append(f"connection_ms = [{conn[0]:.1f}, {conn[1]:.1f}]")
    if spreads:
        sp = sum(a * b for a, b in spreads) / sum(b for _, b in spreads)
        out.append(f"path_spread_ms = {sp:.1f}")
        out.append(f"path_wander_s = {max(1.0, 2.0 * sp / 1000.0):.3g}")
    # --- against a simulator run on the same data: the feeds' own offsets
    if run:
        try:
            sm = json.load(open(os.path.join(run, "summary.json") if os.path.isdir(run) else run, encoding="utf-8"))
            by = (sm.get("inputs") or {}).get("by_feed") or {}
        except (OSError, ValueError):
            by = {}
        for key, feed_name, setting in (("binance", "Binance trades", "binance_ms"), ("book 1", "Polymarket books", "book_ms")):
            rec = (by.get(feed_name) or {}).get("typical_age_ms_about")
            if key in typ and rec is not None:
                d = typ[key] - float(rec)
                said.append(f"{feed_name}: typically {typ[key]:.1f} ms old at your bot, {float(rec):.1f} ms old in the recording as the run "
                            f"replayed it: {setting} {d:+.1f} on top of the run's own")
                out.append(f"# {setting}: add {d:+.1f} to the run's (a recording made on another machine than the bot's)")
        if not by:
            print(f"{run}: no inputs.by_feed in its summary.json")
    print()
    for x in said:
        print(x)
    if loop_ms:
        print(f"the bot's own loop was typically {statistics.median(loop_ms):.1f} ms late (its work in the way of its timers: [think])")
    print()
    print("\n".join(out) if len(out) > 1 else "nothing in these lines sets a connection apart from another: no [feeds] setting to change")
    print()
    print("path_wander_s (how fast a path's delay drifts) is not in a summary line: it stays as it comes (1 s) unless the spread asks for more.")
    print("The typical delays allow for your computer's clock only where the line's clock check says so.")
    if write and len(out) > 1:
        with open(write, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
        print(f"written to {write} (sim_run.py --settings {write})")
    return 0


def calibrate_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--signals", nargs="+", metavar="FILE", help="the bot's own logs/signals.csv: its passes (see the top)")
    ap.add_argument("--since", metavar="TIME", help="only what the logs hold from this moment (UTC) on, e.g. 2026-12-14T08:13")
    ap.add_argument("--outages", action="store_true", help="the times the logs say Polymarket was not there, as [outages] settings")
    ap.add_argument("--gap", type=float, default=120.0, help="--outages: failures further apart than this many seconds are two outages")
    ap.add_argument("--hold", type=float, default=150.0, help="Polymarket's hold on an order that can match, ms (default 150)")
    ap.add_argument("--low-price", type=float, default=0.10, help="orders at or under this price are the 'low' kind")
    ap.add_argument("--again-s", type=float, default=20.0, help="an order within this many seconds of the one before is an 'again'")
    ap.add_argument("--min", type=int, default=8, help="fewest orders a table is made from")
    ap.add_argument("--write", metavar="FILE", help="write the settings as a .toml file too")
    ap.add_argument("--think", nargs="+", metavar="RUN", help="(2.4) simulator run folders: their measured work as [think] settings")
    ap.add_argument("--hop", action="store_true", help="(2.4) measure think.hop_us on this machine")
    ap.add_argument("--feeds", nargs="+", metavar="LOG", help="(2.4) the bot's FEED DELAY summary lines as [feeds] settings")
    ap.add_argument("--run", metavar="RUN", help="--feeds: a simulator run on your data, to compare the feeds' typical delays with")
    a = ap.parse_args(argv)
    since = stamp(a.since.replace("Z", "")) if a.since else None
    if a.think:
        return think(a.think, a.write)
    if a.hop:
        return hop(write=a.write)
    if a.feeds:
        return feeds(a.feeds, a.run, a.write)
    if a.signals:
        return signals(a.signals, since, a.write)
    if not a.logs:
        ap.error("give the bot's log files, or --signals with its signals file")
    if a.outages:
        return outages(a.logs, a.gap, since)
    orders = read(a.logs)
    if since is not None:
        n_all = len(orders)
        orders = [o for o in orders if o["t"] >= since]
        print(f"--since {a.since}: {len(orders)} of {n_all} orders are from then on")
    if not orders:
        print("no SPEED or 'answered in' lines found in these logs" + (" from that moment on" if since is not None else ""))
        return 1
    print(f"{len(orders)} orders read")
    door = sorted(o["ms"] for o in orders if o["res"] == "refused")
    if len(door) >= 5:
        rt = statistics.median(door)
        print(f"there and back: {len(door)} orders refused at the door, answered in {door[0]:.0f} to {door[-1]:.0f} ms, half within {rt:.0f}")
    else:
        rt = 34.0
        print("there and back: fewer than 5 refused orders in these logs, so 34 ms is assumed (net_out_ms, net_back_ms, front_ms)")
    front = min(8.0, rt / 4.0)
    leg = max(1.0, (rt - front) / 2.0)
    sd = 3.0
    if len(door) >= 8:
        qs = quantile_points(door, 5)
        sd = max(0.5, min(leg / 2.0, (qs[3] - qs[1]) / 1.349 / 1.414))      # two legs: the spread of one is the sum's over root 2
    held = [o for o in orders if o["res"] in ("filled", "no fill", "rests") and o["ms"] > 0]
    if not held:
        print("no order in these logs went through the hold")
        return 1
    fastest = min(o["ms"] for o in held)
    hold = a.hold
    if fastest < rt + hold:
        print(f"WARNING: your fastest order through the hold was answered in {fastest:.0f} ms, quicker than there-and-back ({rt:.0f}) plus a "
              f"{hold:.0f} ms hold allows. The hold is probably shorter now: try --hold {max(0, int((fastest - rt) // 10 * 10))}")
    last = {}
    kinds = collections.defaultdict(list)
    for o in held:
        tf = o["tf"] or 0
        band = "low" if o["px"] <= a.low_price + 1e-9 else "mid"
        again = (o["t"] - last.get(tf, -1e18)) <= a.again_s
        last[tf] = o["t"]
        name = (f"{tf}m_" if tf else "") + band + ("_again" if again else "")
        kinds[name].append(max(0.0, o["ms"] - rt - hold))
        if again:                                                # every order also counts in its plain kind's table
            pass
        kinds[(f"{tf}m_" if tf else "") + band + "_all"].append(max(0.0, o["ms"] - rt - hold))
    tables, said = {}, []
    for name in sorted(kinds):
        xs = kinds[name]
        base = name[:-4] if name.endswith("_all") else name
        qs = quantile_points(xs, 5)
        line = (f"  {name}: {len(xs)} orders, wait after the hold: quarter under {qs[1]:.0f} ms, half under {qs[2]:.0f}, "
                f"three quarters under {qs[3]:.0f}, longest {qs[4]:.0f}")
        if name.endswith("_all"):
            continue
        if len(xs) >= a.min:
            tables[base] = [round(v) for v in quantile_points(xs)]
        else:
            line += f"  (under {a.min}: no table)"
        said.append(line)
    # a plain kind with no table of its own (all of its orders were 'again', or too few firsts): everything of that kind
    for name in sorted(kinds):
        if name.endswith("_all"):
            base = name[:-4]
            if base not in tables and len(kinds[name]) >= a.min:
                tables[base] = [round(v) for v in quantile_points(kinds[name])]
                said.append(f"  {base}: made from all {len(kinds[name])} orders of the kind (firsts and agains together)")
    print("the wait inside Polymarket, by kind of order:")
    print("\n".join(said))
    fills = [o for o in orders if o["path"] == "sender"]
    firsts = collections.Counter()
    last = {}
    for o in fills:
        again = (o["t"] - last.get(o["tf"], -1e18)) <= a.again_s
        last[o["tf"]] = o["t"]
        firsts[("again" if again else "first", o["res"])] += 1
    for k in ("first", "again"):
        n = firsts[(k, "filled")] + firsts[(k, "no fill")]
        if n:
            print(f"fill-and-kill orders, {k}: {firsts[(k, 'filled')]} of {n} filled  <- what a simulated run of the same days should land near")
    text = ["[latency]",
            f"# from {len(orders)} orders in {len(a.logs)} log(s), by sim_calibrate.py",
            f"net_out_ms = {leg:.1f}", f"net_back_ms = {leg:.1f}", f"net_sd_ms = {sd:.1f}", f"front_ms = {front:.1f}",
            f"taker_hold_ms = {hold:.0f}", 'wait_model = "table"', f"wait_low_price = {a.low_price:g}", f"wait_again_s = {a.again_s:g}",
            "wait_ms = {" + ", ".join(f'"{k}" = {json.dumps(v)}' for k, v in sorted(tables.items())) + "}"]
    print("\n" + "\n".join(text))
    if a.write:
        with open(a.write, "w") as f:
            f.write("\n".join(text) + "\n")
        print(f"\nwritten to {a.write}")
    return 0


