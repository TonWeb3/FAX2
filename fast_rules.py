# Integrated flat from tog_sim_kit_2.4 (plain.py + rules.py)
from __future__ import annotations
class _KitlaneStub:
    def __getattr__(self, name):
        return lambda *a, **k: {}
    def rules(self, *a, **k): return {}
    def params(self, *a, **k): return {}
    def parts(self, *a, **k): return {}
    def whole(self, *a, **k): return {}
    def defaults(self, *a, **k): return {}

# === plain ===
"""The decision and the money in plain numpy, one setting at a time.

This is the readable twin of gpu.py. gpu.py answers thousands of settings at once and takes shortcuts to get there;
this file answers one setting with no shortcut, so each line can be read against the bot's own code
(bot/engines.py decide_ev, bot/indicators.py fair_prob_up, main.py evaluate_entry and execute_trade). It is what
gpu_look.py shows and gpu_money.py runs, and it is the reference gpu_check.py holds the fast code to: the two must
find the same bets and the same money.

It needs numpy and nothing else: no PyTorch, no GPU."""
import collections
import math

import numpy as np

try:
    from scipy.special import erfc as _erfc
except ImportError:                                    # pragma: no cover
    _erfc = np.vectorize(math.erfc, otypes=[float])

IMPULSE_S = 8.0

# The decision's rules in the order they are shown, each with what it asks for. A cell is a bet when every one holds.
RULES = (
    ("ready", "the bot has its strike, its prices and an impulse, and the window is not in its last 5 seconds"),
    ("max_odds", "a side is priced at or under max_odds_cents (off as the bot comes: every side passes)"),
    ("min_prob", "the side's chance is at least min_prob"),
    ("edge", "the chance minus the ask is at least ev_threshold"),
    ("min_price", "the ask is at least min_entry_price"),
    ("max_price", "the ask is at most max_entry_price (an idea: the bot has no such rule)"),
    ("late_cutoff", "more than late_cutoff_s seconds are left"),
    ("earliest", "at least earliest_s seconds have passed (an idea)"),
    ("impulse", "Binance moved the bet's way over the last 8 seconds, by impulse_min_bps of the price and by "
                "impulse_vol_mult 8-second sigmas"),
    ("exhaustion", "the Heikin-Ashi streak the bet's way is shorter than exhaustion_bars"),
    ("rsi", "RSI is not over rsi_hi for an UP bet and not under rsi_lo for a DOWN bet"),
    ("thin_book", "the top 5 ask prices hold at least min_liq_usd dollars"),
    ("side_only", "the side is the one side_only allows (an idea)"),
)


def chance_up(x, sig, left, drift=None):
    """The model's chance that the window ends UP: Phi(x / (sigma * sqrt(seconds left))), x = ln(price / strike).
    drift (2.2: the bot's regime model, per second): bot/indicators.py fair_prob_up: where it is not 0 the price is taken
    to move by (drift - sigma^2 / 2) a second: Phi((x + (drift - sigma^2 / 2) * left) / (sigma * sqrt(left)))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.maximum(left, 0.5)
        if drift is None:
            return 0.5 * _erfc(-(x / (sig * np.sqrt(tau))) / math.sqrt(2.0))
        drift = np.asarray(drift, dtype=np.float64)
        mu = np.where(drift != 0.0, (drift - 0.5 * sig * sig) * tau, 0.0)
        return 0.5 * _erfc(-((x + mu) / (sig * np.sqrt(tau))) / math.sqrt(2.0))


class LayoutError(Exception):
    pass


def model_cells(c, v, momentum_s=None):
    """(2.2) A window's cells as the bot's own models of this setting have them (main.py, where it picks its volatility):
      sig     the model in force: Parkinson's (vol_parkinson) first, then the regime one (vol_regime), else the usual one
      drift   the regime model's drift per second while that model is in force (not there otherwise)
      mom     the momentum over the setting's own look-back (ud_momentum_s) when that is not the layout's (momentum_s)
    Cells without the models (a layout from before 2.2, tables of your own) come back as they are."""
    out = c
    if v.get("vol_parkinson", 0.0) > 0 and "spk" in c:
        out = dict(out, sig=c["spk"])
    elif v.get("vol_regime", 0.0) > 0 and "srv" in c:
        out = dict(out, sig=c["srv"], drift=c["drv"])
    look = v.get("ud_momentum_s")
    if look is not None and momentum_s is not None and abs(float(look) - float(momentum_s)) > 1e-9:
        name = f"mom_{float(look):g}"
        if name not in c:
            raise LayoutError(f"ud_momentum_s = {float(look):g}: the layout holds the momentum over {float(momentum_s):g} s"
                              + (" and " + ", ".join(k[4:] for k in c if k.startswith("mom_")) if any(k.startswith("mom_") for k in c) else "")
                              + f" only: lay it out with --feature momentum_more={float(look):g} (gpu_sweep.py does that by itself for a grid)")
        out = dict(out, mom=c[name])
    return out


def view(c, setting, tf, end_guard_s=5.0, at="event"):
    """One setting against a set of cells. `c` holds the cells' numbers as arrays of one shape (x, sig, spot, imp,
    ask_u, ask_d, liq_u, liq_d, rsi, hag, har, tsec) and `ready` (from which second the bot can bet: a number, or an
    array that fits). Returns what the bot would work out at each cell: p_up, up (the side it would take), p, ev and
    price for that side, need (the move the impulse gate asks for), rules ({name: true/false per cell}) and ok (every
    rule holds).
    at (2.2): "event": the cells of the event-driven check (main.py evaluate_entry); "pass": the once-a-second pass's own.
    The 17 Dec bot hands its ADX and the regime model's drift to the pass alone (the two ideas adx_events and
    drift_events: to the event-driven check too)."""
    f = lambda k: np.asarray(c[k], dtype=np.float64)
    v = {k: float(x) for k, x in setting.items()}
    tsec, ask_u, ask_d, spot = f("tsec"), f("ask_u"), f("ask_d"), f("spot")
    left = f("left") if "left" in c else tf * 60.0 - tsec      # (2.4: a pass's own reckoning of the time left, when the cells have it)
    sig = f("sig") * v["sigma_x"]
    drift = f("drift") if ("drift" in c and (at == "pass" or v.get("drift_events", 0.0) > 0)) else None
    with np.errstate(invalid="ignore", divide="ignore"):
        p_up = chance_up(f("x"), sig, left, drift)
        ev_u, ev_d = p_up - ask_u, (1.0 - p_up) - ask_d
        if v["max_odds_cents"] > 0:                    # only a side priced at or under the cap; both allowed: the better edge
            uo, do = ask_u <= v["max_odds_cents"] / 100.0, ask_d <= v["max_odds_cents"] / 100.0
            up = np.where(uo & ~do, True, np.where(do & ~uo, False, ev_u >= ev_d))
            odds_ok = uo | do
        else:
            up = ev_u >= ev_d                          # the better edge; a tie goes to UP
            odds_ok = np.ones(up.shape, dtype=bool)
        p, ev, price = np.where(up, p_up, 1.0 - p_up), np.where(up, ev_u, ev_d), np.where(up, ask_u, ask_d)
        imp, streak = np.where(up, f("imp"), -f("imp")), np.where(up, f("hag"), f("har"))
        liq = np.where(up, f("liq_u"), f("liq_d"))
        need = np.maximum(spot * v["impulse_min_bps"], spot * sig * math.sqrt(IMPULSE_S) * v["impulse_vol_mult"])
        rsi = f("rsi")
        rules = collections.OrderedDict()
        rules["ready"] = (np.isfinite(f("x")) & (sig > 0) & np.isfinite(ask_u) & np.isfinite(ask_d) & np.isfinite(f("imp"))
                          & (tsec >= np.asarray(c.get("ready", 0.0), dtype=np.float64)) & (left > end_guard_s))
        rules["max_odds"] = odds_ok
        rules["min_prob"] = p >= v["min_prob"]
        rules["edge"] = ev >= v["ev_threshold"]
        rules["min_price"] = price >= v["min_entry_price"]
        rules["max_price"] = price <= v["max_entry_price"]
        rules["late_cutoff"] = left > v["late_cutoff_s"]
        rules["earliest"] = tsec >= v["earliest_s"]
        rules["impulse"] = imp >= need
        rules["exhaustion"] = streak < v["exhaustion_bars"]
        rules["rsi"] = ~(up & (rsi > v["rsi_hi"])) & ~(~up & (rsi < v["rsi_lo"]))
        if v.get("adx_on", 0.0) > 0 and "adx" in c and (at == "pass" or v.get("adx_events", 0.0) > 0):
            rules["adx"] = ~(f("adx") < v.get("adx_min", 20.0))        # (no ADX yet, under 29 candles: the bot lets it through)
        rules["thin_book"] = ~(liq * price < v["min_liq_usd"])
        rules["side_only"] = up if v["side_only"] > 0 else ~up if v["side_only"] < 0 else np.ones(up.shape, dtype=bool)
    ok = np.ones(up.shape, dtype=bool)
    for m in rules.values():
        ok &= m
    return {"p_up": p_up, "up": up, "p": p, "ev": ev, "price": price, "imp": imp, "need": need, "streak": streak,
            "liq_usd": liq * price, "left": left, "rules": rules, "ok": ok}


def window_cells(day, w):
    """The cells of window number w of a loaded day (features.load_day), ready to hand to view()."""
    lo, hi = int(day["off"][w]), int(day["off"][w + 1])
    n = int(day["off"][-1])                            # every array with one value per cell: an input you add comes along
    c = {k: v[lo:hi] for k, v in day.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n
         and k not in ("off", "boff", "loff", "bt") and not k.startswith(("b_", "l_"))}
    c["ready"] = float(day["ready"][w])
    return c


def loop_cells(day, w):
    """The cells of the bot's own once-a-second pass in window w, under the names view() reads (plus bid_u, bid_d). The
    pass that the window's first settlement price wakes has the strike, so it is ready from its first cell."""
    lo, hi = int(day["loff"][w]), int(day["loff"][w + 1])
    c = {k[2:]: v[lo:hi] for k, v in day.items() if k.startswith("l_") and isinstance(v, np.ndarray)}
    c["ready"] = float(day["wake"][w]) if "wake" in day else 0.0
    return c


def all_passes(day, w):
    """(2.4) Every pass of the bot's loop in window w, seconds into it: the bare ones (before the window has a strike: they
    decide nothing and still look at the old bets) and the deciding ones, in the order of time."""
    import numpy as _np
    bare = (_np.asarray(day["bp"][int(day["bpoff"][w]):int(day["bpoff"][w + 1])], dtype=_np.float64)
            if ("bp" in day and "bpoff" in day) else _np.zeros(0))
    lo, hi = int(day["loff"][w]), int(day["loff"][w + 1])
    return _np.sort(_np.concatenate([bare, _np.asarray(day["l_tsec"][lo:hi], dtype=_np.float64)]))


def unwalked(day, known=None):
    """(2.4) The windows of a day the screen does NOT walk (no moments, no strike, or no result the bot has): the bot's loop
    runs through each all the same and books the window before it, by book_moment's rule with each setting's own wait
    (settle_wait_s), at one of ALL its passes. -> {the window's start: (sat, sfb, every pass)}, added to `known` (the
    days before: a window left out at a day's end is met when the next day's first window is walked)."""
    import numpy as _np
    out = {} if known is None else known
    if "sat" not in day or "sfb" not in day:
        return out
    for w in range(len(day["starts"])):
        if day["off"][w + 1] <= day["off"][w] or int(day["win_bot"][w]) < 0 or not _np.isfinite(day["strike"][w]):
            out[float(day["starts"][w])] = (float(day["sat"][w]), float(day["sfb"][w]), all_passes(day, w))
    return out


def book_moment_unwalked(known, start, wait_s):
    """(2.4) When (unix) the window before the unwalked window that starts at `start` is booked, by each setting's own
    wait; inf: at none of that window's passes, or the window is not one of `known` (the screen then takes the layout's
    own moment, made with the wait as it comes: book_at)."""
    import numpy as _np
    u = known.get(float(start))
    if u is None:
        return float("inf") if _np.ndim(wait_s) == 0 else _np.full(_np.shape(wait_s), _np.inf)
    return book_moment_at(u[0], u[1], wait_s, u[2]) + float(start)


def first_bets(day, setting, tf):
    """One setting's regular bet in every window of a day: the first cell where every rule holds. A list of
    {window, slug, start, side, price, chance, edge, entry_s}, windows without a bet left out."""
    guard = float(day["meta"].get("opts", {}).get("end_guard_s", 5.0)) if isinstance(day.get("meta"), dict) else 5.0
    out = []
    for w in range(len(day["starts"])):
        if day["off"][w + 1] <= day["off"][w]:
            continue
        c = window_cells(day, w)
        r = view(c, setting, tf, guard)
        k = np.flatnonzero(r["ok"])
        if len(k):
            k = int(k[0])
            out.append({"window": w, "slug": str(day["slugs"][w]), "start": float(day["starts"][w]), "side": "UP" if r["up"][k] else "DOWN",
                        "price": round(float(r["price"][k]), 4), "chance": float(r["p"][k]), "edge": float(r["ev"][k]),
                        "entry_s": float(c["tsec"][k]), "cell": k})
    return out


def money(results, stake_pct=10.0, peak_x=0.0, floor_x=0.1):
    """Bets' results in the order they were made (each: won or lost per dollar staked, +0.8 or -1.0) compounded: every
    bet stakes stake_pct percent of what the account holds then. The account starts at 1. With peak_x above 0 it is
    emptied down to 1 each time it reaches peak_x (a withdrawal) and refilled to 1 when it falls under floor_x (blown).
    The same sums as gpu.py's, for one setting."""
    stake = float(stake_pct) / 100.0
    bal = top = 1.0
    out = {"bets": 0, "won": 0, "sum_r": 0.0, "staked": 0.0, "result": 0.0, "log_growth": 0.0, "worst_drop": 0.0,
           "withdrawals": 0, "blown": 0, "taken": 0.0, "put": 0.0}
    for r in results:
        r = float(r)
        step = max(stake * r, -0.999999)               # the balance is multiplied by 1 + step
        out["bets"] += 1
        out["won"] += r > 0
        out["sum_r"] += r
        out["staked"] += stake * bal
        out["result"] += stake * bal * r
        out["log_growth"] += math.log1p(step)
        bal *= 1.0 + step
        again = False
        if peak_x > 0:
            if bal >= peak_x:
                out["withdrawals"] += 1
                out["taken"] += bal - 1.0
                again = True
            elif bal < floor_x:
                out["blown"] += 1
                out["put"] += 1.0 - bal
                again = True
        if again:
            bal = top = 1.0
        else:
            top = max(top, bal)
        out["worst_drop"] = max(out["worst_drop"], 1.0 - bal / top)
    out["growth"] = math.exp(out["log_growth"])        # as if nothing had been taken out or put in
    out["balance"] = bal
    out["net_starts"] = out["taken"] - out["put"]      # starting balances taken out, less those put back in
    out["avg_r"] = out["sum_r"] / out["bets"] if out["bets"] else 0.0
    return out


def book_moment(day, w, wait_s, tl):
    """Seconds into window w at which the SCREEN books the window before: the first of this window's passes with a
    decision (tl) at or after the moment the bot books it. That moment: its first pass that has both of that window's
    60-second averages (the layout's `sat`), or, without them, the first pass wait_s after its first pass (`sfb`): the
    settlement fallback. inf: no such pass in this window. A layout without those numbers (a day from your own tables,
    an older layout): the window's first pass, as before. wait_s: a number, or one per setting (an array)."""
    import numpy as _np
    tl = _np.asarray(tl, dtype=_np.float64)
    if "sat" not in day or "sfb" not in day:
        first = float(tl[0]) if len(tl) else float("inf")
        return first if _np.ndim(wait_s) == 0 else _np.full(_np.shape(wait_s), first)
    return book_moment_at(float(day["sat"][w]), float(day["sfb"][w]), wait_s, tl)


def book_moment_at(sat, sfb, wait_s, tl):
    """book_moment from the two numbers themselves (a window's `sat` and `sfb`) and a list of passes."""
    import numpy as _np
    tl = _np.asarray(tl, dtype=_np.float64)
    at = _np.minimum(float(sat), float(sfb) + _np.asarray(wait_s, dtype=_np.float64) - 1e-6)
    i = _np.searchsorted(tl, at - 1e-9, side="left")
    out = _np.where(i < len(tl), tl[_np.minimum(i, max(len(tl) - 1, 0))] if len(tl) else _np.inf, _np.inf)
    return float(out) if _np.ndim(wait_s) == 0 else out

# === rules ===
"""What a setting is: the names the sweep knows, where each lives in the bot, and the values that switch a rule off.

Nothing here computes anything, and nothing here needs PyTorch. plain.py and gpu.py apply these; gpu_sweep.py builds
its lists of settings from them; to_bot() says how the full simulator is told to run a setting."""
import itertools
import math

import numpy as np

# name: (as the bot has it, where it lives in the bot, what it is)
#   "set:<name>"    a setting of the bot's config.json            -> the simulator's bot.set.<name>
#   "const:<name>"  a constant in the bot's code (module.NAME)    -> the simulator's bot.consts.<name>
#                   or a number written inside a call there (module.function.call.keyword, and #n for the n-th such call of
#                   that function): the judge reads it from the code, the simulator rewrites it in the run's COPY of the bot
#   "idea"          not in the bot: a rule the sweep can try and the bot would need a code change for
PARAMS = {
    "ev_threshold": (0.04, "set:ev.ev_threshold", "the bet's edge: the model's chance minus the ask must be at least this"),
    "min_prob": (0.55, "set:ev.min_prob", "the model's chance for the side must be at least this"),
    "max_odds_cents": (0.0, "set:ev.max_odds_cents", "only sides priced at or under this many cents (0: off, as the bot has it)"),
    "min_liq_usd": (20.0, "set:ev.min_book_liquidity_usd", "dollars that must stand in the top 5 ask prices"),
    "min_entry_price": (0.15, "const:bot.engines.MIN_ENTRY_PRICE_EV", "no bet under this price"),
    "late_cutoff_s": (None, "const:bot.engines.LATE_CUTOFF_{tf}M_S", "no bet with this many seconds left or fewer (45 on 15m, 30 on 5m)"),
    "impulse_vol_mult": (0.25, "const:bot.engines.IMPULSE_VOL_MULT", "Binance must have moved this many 8-second sigmas the bet's way"),
    "impulse_min_bps": (0.00005, "const:bot.engines.IMPULSE_MIN_BPS", "... and at least this share of the price"),
    "exhaustion_bars": (6.0, "const:bot.engines.EXHAUSTION_BARS", "no bet into a Heikin-Ashi streak this long"),
    "stake_pct": (10.0, "set:trading.risk_value", "percent of the balance staked on a bet (a bot whose trading.risk_type is percent)"),
    "cap_cents": (5.0, "set:copy_fak.cap_cents", "live only: the copy's limit is the paper price plus this (0: the bot falls back to live_slip)"),
    "max_entry_price": (1.0, "idea", "no bet above this price (1: off)"),
    "earliest_s": (0.0, "idea", "no bet in the window's first seconds"),
    "rsi_hi": (70.0, "idea", "no UP bet with RSI above this (the bot: 70, written into its code)"),
    "rsi_lo": (30.0, "idea", "no DOWN bet with RSI under this (the bot: 30)"),
    "sigma_x": (1.0, "idea", "the model's volatility times this"),
    "side_only": (0.0, "idea", "0: both sides; 1: UP bets only; -1: DOWN bets only"),
    "peak_x": (0.0, "sim:cycles.peak_x", "withdraw down to the start each time the balance reaches this many starts (0: no cycles)"),
    "floor_x": (0.1, "sim:cycles.floor_x", "with cycles: under this share of the start the account counts as blown and is refilled"),
}

# The rest of the bot (whole.py and the sweep's walk): its long shots, flips, early exits, halt and day stop, and the
# dollars they are counted in. Same three columns. A switch is 1 (on) or 0 (off); a choice is a number that stands for a
# word of the bot's (WORDS below).
WHOLE = {
    "start_usd": (1000.0, "sim:bot.paper_balance", "the paper balance the book starts with, dollars"),
    "loop_entries": (1.0, "idea", "1: the bot's once-a-second pass enters regular bets too (as the bot does); 0: only its event path"),
    "event_entries": (1.0, "idea", "1: the event path enters regular bets (as the bot does); 0: only the pass does"),
    # --- long shots
    "ls_sniper": (1.0, "set:longshot.sniper_enabled", "switch: the sniper's long shots (a cheap side bought in the window's last seconds)"),
    "ls_engine": (1.0, "set:longshot.engine_enabled", "switch: engine long shots (the regular decision's own cheap entries, taken as long shots)"),
    "ls_maker": (1.0, "set:longshot.maker_enabled", "switch: the maker's resting long-shot bids"),
    "ls_mode": (1.0, "set:longshot.strategy_mode", "choice: 1 aggressive (price bands, engine long shots), 0 safe (the full decision under the sniper's price cap)"),
    "ls_look_s": (60.0, "set:longshot.look_s", "long shots look in the window's last seconds"),
    "ls_cutoff_s": (0.0, "set:longshot.cutoff_s", "no new long shot with this many seconds left or fewer"),
    "ls_anytime": (0.0, "set:longshot.enter_anytime", "switch: long shots look all window long"),
    "ls_ask_min": (0.01, "set:longshot.bands.final.ask_min", "the sniper's band: the ask is at least this"),
    "ls_ask_max": (0.03, "set:longshot.bands.final.ask_max", "... and at most this"),
    "ls_max_price": (0.04, "set:longshot.bands.final.max_price", "... and never above this"),
    "ls_sniper_max_price": (0.05, "set:longshot.sniper_max_price", "the sniper's own price cap"),
    "ls_stake_pct": (1.0, "set:longshot.sniper_stake_pct", "percent of the balance on a sniper long shot (0: the regular stake)"),
    "ls_min_chance": (0.0, "set:longshot.sniper_min_chance", "the sniper leaves a side alone under this chance (0: off)"),
    "ls_min_multiple": (0.0, "set:longshot.sniper_min_multiple", "... and under this chance / price (0: off)"),
    "ls_require_regular": (1.0, "set:longshot.require_regular_trade", "switch: a long shot only in a window that has a regular bet"),
    "ls_only_without": (0.0, "set:longshot.only_without_regular_trade", "switch: a long shot only in a window with no regular bet"),
    "ls_one_at_a_time": (1.0, "set:longshot.one_at_a_time", "switch: one long shot a window, whichever kind takes it first"),
    "ls_max_per_window": (1.0, "set:longshot.max_per_window", "long shots a window when one-at-a-time is off"),
    "ls_follow": (0.0, "set:longshot.follow", "choice: 0 the side of the window's regular bet, 1 that side or the model's, 2 any side"),
    "ls_min_liq_usd": (0.0, "set:longshot.min_ask_liquidity_usd", "dollars that must stand in the top 5 ask prices for a long shot"),
    "ls_chance_stream": (1.0, "set:price_stream.chance", "switch: the long shots' chance from Polymarket's price stream (the closing average), else from Binance"),
    "ls_sd_floor": (3.0, "set:price_stream.sd_floor_usd", "the stream chance's smallest spread, dollars"),
    "ps_settle": (1.0, "set:price_stream.settle", "switch: a window is booked on Polymarket's two 60-second averages once the bot has both; "
                  "off: always on the bot's own two prices, settle_wait_s after its first look (the bot before it had the price stream)"),
    "le_max_price": (0.10, "set:longshot.engine_max_price", "an entry at this price or under is an engine long shot"),
    "le_min_s": (2.0, "set:longshot.engine_min_seconds_left", "no engine long shot with this many seconds left or fewer"),
    "le_stake_pct": (1.0, "set:longshot.engine_stake_pct", "percent of the balance on an engine long shot (0: the regular stake)"),
    "mk_price": (0.01, "set:longshot.maker.price", "the maker's bid rests at this price"),
    "mk_min_prob": (0.55, "set:longshot.maker.min_prob", "... on a side with at least this chance"),
    "mk_max_ask": (0.03, "set:longshot.maker.max_ask", "... whose ask is at most this"),
    "mk_stake_pct": (1.0, "set:longshot.maker_stake_pct", "percent of the balance behind a maker bid (0: the regular stake)"),
    # --- flips and early exits
    "flip_on": (0.0, "set:flip.enabled", "switch: flips (sell the open regular bet and take the other side when the pass's decision turns)"),
    "flip_conviction": (0.8, "set:flip.min_conviction", "a flip needs this chance for the other side"),
    "flip_min_left_min": (9.0, "set:flip.min_minutes_left", "... and this many minutes left (never more than 0.6 of the window)"),
    "underdog_on": (0.0, "set:underdog.enabled", "switch: the underdog engine decides in place of the regular one"),
    "ud_max_price": (0.07, "set:underdog.max_price", "underdog: only a side priced at or under this"),
    "ud_min_prob": (0.10, "set:underdog.min_prob", "underdog: the side's chance is at least this"),
    "ud_min_ev": (0.02, "set:underdog.min_ev", "underdog: the chance minus the ask is at least this"),
    "ud_max_sigma": (2.0, "set:underdog.max_sigma_distance", "underdog: the strike is within this many sigmas"),
    "ud_momentum": (1.0, "set:underdog.momentum_filter", "switch: underdog waits for Binance to turn the bet's way"),
    "tp_sl_on": (1.0, "set:underdog.tp_sl_enabled", "switch: early exits of underdog bets the pass opened (take profit, stop loss)"),
    "tp_cents": (25.0, "set:underdog.take_profit_cents", "take profit when the bid reaches this many cents"),
    "sl_pct": (50.0, "set:underdog.stop_loss_pct", "stop loss when the bet is down this percent"),
    # --- the halt (the bot's circuit breaker)
    "halt_on": (0.0, "set:halt.enabled", "switch: the halt"),
    "halt_daily_loss_usd": (0.0, "set:halt.max_daily_loss_usd", "halt: no new bets once the UTC day's results are down this many dollars (0: off)"),
    "halt_drawdown_pct": (0.0, "set:halt.max_drawdown_pct", "halt: no new bets once the balance is this percent under its peak, until reset by hand (0: off)"),
    "halt_streak": (0.0, "set:halt.max_consecutive_losses", "halt: a pause after this many losses in a row (0: off)"),
    "halt_cooldown_min": (60.0, "set:halt.cooldown_minutes", "halt: how long that pause lasts, minutes"),
    "halt_max_open_usd": (0.0, "set:halt.max_open_usd", "halt: no new bet while this many dollars are in open bets (0: off)"),
    # --- the day stop (the day stop kit: bot/day_stop.py)
    "day_stop_on": (0.0, "set:day_stop.enabled", "switch: the day stop (a bot with the day stop kit installed)"),
    "ds_act": (1.0, "set:day_stop.act", "switch: it stops; 0: it only watches"),
    "ds_level_pct": (20.0, "set:day_stop.level_pct", "day stop: stop when the day is down this percent (0: no stop going down)"),
    "ds_measure": (0.0, "set:day_stop.measure", "choice: 0 against the day's start, 1 against the day's high (a trailing stop)"),
    "ds_up_pct": (0.0, "set:day_stop.up_pct", "day stop: stop when the day is up this percent too (0: off)"),
    "ds_day_start_h": (0.0, "set:day_stop.day_start", "day stop: the day starts this many hours after midnight on its clock (6.5: 06:30)"),
    "ds_utc_offset_h": (0.0, "set:day_stop.time_zone", "day stop: its clock is this many hours ahead of UTC (-5: UTC-5)"),
    "ds_carry": (0.0, "set:day_stop.carry_on", "choice: carries on 0 at the next day's start, 1 after ds_carry_hours, 2 only by hand"),
    "ds_carry_hours": (4.0, "set:day_stop.carry_on_hours", "day stop: with ds_carry 1"),
    "ds_entries": (1.0, "set:day_stop.entries", "switch: a stop holds the regular bets"),
    "ds_longshots": (1.0, "set:day_stop.longshots", "switch: a stop holds the long shots the bot takes itself"),
    "ds_maker": (2.0, "set:day_stop.maker", "choice: a stop 0 leaves the maker alone, 1 lets no new bid up, 2 takes its bids down"),
    "ds_flips": (0.0, "set:day_stop.flips", "choice: during a stop 0 no flips, 1 a flip only sells, 2 flips go on"),
}
PARAMS.update(WHOLE)

# The whole bot's live side (live.py and the walk): the wallet. What the bot sends for each bet and how it sizes it; how
# Polymarket treats an order is not here but in the simulator's own settings ([latency], [exchange], [think]), which the
# wallet reads as the full simulator does.
LIVE = {
    "wallet_on": (1.0, "sim:bot.live", "switch: the wallet (the whole bot's live side) is kept beside the paper book; off: paper only"),
    "wallet_usd": (1000.0, "sim:bot.live_balance", "the dollars the wallet starts with (with cycles on it starts a cycle with start_usd, as the paper book)"),
    "live_regular": (1.0, "idea", "switch: regular bets are copied live (the bot in hybrid mode always does)"),
    "ls_live": (1.0, "set:longshot.live", "switch: long shots are sent live too (off: they stay on paper)"),
    "live_sniper": (1.0, "idea", "switch: sniper long shots are sent live"),
    "live_engine": (1.0, "idea", "switch: engine long shots are sent live"),
    "live_maker": (1.0, "idea", "switch: maker fills are in the wallet"),
    "live_sells": (1.0, "idea", "switch: a flip or an early exit sells the live copy (off: the copy is kept to the result)"),
    "live_blocks_flip": (1.0, "idea", "switch: a live sell Polymarket would refuse (under 5 shares) stops the flip or exit on paper too, as the bot does"),
    "copy_attempts": (4.0, "set:copy_fak.max_retries", "live: fill-and-kill orders a copy may send in all (the sniper's too)"),
    "copy_retry_ms": (25.0, "set:copy_fak.retry_interval_ms", "live: the pause between an answer and the next order, ms"),
    "sweep_cents": (1.5, "set:copy_fak.sweep_cents", "live: each order after a copy's first adds this many cents to its cap"),
    "sweep_max_cents": (8.0, "set:copy_fak.sweep_max_cents", "live: the most that adds"),
    "bot_fee_rate": (0.05, "set:copy_fak.fee_rate", "live: the fee the BOT counts when it sizes and books a copy (what Polymarket charges is [exchange] fee_schedule)"),
    "le_cap_cents": (2.0, "set:longshot.engine_cap_cents", "live: an engine long shot's one order is at its paper price plus this"),
    "live_slip": (0.05, "set:live.max_slippage", "live: a sniper order is priced at the ask plus this (and never above the long shot's price cap)"),
    "live_poll_s": (2.5, "idea", "live: the bot takes its balance this often (written into main.py: 2.5); a fill it booked itself is in its count until then (0: it knows its wallet as it is)"),
    "live_read_s": (15.0, "idea", "live: ... and its order client really asks Polymarket only when its last answer is this old (written into bot/clob_trader.py: 15), so a sale's dollars, a redeem and a fill can be up to this late in the balance the bot sizes its stakes from"),
}
PARAMS.update(LIVE)

# 2.1: what the sweep took roughly or not at all up to 2.0 (GPU.md sections 12 and 13). Each is followed by the exact lane
# (whole.py, live.py, maker.py); the fast walk follows those in FAST_HAS and hands a setting that uses any other to the
# exact lane (gpu_sweep.py, column `lane`).
MORE = {
    # --- the paper book
    "max_book_age_s": (3.0, "set:ev.max_book_age_s", "the bot leaves its socket's book of a token alone when that token's last message is older than this, and "
                                                     "goes by what its last pass saw (0: the socket's book however old)"),
    "ls_at_pass": (1.0, "idea", "switch: the once-a-second pass checks the long shots too, as the bot does (off: only the event path, as the sweep did up to 2.0)"),
    "ls_placed_locks": (0.0, "set:longshot.one_at_a_time_rule", "choice: with one long shot at a time, 0 a maker bid locks the window once it is filled, 1 as "
                                                                "soon as it rests"),
    "mk_trades_fill": (1.0, "const:bot.ls_maker.PAPER_FILLS_FROM_TRADES", "switch: on paper, trades through a maker bid fill it too (off: only sellers standing "
                                                                          "in the book)"),
    "mk_max_fills": (1.0, "set:longshot.maker.max_fills_per_window", "maker bids that may be filled in one window"),
    "mk_requote_s": (2.0, "set:longshot.maker.requote_s", "a maker bid moves up, and a side is bid again, at most this often, seconds"),
    "mk_poll_s": (1.0, "set:longshot.maker.poll_s", "live: the manager reads a resting bid's fills this often, seconds"),
    "mk_type": (0.0, "set:longshot.maker_order_type", "choice: a live maker bid is 0 a GTD order (five minutes), 1 a GTC order"),
    "risk_fixed": (0.0, "set:trading.risk_type", "choice: 0 stake_pct is percent of the balance, 1 it is dollars (trading.risk_type fixed)"),
    "halt_basis": (1.0, "idea", "choice: what the halt (and the daily stop-loss) takes for the balance: 1 as the bot from 17 Dec 2026 (main.py "
                                "_halt_balance): the equity of the side it trades on: with the wallet on, what the bot believes its wallet holds plus "
                                "its open live bets at what it counted them to cost; on paper, the paper balance plus the open bets' stakes. 0 as the "
                                "bot before: the paper balance alone. (Not a switch in the bot: it is which bot you run. The results the halt "
                                "counts are the paper ones either way: the bot's own \"live\" branch for them is never reached)"),
    "dsl_on": (0.0, "set:halt.daily_stoploss_enabled", "switch: the daily stop-loss (bot/halt.py, from 17 Dec 2026): no new bet, and no maker bid, once the "
                                                       "balance is dsl_pct percent under what it was at the UTC day's first look; cleared at the next UTC day"),
    "dsl_pct": (20.0, "set:halt.daily_stoploss_pct", "the daily stop-loss's percent"),
    "open_pass": (1.0, "idea", "switch: the bot's loop runs a pass 2 ms after every window opens (main.py _wait_next_pass: it never "
                               "sleeps past an opening), and again every second until the new window's price to beat is in. Such a "
                               "pass decides nothing, but it is the first to look at the window that just ended: the hard cancel "
                               "of what is still on the book and the wallet reconciliation's reads happen then, not at the first "
                               "pass with a price. 0: a bot whose loop sleeps its whole second (older than _wait_next_pass)"),
    "copy_grace_s": (8.0, "const:main.COPY_GRACE_AFTER_END_S", "a bet whose live copy is still working when its window ends is not booked until the copy is "
                                                                "over, this many seconds at most (0: booked at once, as the bot before 17 Dec 2026)"),
    "copy_fresh_s": (1.5, "const:bot.copy_fak.live_copy.get_summary.max_age_s", "a live copy's later try is priced from the book feed's ask "
                     "only when that token's book had a message this many seconds ago or less; older than that, Polymarket is asked "
                     "(a number written inside the bot's live_copy: no setting of the bot reaches it)"),
    "gtd_fresh_s": (1.5, "const:bot.gtd_cap.fresh_ask.get_summary.max_age_s", "... the same number of a GTD copy's re-quote (bot/gtd_cap.py fresh_ask)"),
    "ls_fresh_s": (15.0, "const:main._continuous_live_copy_fill.get_summary.max_age_s#1", "... and of a long shot's own copy loop (main.py "
                   "_continuous_live_copy_fill, the first of its two get_summary calls)"),
    "mk_book_fresh_s": (60.0, "const:main._mk_book.get_summary.max_age_s", "the maker reads a token's book from the feed while its last message "
                        "is this many seconds old or less (main.py _mk_book); older: it has no book"),
    "market_poll": (1.0, "idea", "switch: the bot's own look at each open bet's market (main.py update_trades: GET /markets?slug=...): "
                   "every 30 s while the bet's window runs, every 3 s once it is over, every 10 s from two minutes after; the pass "
                   "waits for each answer (a read: [latency] rest_ms). As Polymarket is, the answer changes no result (a closed market "
                   "is not in that list), only when the pass gets on; with the simulator's feeds.gamma_lists_closed the bot books a "
                   "bet on Polymarket's own result at its first look after the market is resolved. 0: the looks are left out (2.1)"),
    "pass_rhythm": (1.0, "idea", "switch: the bot's loop is a pass and then a second's sleep, so its next pass begins a second after the "
                   "one before was OVER: the bot's own working time (the simulator's think.timer_us) and every answer the pass "
                   "waited for (its looks at the open bets' markets, a redeem call, the reads at a window's end, a live sell) push "
                   "the later passes back, a third of a second and more over 15 minutes. The exact lane places its passes so when "
                   "it runs on its own (a replay takes the run's own passes). 0: the layout's fixed grid, a pass every second (2.1)"),
    "own_inputs": (1.0, "idea", "switch (2.4): the exact lane works out what the bot holds at its OWN passes' moments (tog_sim/inputs.py). "
                   "A pass takes its Binance price and its settlement price when it begins, its book when its market's look-up "
                   "is back, its candles, its impulse and the time left when all its look-ups are back; the entry check and "
                   "the long-shot check between two passes go by the last pass's volatility, RSI, streaks, strike and basis, "
                   "and by Binance's price and the book of their own moment. The candles are the bot's two lists as Binance's "
                   "candle messages left them (tog_sim/botcandles.py). 0: the layout's cells as they are, with the passes on "
                   "the layout's own rhythm (2.3, and what a day from your own tables always gets)"),
    "ctx_max_age_s": (4.0, "const:main.CTX_MAX_AGE_S", "the entry check and the long-shot check leave a pass's numbers alone once they "
                      "are older than this (a pass that waits long for an answer: nothing is looked at until the next one). Followed "
                      "with own_inputs"),
    "redeem_at_booking": (1.0, "idea", "switch: the bot's own redeem call when it books a live win with Results & Redeem's redeem off "
                         "(main.py _redeem_win): one relayer call, and the pass waits for its answer. A second after the window the "
                         "market has no result yet, so the chain refuses and Polymarket's own redeeming pays the win later; a win "
                         "booked after the result is redeemed by the call; a win booked by the settlement fallback is tried again "
                         "every 20 s on the bot's balance loop until the chain takes it, which is usually before Polymarket's own "
                         "redeeming. 0: the call is left out (2.1): every win is paid by Polymarket's own redeeming"),
    "settle_wait_s": (90.0, "set:settlement.authoritative_settle_wait_s", "the settlement fallback: a window the bot cannot book on Polymarket's "
                     "own numbers (its 60-second averages for the window's start and end, from the price stream) is booked this many "
                     "seconds after the bot's first pass past its end, from the bot's own price at that pass against the strike each "
                     "bet was made on (\"close_vs_open\" in its trades). It happens when a price socket was down over a window's "
                     "boundary, or the recording has no price there"),
    "or_redeem": (0.0, "set:settlement.redeem_after_resolution", "switch: Results & Redeem: the bot makes no redeem call when it books a win; "
                 "it reads Polymarket's own result (from 30 s after the window, then every 20 s) and redeems the winning side's live "
                 "shares once, when the market is resolved. The win is then in the wallet a few seconds after the result, not a minute "
                 "after it (Polymarket's own auto-redeem). Needs the wallet"),
    "or_confirm": (0.0, "set:settlement.confirm_official", "switch: Results & Redeem: a bet whose booked result differs from Polymarket's is "
                  "corrected when the result is read: its paper result and the paper balance. Needs the wallet (the market's result time)"),
    "or_phase_s": (0.0, "idea", "Results & Redeem: the bot looks every 5 s from the moment it was started; here the first look is this many "
                  "seconds after the first window's start (0 to 5). A replay takes the run's own looks"),
    "end_reconcile": (1.0, "idea", "switch: at a window's end the bot looks in its wallet for fills of a bet whose copy it counts as not filled (an order "
                                   "whose answer never came) and books what it finds, as the bot does (off: it does not look)"),
    "gtd_matched_full": (0.0, "const:bot.gtd_cap.MATCHED_MEANS_FULL", "switch: GTD at the cap: an answer \"matched\" is taken as filled in full (as the bot "
                                                                         "before 17 Dec 2026; off: only when the answer's amounts cover the order)"),
    "gtd_matched_at": (0.99, "const:bot.gtd_cap.MATCHED_FULL_AT", "GTD at the cap: the answer's amounts cover the order when they reach this share of "
                                                                    "its shares or of its dollars"),
    # (2.4) the 17 Dec bot's other switches and numbers that are written in its code (its UPDATE_1 fixes): each a setting here,
    # told to a simulator run as bot.consts. The bot before 17 Dec 2026 has none of them: BEFORE_DEC17 below.
    "part_fill_rests": (1.0, "const:main.PART_FILL_RESTS", "switch: the bot's older order loop (a long shot sent GTD or GTC; a regular bet with copy_fak "
                        "off): an order whose answer says it filled only in part goes on to the resting loop: watched, cancelled at its time, "
                        "every fill summed. 0, as the bot before 17 Dec 2026: the part is booked from the answer, the copy ends, and the rest "
                        "of the order stays on the book with nothing of the bot looking at it again (what it buys later is in the wallet "
                        "and on no record of the bot's)"),
    "part_fill_at": (0.99, "const:main.PART_FILL_FULL_AT", "... an order filled to this share of its shares or of its dollars counts as filled in full"),
    "confirm_record": (1.0, "const:main.CONFIRM_BY_ORDER_RECORD", "switch: the older loop, after it cancels an order: the trade list is read together with "
                       "the order's own record, and read again (confirm_wait_1 ..) while it shows fewer shares than the record; still fewer after "
                       "the last wait: the record's count is booked at the order's price. 0, as before 17 Dec 2026: one look at the trade list"),
    "confirm_wait_1": (0.25, "const:main.CONFIRM_WAITS_S[0]", "... the waits before the trade list is read again, in seconds, one after the other "
                       "(the bot's list CONFIRM_WAITS_S; under 0: no such wait, and none after it)"),
    "confirm_wait_2": (0.5, "const:main.CONFIRM_WAITS_S[1]", "... the second"),
    "confirm_wait_3": (1.0, "const:main.CONFIRM_WAITS_S[2]", "... the third"),
    "confirm_wait_4": (-1.0, "const:main.CONFIRM_WAITS_S[3]", "... a fourth (none as the bot comes)"),
    "keep_gtd": (0.0, "const:bot.rest_keeper.KEEP_REST_GTD", "switch: the rest keeper (bot/rest_keeper.py) for the regular bet's GTD / GTC copy: an order "
                 "that filled only in part is booked at once and its rest STAYS on the book on purpose; a keeper looks at it every "
                 "keep_poll_s, books what it buys (at the order's price, no fee) and cancels it in time. The copy ends there: no re-quote. "
                 "Off as the bot comes"),
    "keep_loop": (0.0, "const:bot.rest_keeper.KEEP_REST_LOOP", "switch: the same for the bot's older order loop (long shots sent GTD or GTC; a regular bet "
                  "with copy_fak off)"),
    "keep_rest_s": (0.0, "const:bot.rest_keeper.KEEP_REST_S", "the keeper: seconds a kept rest stays on the book after its order's answer (0: until its "
                    "window ends, less keep_end_margin_s)"),
    "keep_poll_s": (1.0, "const:bot.rest_keeper.KEEP_POLL_S", "the keeper: how often a kept rest is looked at (one read of the order's record)"),
    "keep_end_margin_s": (1.0, "const:bot.rest_keeper.KEEP_END_MARGIN_S", "the keeper: a rest that stays to its window's end is cancelled this long before it"),
    "keep_full_at": (0.99, "const:bot.rest_keeper.KEEP_FULL_AT", "the keeper: an order filled to this share of its shares or of its dollars has no rest worth "
                     "keeping"),
    "keep_give_up_s": (60.0, "const:bot.rest_keeper.KEEP_GIVE_UP_S", "the keeper: a rest that cannot be shown to be off the book is given up this long after "
                       "its time (a cancel went out at every try)"),
    "keep_end_on_stop": (1.0, "const:bot.rest_keeper.KEEP_END_ON_STOP", "switch: the keeper: kept rests are cancelled and booked when trading is stopped (off: "
                         "they stay on the book to their time)"),
    "keep_list_wait_1": (0.0, "const:bot.rest_keeper.KEEP_LIST_WAITS_S[0]", "the keeper, in the older loop: a part fill first seen in the order's record: the "
                         "waits before each read of the trade list for what it cost (the bot's list KEEP_LIST_WAITS_S; under 0: no such read, and "
                         "none after it; no read at all: booked at once at the order's own price)"),
    "keep_list_wait_2": (0.25, "const:bot.rest_keeper.KEEP_LIST_WAITS_S[1]", "... the second"),
    "keep_list_wait_3": (0.5, "const:bot.rest_keeper.KEEP_LIST_WAITS_S[2]", "... the third"),
    "keep_list_wait_4": (-1.0, "const:bot.rest_keeper.KEEP_LIST_WAITS_S[3]", "... a fourth (none as the bot comes)"),
    "tf_on": (0.0, "kit:toggle_fix", "switch: the toggle fix kit's halt part is in the bot (kits/toggle_fix; the simulator: --kit toggle_fix). "
                                    "Off: the bot's own halt lines, and the four settings below do nothing"),
    "tf_numbers": (1.0, "set:toggle_fix.halt_numbers", "choice: with the kit, the halt counts 1 live numbers (the live result of each bet with "
                                                       "a live fill, the open live dollars; needs the wallet), 0 paper numbers (the bot's own)"),
    "tf_stops": (0.0, "set:toggle_fix.halt_stops", "choice: with the kit, a halt stops 0 every new bet, 1 live copies only (the bet is taken "
                                                   "and stays paper)"),
    "tf_maker": (1.0, "set:toggle_fix.halt_maker", "switch: with the kit, a halt stops the long-shot maker's bids too (live copies only: it "
                                                   "bids on paper)"),
    "tf_streak": (1.0, "set:toggle_fix.halt_streak", "switch: with the kit, the losses in a row start their cooldown while a drawdown limit is "
                                                     "set too (the bot's own chain never reaches them then)"),
    "pc_on": (0.0, "set:copy_fak.paper_ceiling", "switch: the paper ceiling: no live order of a copy above the paper price plus pc_cents"),
    "pc_cents": (10.0, "set:copy_fak.paper_ceiling_cents", "the paper ceiling, cents above the paper price"),
    "pc_repeat": (0.0, "set:copy_fak.paper_ceiling_repeat", "switch: a later try whose ask is above the ceiling still goes out, at the ceiling (off: the copy stops)"),
    "ls_only": (0.0, "set:longshot.ls_only", "switch: LS only: regular bets are not copied live (they stay on paper)"),
    "ls_regular_only": (0.0, "set:longshot.regular_only", "switch: regular only: long shots, the maker's bids too, stay on paper"),
    "ls_one_per_bet": (0.0, "set:longshot.one_per_bet", "switch: one long shot per window of any kind: one at a time, a maker bid locks the window from when "
                                                        "it rests, the maker fills once and bids one side at a time"),
    "ls_max_orders": (0.0, "set:longshot.max_orders", "live orders a long shot may send in all: the sniper's tries, the maker's bids in a window "
                                                      "(0: the copy's own copy_attempts; the maker has no limit)"),
    # (2.4) the order type of a long shot's live order, and the bot's older loop for an order that rests (main.py
    # _continuous_live_copy_fill: live.py _rest_loop)
    "ls_type": (0.0, "set:longshot.order_type", "choice: a long shot's live order is sent 0 fill-and-kill, 1 fill-or-kill, 2 GTD, 3 GTC (the sniper's "
                                                "and the engine's, unless they name their own). 2 and 3 rest on the book copy_rest_s and are "
                                                "re-quoted"),
    "ls_sniper_type": (-1.0, "set:longshot.sniper_order_type", "choice: the sniper's own order type, 0 to 3 as ls_type (-1: ls_type's)"),
    "ls_engine_type": (-1.0, "set:longshot.engine_order_type", "choice: the engine's own order type (-1: ls_type's). 0 or 1: its one order at the "
                                                               "paper price plus le_cap_cents; 2 or 3: the resting loop, as the sniper's"),
    "copy_fak_on": (1.0, "set:copy_fak.enabled", "switch: a regular bet's live copy goes through the copy kit (copy_type, the cap, the sweep). Off: "
                                                 "through the bot's older loop: a GTD order at the ask plus live_slip, left on the book "
                                                 "copy_rest_s, cancelled and re-quoted, copy_attempts times"),
    "copy_rest_s": (2.0, "set:copy_trader.resting_timeout_s", "live, the older loop: a GTD or GTC order rests this long before it is cancelled and "
                                                              "re-quoted, seconds"),
    "ds_basis": (0.0, "set:day_stop.basis", "choice: the day stop measures 0 the paper book, 1 the live balance and the live results; needs the wallet"),
    "ds_follow": (0.0, "set:day_stop.follow_moves", "switch: day stop: the day's start moves with a deposit, a withdrawal or a new balance (a difference "
                                                    "between the balance and start + results that lasts ds_follow_hold_s)"),
    "ds_follow_hold_s": (120.0, "set:day_stop.follow_hold_s", "day stop: ... for this many seconds"),
    "ds_follow_min_usd": (1.0, "set:day_stop.follow_min_usd", "day stop: ... and is at least this many dollars"),
    "ds_zone": (0.0, "set:day_stop.time_zone", "choice: the day stop's clock: 0 a fixed offset (ds_utc_offset_h), or a place with its summer time: "
                                               "1 America/New_York, 2 America/Chicago, 3 America/Los_Angeles, 4 Europe/London, 5 Europe/Berlin, "
                                               "6 Asia/Tokyo, 7 Asia/Singapore, 8 Australia/Sydney (rules.py ZONES: add yours)"),
    # --- the live copy of a regular bet
    "copy_type": (0.0, "set:copy_fak.order_type", "choice: a regular bet's live copy is sent 0 fill-and-kill, 1 fill-or-kill, 2 GTD at the cap, 3 GTC at the cap"),
    "copy_stake_pct": (0.0, "set:copy_fak.stake_pct", "live: percent of the live balance on a copy (0: the bot's own stake)"),
    "copy_count_fee": (1.0, "set:copy_fak.count_fee", "switch: the bot counts the taker fee when it books a copy's fill"),
    "high_cap_cents": (-1.0, "set:copy_fak.high_cap_cents", "live: the copy's cap for a price above high_from_price (-1: the same as cap_cents)"),
    "high_from_price": (0.55, "set:copy_fak.high_from_price", "live: ... above this price"),
    "gtd_rest_s": (2.0, "set:copy_fak.rest_s", "GTD at the cap: what an order did not buy at once stays on the book this long after Polymarket's answer"),
    "gtd_check_ms": (500.0, "set:copy_fak.check_ms", "GTD at the cap: ... and is looked at this often, ms"),
    "gtd_requote_at_first": (0.0, "set:copy_fak.gtd_requote_at_first", "switch: GTD at the cap: a later order goes out at the first order's price (off: the "
                                                                        "freshest ask plus the cap plus the sweep)"),
    "gtd_round_down": (1.0, "set:copy_fak.gtd_round_down", "switch: GTD at the cap: the price is rounded DOWN to the tick (off: to the nearest)"),
    "gtd_dollar_topup": (1.0, "set:copy_fak.gtd_dollar_topup", "switch: GTD at the cap: shares are added a hundredth at a time up to Polymarket's $1 minimum"),
    "gtd_stop_when_filled": (1.0, "set:copy_fak.gtd_stop_when_filled", "switch: GTD at the cap: the order is looked at while it rests, and the rest ends when "
                                                                        "it is filled (off: it waits the whole rest)"),
    "gtd_read_trades": (1.0, "set:copy_fak.gtd_read_trades", "switch: GTD at the cap: fills are read from Polymarket's trade list (off: from the answer, else "
                                                              "the order's record at its price)"),
    "gtd_guard_cap": (1.0, "set:copy_fak.gtd_guard_cap", "switch: GTD at the cap: a booking never comes to more than the order's dollars"),
    "gtd_guard_full": (1.0, "set:copy_fak.gtd_guard_full", "switch: GTD at the cap: filled in full with only the trade's one price: the booking is the order's dollars"),
    "gtd_fee_taker_only": (1.0, "set:copy_fak.gtd_fee_taker_only", "switch: GTD at the cap: the bot counts the fee on what was bought on arrival only"),
}
PARAMS.update(MORE)

# The bot's Balance Limits (bot/balance_limits.py) and the person at the wallet ([withdrawals], tog_sim/withdraw.py).
# The bot takes up to 100 limits a side; the sweep has BL_PER_SIDE names a side (raise the number for more: nothing else changes).
BL_PER_SIDE = 3
LIMITS = {"bl_on": (1.0, "set:balance_limits.enabled", "switch: Balance Limits: the limits below act (off: none does)")}
for _side, _word in (("up", "upper"), ("lo", "lower")):
    for _n in range(1, BL_PER_SIDE + 1):
        _w = f"Balance Limits, {_word} limit {_n}"
        LIMITS.update({
            f"bl_{_side}{_n}_usd": (0.0, f"limit:{_word}:{_n}:amount", f"{_w}: it acts when its figure "
                                    + ("reaches this amount or goes above it" if _side == "up" else "goes down to this amount or below it") + " (0: no limit)"),
            f"bl_{_side}{_n}_pause": (1.0, f"limit:{_word}:{_n}:pause", f"switch: {_w}: it pauses the bot (the bot's own STOP: no new bets, open ones settle)"),
            f"bl_{_side}{_n}_alert": (0.0, f"limit:{_word}:{_n}:alert", f"switch: {_w}: it sends a Telegram alert (the person at the wallet can act on it: wd_on_alert)"),
            f"bl_{_side}{_n}_watch": (0.0, f"limit:{_word}:{_n}:watch", f"choice: {_w}: its figure: 0 Total Equity (live balance plus open live bets), 1 Live Balance, 2 Paper Balance"),
            f"bl_{_side}{_n}_hold_s": (0.0, f"limit:{_word}:{_n}:hold_s", f"{_w}: the figure must stay there this many seconds before it acts"),
            f"bl_{_side}{_n}_rearm_usd": (5.0, f"limit:{_word}:{_n}:rearm_usd", f"{_w}: it can act again once the figure has come back across the amount by this much"),
        })
HAND = {
    "running_at_start": (1.0, "sim:bot.start_trading", "switch: the bot is started (START pressed) when the data begins; off: it stays stopped until the person presses START"),
    "telegram_on": (0.0, "sim:bot.telegram", "switch: the bot's Telegram is on: its balance alert and a limit's alert go out (the person at the wallet can act on them)"),
    "alert_trigger_usd": (200.0, "set:telegram.trigger_balance", "the bot's own balance alert: a Telegram message when Total Equity is at this or over, at "
                                                                  "most every 30 minutes (needs telegram_on; it moves no money; 0: off. 200 is the bot's own "
                                                                  "value when its config has none)"),
    "alert_phase_s": (0.0, "idea", "the bot's own balance alert: when its first one went out, in seconds from the data's start (-1200: twenty minutes "
                                   "before, as in a simulator run with a 20-minute warm-up; 0: at the first pass)"),
    "wd_on": (0.0, "sim:withdrawals.enabled", "switch: the person at the wallet ([withdrawals]): money out, money in, START and Reset pressed. Timed moves "
                                              "(withdrawals.plan) come from the settings file"),
    "wd_at_usd": (0.0, "sim:withdrawals.at_usd", "the person: when the wallet's worth reaches this, money is taken out down to wd_to_usd (0: no such rule)"),
    "wd_to_usd": (0.0, "sim:withdrawals.to_usd", "the person: what is left in the wallet after a withdrawal by a rule, the bot's alert or the bot's pause"),
    "wd_on_alert": (0.0, "sim:withdrawals.on_alert", "switch: the person withdraws when the bot sends an alert"),
    "wd_on_pause": (0.0, "sim:withdrawals.on_pause", "switch: the person withdraws when the bot pauses itself (a limit's pause)"),
    "wd_below_usd": (0.0, "sim:withdrawals.below_usd", "the person: a top-up when the wallet's worth falls under this (0: never)"),
    "wd_topup_to_usd": (0.0, "sim:withdrawals.topup_to_usd", "the person: the worth after a top-up"),
    "wd_react_s": (600.0, "sim:withdrawals.react_s", "the person: seconds from the trigger to asking for the transfer"),
    "wd_react_sd_s": (0.0, "sim:withdrawals.react_sd_s", "the person: how much that varies"),
    "wd_wait_open": (1.0, "sim:withdrawals.wait_open", "switch: the person waits until no live bet is open and every win is paid"),
    "wd_claim": (0.0, "sim:withdrawals.claim", "switch: before asking, the person presses Claim for every win that waits in the wallet (matters with "
                                              "exchange.auto_redeem off and a bot that never redeems)"),
    "wd_via_chain": (0.0, "idea", "switch: a transfer is a transaction on the chain through the relayer (the simulator's withdrawals.via = "
                                  "\"chain\"): held while the relayer is out, mined like a trade, retried or failed by the chain's own rates"),
    "wd_confirm_lo_s": (20.0, "sim:withdrawals.confirm_s[0]", "the transfer: at least this long from asking until the dollars have moved"),
    "wd_confirm_hi_s": (90.0, "sim:withdrawals.confirm_s[1]", "the transfer: at most this long"),
    "wd_fail_rate": (0.0, "sim:withdrawals.fail_rate", "the transfer: the share that fail (asked again wd_retry_s later)"),
    "wd_retry_s": (120.0, "sim:withdrawals.retry_s", "the transfer: seconds until a failed one is asked again"),
    "wd_tries": (3.0, "sim:withdrawals.tries", "the transfer: tries in all"),
    "wd_fee_usd": (0.0, "sim:withdrawals.fee_usd", "the transfer: a flat cost of one withdrawal"),
    "wd_min_left_usd": (0.0, "sim:withdrawals.min_left_usd", "the person: a withdrawal never leaves less than this"),
    "wd_restart_s": (-1.0, "sim:withdrawals.restart_s", "the person: START is pressed this long after a move landed, if the bot is stopped (-1: never)"),
    "wd_reset_halt": (0.0, "sim:withdrawals.reset_halt", "switch: the person presses Reset Active Halt after a move (the halt and the daily stop-loss start again "
                                                         "from the new balance)"),
    "wd_reset_s": (30.0, "sim:withdrawals.reset_s", "the person: ... this long after the move landed (under about 18 s the bot has not read the new "
                                                    "balance yet, and the reset starts from the old one)"),
    "wd_paper": (0.0, "sim:withdrawals.paper", "choice: 0 the paper balance is left alone, 1 it is moved by the same dollars"),
    "wd_check_s": (5.0, "sim:withdrawals.check_s", "the person: looks this often"),
    "wd_phase_s": (0.0, "idea", "the person: their first look is this many seconds after the data's start (then every wd_check_s). In a simulator "
                                "run it is wherever the bot's start-up left it (about 0.03 s with this bot); a replay takes the run's own"),
}
PARAMS.update(LIMITS)
PARAMS.update(HAND)

# The cheap-side strategy (examples/bots/cheap_side.py) as an engine of the sweep: with cheap_on the bot's own decision is not
# used; each time a side's book message arrives, a side whose best ask is under cheap_under gets one order. "arg:NAME" is the
# strategy file's own setting (sim_bot.py --strategy examples/bots/cheap_side.py --arg NAME=value): strategy_args() lists them.
CHEAP = {
    "cheap_on": (0.0, "arg:-", "switch: the cheap-side strategy in place of the bot's own decision (the simulator: sim_bot.py --strategy "
                               "examples/bots/cheap_side.py). The sweep's exact lane walks it; the GPU screen does not"),
    "cheap_side": (0.0, "arg:SIDE", "choice: cheap side: it buys 0 Up, 1 Down, 2 whichever is cheap first"),
    "cheap_under": (0.6, "arg:BUY_UNDER", "cheap side: a side is cheap when its best ask is under this"),
    "cheap_usd": (5.0, "arg:STAKE", "cheap side: dollars a bet"),
    "cheap_cap_cents": (2.0, "arg:CAP_CENTS", "cheap side: the most it pays a share: the ask it saw plus this many cents"),
    "cheap_per_window": (1.0, "arg:PER_WINDOW", "cheap side: bets a window"),
    "cheap_from_s": (0.0, "arg:FROM_S", "cheap side: no bet before this many seconds into a window"),
    "cheap_last_s": (0.0, "arg:LAST_S", "cheap side: no bet in a window's last seconds"),
    "cheap_kind": (0.0, "arg:KIND", "choice: cheap side: its order is 0 fill-and-kill (take what is there), 1 fill-or-kill (all or nothing)"),
}
PARAMS.update(CHEAP)

# The bot as it was before its update of 17 Dec 2026 (UPDATE.zip): the settings that say so. gpu_check.py uses them when the bot
# folder it is given has no _halt_balance in its main.py; give them to gpu_sweep.py with --grid when you sweep for an older bot.
BEFORE_DEC17 = {"halt_basis": 0.0, "copy_grace_s": 0.0, "gtd_matched_full": 1.0, "part_fill_rests": 0.0, "confirm_record": 0.0}

ZONES = ("", "America/New_York", "America/Chicago", "America/Los_Angeles", "Europe/London", "Europe/Berlin", "Asia/Tokyo", "Asia/Singapore",
         "Australia/Sydney")                           # ds_zone: a place's clock, summer time and all (0: the fixed offset)

# A choice's or a switch's value as the bot's config has it.
# 2.2: options of the bot that were not settings of the sweep (GPU.md 14.9, item 7). Each is told to the bot under its own
# config.json name; what each does is the bot's own code (bot/indicators.py, bot/engines.py decide_ev, main.py's two
# decision calls). Two "ideas" beside them: the 17 Dec bot hands its ADX and the regime model's drift to the once-a-second
# pass and to the long shots, and NOT to the event-driven entry check (state["trade_ctx"] carries neither); the two ideas
# are that check with them, for the day the bot's code does.
MODELS = {
    "adx_on": (0.0, "set:ev.adx_filter_enabled", "switch: the bot's ADX filter: no regular entry while Wilder's ADX(14) of the five-minute candles is "
               "under adx_min. In the 17 Dec bot only the once-a-second pass's own entry is held back: the event-driven check, which makes "
               "nearly every bet, is handed no ADX (adx_events)"),
    "adx_min": (20.0, "set:ev.adx_min", "the ADX filter's floor (ev.adx_min)"),
    "adx_events": (0.0, "idea", "switch: an idea: the ADX filter also holds back the event-driven entry check (the bot's code does not: its "
                   "trade context carries no ADX)"),
    "vol_parkinson": (0.0, "set:ev.parkinson_vol_enabled", "switch: the bot's Parkinson volatility: the last 5 one-minute candles' high-low "
                      "ranges, scaled onto the close-to-close size of its 240 candles, in place of its usual volatility: in the chance, "
                      "the impulse gate and the long shots"),
    "vol_regime": (0.0, "set:ev.regime_vol_drift_enabled", "switch: the bot's regime volatility and drift: the standard deviation of the "
                   "five-minute returns it holds (200 candles), pulled toward the last 12 when they run hotter, and their mean as a "
                   "drift. Parkinson wins when both are on, as in main.py. The drift is in the pass's chance and the long shots'; "
                   "the event-driven check runs on this volatility with no drift (drift_events)"),
    "drift_events": (0.0, "idea", "switch: an idea: the regime model's drift also in the event-driven check's chance (the bot's code "
                     "does not: its trade context carries no drift)"),
    "ud_momentum_s": (10.0, "set:underdog.momentum_lookback_s", "the underdog engine's momentum look-back, seconds: Binance's price now "
                      "less its price that long ago (the bot keeps the number between 1 and 60)"),
    "ud_min_liq_usd": (20.0, "set:underdog.min_book_liquidity_usd", "the underdog engine's own thin-book number. The 17 Dec bot reads it, "
                       "keeps it at 1 or more, and uses it nowhere: every bet that is not a long shot goes by ev.min_book_liquidity_usd "
                       "(min_liq_usd). Changing it changes nothing, in the bot and here"),
}
# Price Fix (bot/price_fix.py; the bot's config.json "price_fix"): what the live copy of a paper bet is priced from. Paper is not
# touched by any of it. The exact wallet (live.py) follows each part as the bot's code has it.
PRICE_FIX = {
    "pf_first_ask": (0.0, "set:price_fix.first_ask.enabled", "switch: Price Fix first_ask: a live copy's first order is priced from the "
                     "freshest ask the bot holds when that is above the paper price (the book feed's if it is no older than "
                     "pf_first_age_ms, else the last ask REST gave or the ask the last pass saw), at most pf_first_up_cents above paper"),
    "pf_first_up_cents": (99.0, "set:price_fix.first_ask.max_up_cents", "Price Fix first_ask: the first order's base is at most this many "
                          "cents above the paper price (the bot keeps it between 0 and 99)"),
    "pf_first_age_ms": (1500.0, "set:price_fix.first_ask.max_age_ms", "Price Fix first_ask: an ask older than this is not used (50 to 10000)"),
    "pf_retry_ask": (0.0, "set:price_fix.retry_ask.enabled", "switch: Price Fix retry_ask: a later try whose socket has no fresh ask asks "
                     "Polymarket for the ASK (pf_ask_from) in place of the bot's own lookup, which is answered with the best bid"),
    "pf_ask_from": (0.0, "set:price_fix.ask_from", "choice: Price Fix: how the ask is asked: 0 both sides of /price at once, the higher "
                    "answer; 1 /price for SELL; 2 /price for BUY (answered with the best bid); 3 /book, its lowest ask"),
    "pf_fast_ask": (0.0, "set:price_fix.fast_ask.enabled", "switch: Price Fix fast_ask: every pf_fast_refresh_ms the ask of each token of "
                    "the window being traded is fetched over REST while the feed's ask of it is older than pf_fast_feed_age_ms; "
                    "first_ask reads what it kept"),
    "pf_fast_refresh_ms": (250.0, "set:price_fix.fast_ask.refresh_ms", "Price Fix fast_ask: how often (50 to 5000 ms)"),
    "pf_fast_feed_age_ms": (3000.0, "set:price_fix.fast_ask.feed_age_ms", "Price Fix fast_ask: the feed's ask counts as fresh up to this age (100 to 15000 ms)"),
    "pf_fast_timeout_ms": (800.0, "set:price_fix.fast_ask.timeout_ms", "Price Fix fast_ask: a fetch that takes longer is dropped (100 to 5000 ms)"),
    "pf_fast_phase_s": (0.0, "idea", "Price Fix fast_ask: the bot fetches every pf_fast_refresh_ms from the moment it was started; here the "
                        "first fetch is this many seconds after the data's first window opens (a run's own moments are in its reads.csv)"),
    "pf_long_shots": (0.0, "set:price_fix.long_shots.enabled", "switch: Price Fix acts on long shots too (off: a long shot's live copy is "
                      "left exactly as the bot makes it)"),
    "pf_ls_first_ask": (1.0, "set:price_fix.long_shots.first_ask", "switch: with pf_long_shots: first_ask acts on long shots"),
    "pf_ls_retry_ask": (1.0, "set:price_fix.long_shots.retry_ask", "switch: with pf_long_shots: retry_ask acts on long shots"),
    "pf_source_log": (0.0, "set:price_fix.source_log.enabled", "switch: Price Fix PRICE SOURCE lines in the bot's log: nothing else changes"),
    "pf_feed_log": (0.0, "set:price_fix.feed_log.enabled", "switch: Price Fix FEED lines in the bot's log: nothing else changes"),
    "gtd_first_ask": (1.0, "set:copy_fak.gtd_first_ask", "switch: the GTD copy's first order may be priced by Price Fix first_ask (off: always "
                      "from the paper price, whatever pf_first_ask says)"),
}
PARAMS.update(MODELS)
PARAMS.update(PRICE_FIX)
SWITCHES = {k for k, v in PARAMS.items() if v[2].startswith("switch:")}
WORDS = {
    "ls_mode": {0: "safe", 1: "aggressive"}, "ls_follow": {0: "position", 1: "either", 2: "any"},
    "ds_measure": {0: "start", 1: "high"}, "ds_carry": {0: "next_day", 1: "hours", 2: "manual"},
    "ds_maker": {0: "leave", 1: "no_new", 2: "cancel"}, "ds_flips": {0: "stop", 1: "exit", 2: "full"},
    "copy_type": {0: "FAK", 1: "FOK", 2: "GTD", 3: "GTC"}, "mk_type": {0: "GTD", 1: "GTC"}, "ls_placed_locks": {0: "taken", 1: "placed"},
    "ls_type": {0: "FAK", 1: "FOK", 2: "GTD", 3: "GTC"}, "ls_sniper_type": {-1: "", 0: "FAK", 1: "FOK", 2: "GTD", 3: "GTC"},
    "ls_engine_type": {-1: "", 0: "FAK", 1: "FOK", 2: "GTD", 3: "GTC"},
    "pf_ask_from": {0: "both", 1: "sell", 2: "buy", 3: "book"},
    "risk_fixed": {0: "percent", 1: "fixed"}, "ds_basis": {0: "paper", 1: "live"},
    "tf_numbers": {0: "paper", 1: "live"}, "tf_stops": {0: "all", 1: "live"}, "wd_paper": {0: "none", 1: "same"},
    "cheap_side": {0: "up", 1: "down", 2: "either"}, "cheap_kind": {0: "FAK", 1: "FOK"},
}
WATCH_WORDS = {0: "equity", 1: "live", 2: "paper"}
for _k in LIMITS:
    if _k.endswith("_watch"):
        WORDS[_k] = WATCH_WORDS
WHOLE_NUMBERS = {"ls_max_per_window", "halt_streak", "halt_cooldown_min", "copy_attempts", "copy_retry_ms", "ls_max_orders", "wd_tries", "cheap_per_window"}      # whole numbers in the bot's config


# ---------------------------------------------------------------- (2.4) the sizing kit's own settings, each a rule: sz_<name>
# The kit (kits/sizing, SIZING.md) keeps its settings in config.json "sizing". The exact lane runs the kit's OWN module
# (kitlane.py), so every setting of the kit acts there as it does in your bot; here each one that is a switch, a number or
# a choice gets a rule the sweep can vary: sz_<its name in config.json> (sz_max_stake_usd, sz_liq, sz_switch ...). The
# table is read off the kit's own tables (its DEFAULTS, BOOLS, CHOICES) when this file is loaded, so a setting you add
# to the kit is a rule here without a line written. Its text settings (step_list, hours_off, zones_off, the feeds'
# addresses) are no numbers: they stay as your bot's config.json has them (gpu_sweep.py --set bot.set.sizing.<name>=...).
SIZING, SIZING_5M, SIZING_TEXT, SIZING_WHY = {}, {}, (), ""


def _sizing_rules():
    global SIZING_TEXT, SIZING_WHY
    try:
        kitlane = _KitlaneStub()
        k = KL.SizingKit(KL.kit_dir(), (), {}, 15, lambda: 0.0)
    except Exception as e:                             # (no kit folder here: no sz_ rules, and --params says why)
        SIZING_WHY = f"{type(e).__name__}: {e}"
        return
    try:
        m = k.mod
        d15, d5 = m.defaults(15), m.defaults(5)
        names, choices, whole = getattr(m, "NAMES", {}), getattr(m, "CHOICES", {}), set(getattr(m, "WHOLE", ()))
        text = []
        for key, v in d15.items():
            rule, where = "sz_" + key, "set:sizing." + key
            what = str(names.get(key) or key)
            if isinstance(v, bool):
                SIZING[rule] = (1.0 if v else 0.0, where, f"switch: sizing kit: {what}")
                SWITCHES.add(rule)
            elif isinstance(v, (int, float)):
                SIZING[rule] = (float(v), where, f"sizing kit: {what}")
                if key in whole or isinstance(v, int):
                    WHOLE_NUMBERS.add(rule)
            elif isinstance(v, str) and key in choices and v in choices[key]:
                words = {i: w for i, w in enumerate(choices[key])}
                SIZING[rule] = (float(choices[key].index(v)), where, "choice: sizing kit: " + what + ": " + ", ".join(f"{i} {w}" for i, w in words.items()))
                WORDS[rule] = words
            else:
                text.append(key)
                continue
            if key in d5 and d5[key] != v and isinstance(d5[key], (int, float)) and not isinstance(d5[key], bool):
                SIZING_5M[rule] = float(d5[key])       # (the kit's own levels for a 5-minute bot)
        SIZING_TEXT = tuple(text)
    finally:
        k.close()


_sizing_rules()
# (They are NOT in PARAMS: a sweep that does not use the kit carries none of them, in its grid or in its results. A sweep
# that names one (--grid sz_max_stake_usd=...) carries that one: parse_axis, make_grid, gpu_sweep.py.)


def sizing_default(name, tf=15):
    """A sizing kit rule's value as the kit comes (a 5-minute bot: the kit's own 5-minute levels)."""
    return float(SIZING_5M[name]) if (tf <= 5 and name in SIZING_5M) else float(SIZING[name][0])
# The parts of the bot beyond its regular bet, each with the values that switch it off.
PARTS = {
    "sniper": ({"ls_sniper": 0.0}, "the sniper's long shots"),
    "engine": ({"ls_engine": 0.0}, "engine long shots"),
    "maker": ({"ls_maker": 0.0}, "the maker's resting bids"),
    "flips": ({"flip_on": 0.0}, "flips"),
    "exits": ({"tp_sl_on": 0.0}, "early exits of underdog bets"),
    "underdog": ({"underdog_on": 0.0}, "the underdog engine"),
    "halt": ({"halt_on": 0.0}, "the halt"),
    "day_stop": ({"day_stop_on": 0.0}, "the day stop"),
    "loop_entries": ({"loop_entries": 0.0}, "regular bets entered by the once-a-second pass"),
    "event_entries": ({"event_entries": 0.0}, "regular bets entered on the event path"),
    # the wallet's parts: the paper book is the same with or without them (but for a flip a refused live sell stops)
    "live_regular": ({"live_regular": 0.0}, "the live copies of regular bets"),
    "live_longshots": ({"ls_live": 0.0}, "the live orders of long shots"),
    "live_sells": ({"live_sells": 0.0}, "the live sells of flips and early exits"),
}
WALLET_PARTS = ("live_regular", "live_longshots", "live_sells")
LONGSHOTS_OFF = {"ls_sniper": 0.0, "ls_engine": 0.0, "ls_maker": 0.0}


def bot_value(name, v):
    """A setting's value as the bot's config.json takes it: true/false, a word, a whole number, HH:MM, or the number."""
    v = float(v)
    if name in SWITCHES:
        return v > 0
    if name in WORDS:
        return WORDS[name][int(round(v))]
    if name in WHOLE_NUMBERS:
        return int(round(v))
    if name == "ds_day_start_h":
        m = int(round(v * 60.0)) % 1440
        return f"{m // 60:02d}:{m % 60:02d}"
    if name == "ds_utc_offset_h":
        m = int(round(abs(v) * 60.0))
        return "UTC" if m == 0 else f"{'+' if v > 0 else '-'}{m // 60:02d}:{m % 60:02d}"
    return v

# The decision's rules, each with the values that switch it off (gpu_sweep.py --rules-off and --each-rule-off,
# gpu_look.py --rules-off). The values are chosen so that they switch the same rule off in the bot's own code, where
# the bot can be told at all:
#   impulse: with both numbers at 0 the bot still asks that Binance did not move AGAINST the bet, so both go far below 0;
#   late_cutoff: the bot's entry check stops 5 seconds before the end whatever this says;
#   rsi: 70 and 30 are written into the bot's decision, so the bot cannot run without it until that is a setting.
RULES = {
    "edge": ({"ev_threshold": -1.0}, "the edge needed: the chance minus the ask (ev_threshold)"),
    "min_prob": ({"min_prob": 0.0}, "the chance needed for the side (min_prob)"),
    "min_price": ({"min_entry_price": 0.0}, "no bet under a price (min_entry_price)"),
    "late_cutoff": ({"late_cutoff_s": 5.0}, "no bet late in the window (late_cutoff_s); its last 5 seconds stay shut"),
    "impulse": ({"impulse_vol_mult": -1e6, "impulse_min_bps": -1.0}, "Binance must have moved the bet's way (impulse_vol_mult, impulse_min_bps)"),
    "exhaustion": ({"exhaustion_bars": 1e6}, "no bet into a long Heikin-Ashi streak (exhaustion_bars)"),
    "rsi": ({"rsi_hi": 1e9, "rsi_lo": -1e9}, "no UP bet with RSI over 70, no DOWN bet under 30 (rsi_hi, rsi_lo; not a switch in the bot)"),
    "thin_book": ({"min_liq_usd": 0.0}, "no bet into a thin book (min_liq_usd)"),
}


def defaults(tf):
    d = {k: v[0] for k, v in PARAMS.items()}
    d["late_cutoff_s"] = 30.0 if tf <= 5 else 45.0
    if tf <= 5:
        d.update(SIZING_5M)
    return d


def parse_axis(text):
    """'name=0.03,0.04,0.05' or 'name=0.50:0.70:0.01' (from:to:step, both ends in) -> (name, [values])."""
    name, _, vals = text.partition("=")
    name = name.strip()
    if name not in PARAMS and name not in SIZING:
        raise ValueError(f"--grid {name}: no such setting (the sweep has: {', '.join(PARAMS)}; and the sizing kit's own, sz_<name>: "
                         f"gpu_sweep.py --params)")
    out = []
    for part in vals.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b, st = (float(x) for x in part.split(":"))
            n = int(math.floor((b - a) / st + 1e-9)) + 1
            out += [round(a + i * st, 10) for i in range(max(0, n))]
        else:
            out.append(float(part))
    if not out:
        raise ValueError(f"--grid {text}: no values")
    return name, out


def make_grid(axes, tf, random_n=0, seed=1, base=None):
    """Every combination of the axes' values (or random_n random picks of them) -> {name: array of S values}, the base
    setting (the bot as it is, with any single-valued axis applied) first. base: values the bot itself starts from that
    are not the sweep's built-in ones (its own config.json and code, read by tog_sim/botview.py)."""
    base = dict(defaults(tf), **(base or {}))
    names = [n for n, _ in axes]
    for n, vals in axes:
        if n in SIZING:                                # (2.4) a sizing kit rule the sweep names: it gets a column (no other does)
            base.setdefault(n, sizing_default(n, tf))
        if len(vals) == 1:
            base[n] = vals[0]
    if random_n:
        rng = np.random.default_rng(seed)
        combos = [tuple(vals[rng.integers(len(vals))] for _, vals in axes) for _ in range(random_n)]
    else:
        combos = list(itertools.product(*[v for _, v in axes])) if axes else []
    first = tuple(base[n] for n in names)
    combos = [first] + [c for c in dict.fromkeys(combos) if c != first]
    grid = {k: np.full(len(combos), float(v), dtype=np.float64) for k, v in base.items()}
    for j, n in enumerate(names):
        grid[n] = np.array([c[j] for c in combos], dtype=np.float64)
    return grid, names


def from_sim(used):
    """(2.4) {rule: value} for the sweep's rules that are settings of the simulator itself (their place "sim:section.name":
    the two balances the bot starts with, the cycles, the person at the wallet ...), read from a run's own settings as
    written (settings_used.json "settings"): what a replay of that run, or a sweep on its own beside it, must hold."""
    out = {}
    for k, (_, where, _) in PARAMS.items():
        if not where.startswith("sim:"):
            continue
        path, place = where[4:], None
        if path.endswith("]"):
            path, _, i = path[:-1].rpartition("[")
            place = int(i)
        sec, _, name = path.partition(".")
        v = (used.get(sec) or {}).get(name)
        if place is not None:
            v = v[place] if isinstance(v, (list, tuple)) and place < len(v) else None
        if isinstance(v, bool):
            out[k] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            out[k] = float(v)
        elif isinstance(v, str) and k in WORDS:
            hit = [n for n, w in WORDS[k].items() if w == v.strip().lower() or w == v.strip()]
            if hit:
                out[k] = float(hit[0])
    if "peak_x" in out and not (used.get("cycles") or {}).get("enabled"):
        out["peak_x"] = 0.0                            # (the rule's 0 is "no cycles": the simulator's own switch, cycles.enabled)
    return out


def _lists():
    """{"module.NAME": [rule of place 0, of place 1, ...]} for the rules that are places in a list the bot's code holds."""
    out = {}
    for k, (_, where, _) in PARAMS.items():
        if where.startswith("const:") and where.endswith("]"):
            name, _, i = where[6:-1].rpartition("[")
            out.setdefault(name, {})[int(i)] = k
    return {name: [places[i] for i in sorted(places)] for name, places in out.items()}


LISTS = _lists()                                       # (2.4) lists of numbers in the bot's code, a rule a place


def list_of(setting, name):
    """The list a setting holds for one of the bot's lists (LISTS): its places in turn up to the first that is under 0."""
    out = []
    for k in LISTS[name]:
        v = float(setting.get(k, PARAMS[k][0]))
        if v < 0:
            break
        out.append(v)
    return out


def to_bot(setting, tf, base=None):
    """One setting -> (bot.set lines, bot.consts lines, sim lines, ideas): how the full simulator is told to run it.
    A value is told when it is not the base's. base: the setting the bot starts from by itself (its own config.json and
    code, as tog_sim/botview.py reads them); None: the values the sweep comes with."""
    base, sets, consts, sims, ideas = dict(defaults(tf), **(base or {})), {}, {}, {}, []
    for k, v in setting.items():
        if k not in PARAMS or abs(float(v) - float(base[k])) < 1e-12:
            continue
        where = PARAMS[k][1]
        if where.startswith("set:"):
            name = where[4:]
            if k == "max_odds_cents":
                sets["ev.max_odds_enabled"], sets[name] = v > 0, float(v)
            elif k == "cap_cents":
                sets["copy_fak.cap_cents"] = float(v)
                if float(setting.get("high_cap_cents", -1.0)) < 0:     # (-1: the high cap moves with it)
                    sets["copy_fak.high_cap_cents"] = float(v)
            elif k == "high_cap_cents":
                if float(v) >= 0:
                    sets[name] = float(v)
            elif k == "ds_zone":
                if int(round(float(v))) > 0:           # a place's clock goes in place of the fixed offset
                    sets[name] = ZONES[int(round(float(v)))]
            elif k == "ds_utc_offset_h" and int(round(float(setting.get("ds_zone", 0.0)))) > 0:
                pass
            else:
                sets[name] = bot_value(k, v)
        elif where.startswith("const:") and where.endswith("]"):
            pass                                       # (2.4) a place in a list the bot's code holds: the whole list, below
        elif where.startswith("const:"):
            consts[where[6:].format(tf=tf)] = int(v) if k == "exhaustion_bars" else (float(v) > 0) if k in SWITCHES else float(v)
        elif where.startswith("sim:"):
            sims[where[4:]] = bot_value(k, v) if (k in WORDS or k in WHOLE_NUMBERS) else (float(v) > 0) if k in SWITCHES else float(v)
            if k == "peak_x" and v > 0:
                sims["cycles.enabled"] = True
        elif where.startswith(("limit:", "kit:", "arg:")):
            pass                                       # (the limits: below, as the bot's two lists; a kit: kits_for; a strategy's own: strategy_args)
        else:
            ideas.append(k)
    if sims.get("cycles.enabled"):                     # a cycle starts with what the book starts with
        sims["cycles.start"] = float(setting.get("start_usd", base["start_usd"]))
    lim, lim0 = limits_of(dict(base, **setting)), limits_of(base)
    for word, rows in lim.items():                     # Balance Limits as config.json has them: a list a side
        if rows or lim0[word]:
            if rows != lim0[word] or not lim0[word]:
                sets["balance_limits." + word] = rows
    for name, places in LISTS.items():                 # (2.4) a list of the bot's code (waits ...): told whole when a place differs
        now_, was_ = list_of(dict(base, **setting), name), list_of(base, name)
        if now_ != was_:
            consts[name] = now_
    lo, hi = sims.pop("withdrawals.confirm_s[0]", None), sims.pop("withdrawals.confirm_s[1]", None)
    if lo is not None or hi is not None:
        sims["withdrawals.confirm_s"] = [float(base["wd_confirm_lo_s"] if lo is None else lo), float(base["wd_confirm_hi_s"] if hi is None else hi)]
    return sets, consts, sims, ideas


def _hours(text):
    """"06:30" -> 6.5; "+05:30" / "-05:00" / "UTC+5" / "UTC" -> hours; None when it is not written that way."""
    t = str(text).strip().upper()
    if t in ("UTC", "Z", "GMT", ""):
        return 0.0
    for pre in ("UTC", "GMT"):
        if t.startswith(pre):
            t = t[len(pre):]
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("+-")
    try:
        if ":" in t:
            h, m = t.split(":", 1)
            return sign * (int(h) + int(m) / 60.0)
        return sign * float(t)
    except ValueError:
        return None


class _Absent:
    """The bot reads this path, and holds no value for it now: its code's own value is in force."""
    def __repr__(self):
        return "ABSENT"


ABSENT = _Absent()


def rule_value(name, v):
    """A value as the bot holds it -> the setting's number (bot_value the other way round). None: it cannot be read as one
    (a word the sweep does not know, a text where a number belongs)."""
    if v is None:
        return None
    if name in SWITCHES:
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        if isinstance(v, (int, float)) and v in (0, 1):
            return float(v)
        if isinstance(v, str) and v.strip().lower() in ("true", "false", "1", "0", "on", "off", "yes", "no"):
            return 1.0 if v.strip().lower() in ("true", "1", "on", "yes") else 0.0
        return None
    if name in WORDS:
        if isinstance(v, str):
            for i, w in WORDS[name].items():
                if w.lower() == v.strip().lower():
                    return float(i)
        return None
    if name == "ds_day_start_h":
        if isinstance(v, str):
            h = _hours(v)
            return None if h is None else h % 24.0
        return None
    if name in ("ds_utc_offset_h", "ds_zone"):
        return None                                    # (one text holds both: from_bot reads it)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def from_bot(get, tf, asked=None):
    """What the bot holds, read back as a setting: to_bot the other way round, for the rules that live in its config.

    get(path) -> the value the loaded bot holds for a config path ("ev.min_prob"), or KeyError when it holds none (it does
    not read that path). asked: the setting that was asked, for the rules where one text of the bot's stands for two
    settings (a setting the bot's value says nothing about keeps its asked value).
    -> ({rule: value}, [rules whose path the bot does not hold], [rules whose held value is not a number the sweep knows])"""
    asked = asked or {}
    out, unread, unknown = {}, [], []
    own = defaults(tf)

    def held(path):
        try:
            return True, get(path)
        except KeyError:
            return False, None

    for k, (d, where, _) in PARAMS.items():
        if not where.startswith("set:"):
            continue
        path = where[4:]
        ok, v = held(path)
        if not ok:
            unread.append(k)
            continue
        if v is ABSENT or (k in WORDS and isinstance(v, str) and not v.strip()):
            if k == "high_cap_cents" and float(asked.get(k, -1.0)) < 0:
                out[k] = float(asked.get(k, -1.0))
            elif k == "ds_utc_offset_h" and float(asked.get("ds_zone", 0.0)) > 0:
                out[k] = float(asked.get(k, own[k]))
            else:
                out[k] = float(own[k])                 # no value held: the code's own, which is the sweep's built-in value
            continue
        if k == "max_odds_cents":                      # two values of the bot's: the switch and the cents
            ok2, on = held("ev.max_odds_enabled")
            cents = rule_value("max_odds_cents", v)
            if cents is None:
                unknown.append(k)
            else:
                out[k] = cents if (not ok2 or on is ABSENT or rule_value("flip_on", on)) else 0.0
        elif k == "high_cap_cents":                    # -1 asked: "as the cap": kept when the bot holds the cap's value
            ok2, cap = held("copy_fak.cap_cents")
            h = rule_value(k, v)
            if h is None:
                unknown.append(k)
            elif float(asked.get(k, -1.0)) < 0 and ok2 and isinstance(cap, (int, float)) and abs(float(cap) - h) < 1e-9:
                out[k] = float(asked.get(k, -1.0))
            else:
                out[k] = h
        elif k in ("ds_zone", "ds_utc_offset_h"):      # one text: a place's clock, or hours ahead of UTC
            text = v if isinstance(v, str) else ""
            zone = next((i for i, z in enumerate(ZONES) if i and z.lower() == text.strip().lower()), 0)
            if k == "ds_zone":
                out[k] = float(zone)
                if not zone and text and _hours(text) is None:
                    unknown.append(k)                  # a place the sweep's list does not have
            elif zone:
                out[k] = float(asked.get(k, d))        # the place's clock is in force: the fixed offset says nothing
            else:
                h = _hours(text)
                if h is None:
                    if not text:
                        unknown.append(k)
                    else:
                        out[k] = float(asked.get(k, d))
                else:
                    out[k] = h
        else:
            x = rule_value(k, v)
            if x is None:
                unknown.append(k)
            else:
                out[k] = x
    # Balance Limits: the two lists
    for side, word in (("up", "upper"), ("lo", "lower")):
        ok, n = held(f"balance_limits.{word}.#")
        if not ok or n is ABSENT:
            unread += [f"bl_{side}{i}_usd" for i in range(1, BL_PER_SIDE + 1) if float(asked.get(f"bl_{side}{i}_usd", 0.0)) > 0]
            continue
        want = [i for i in range(1, BL_PER_SIDE + 1) if float(asked.get(f"bl_{side}{i}_usd", PARAMS[f"bl_{side}{i}_usd"][0])) > 0]
        n = int(n or 0)
        for j, i in enumerate(want):                   # the j-th limit of the list is the j-th asked limit that is on
            if j >= n:
                out[f"bl_{side}{i}_usd"] = 0.0         # the bot holds no such limit: it is not there
                continue
            for key, name in (("amount", "usd"), ("alert", "alert"), ("pause", "pause"), ("watch", "watch"), ("hold_s", "hold_s"), ("rearm_usd", "rearm_usd")):
                ok2, v = held(f"balance_limits.{word}.{j}.{key}")
                if not ok2 or v is ABSENT:
                    continue
                rule = f"bl_{side}{i}_{name}"
                if name == "watch":
                    x = next((float(a) for a, w in WATCH_WORDS.items() if isinstance(v, str) and w == v.strip().lower()), None)
                elif name in ("alert", "pause"):
                    x = rule_value("flip_on", v)
                else:
                    x = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                if x is None:
                    unknown.append(rule)
                else:
                    out[rule] = x
            ok2, on = held(f"balance_limits.{word}.{j}.on")
            if ok2 and on is False:
                out[f"bl_{side}{i}_usd"] = 0.0
        if n > len(want):                              # limits the bot holds that the setting has no place for
            unknown.append(f"balance_limits.{word}: {n} held, {len(want)} asked")
    ok_ps, ps_on = held("price_stream.enabled")        # (2.3) the stream switched off whole: none of its uses is on, whatever
    if ok_ps and ps_on is False:                       # each use's own switch says (bot/polybolt.py use())
        for rule in ("ls_chance_stream", "ps_settle"):
            if rule in out:
                out[rule] = 0.0
    return out, unread, unknown


def limits_of(setting):
    """{"upper": [limit, ...], "lower": [...]} as config.json's balance_limits block takes them, from the bl_ settings."""
    out = {"upper": [], "lower": []}
    for side, word in (("up", "upper"), ("lo", "lower")):
        for n in range(1, BL_PER_SIDE + 1):
            g = lambda name: float(setting.get(f"bl_{side}{n}_{name}", PARAMS[f"bl_{side}{n}_{name}"][0]))
            if g("usd") > 0:
                out[word].append({"on": True, "name": f"{word} {n}", "amount": g("usd"), "alert": g("alert") > 0, "pause": g("pause") > 0,
                                  "watch": WATCH_WORDS[int(round(g("watch")))], "hold_s": g("hold_s"), "rearm_usd": g("rearm_usd")})
    return out


def strategy_args(setting, tf):
    """The cheap-side strategy's own settings for a setting with cheap_on: ["NAME=value", ...] for sim_bot.py --arg (every one,
    so the run does not depend on the file's own values); [] when cheap_on is off."""
    if float(setting.get("cheap_on", 0.0)) <= 0:
        return []
    out = []
    for k, (as_it_comes, where, _) in CHEAP.items():
        if where == "arg:-":
            continue
        out.append(f"{where[4:]}={bot_value(k, setting.get(k, as_it_comes))}")
    return out


KIT_OF = {"day_stop.": "daystop", "toggle_fix.": "toggle_fix", "sizing.": "sizing"}       # a config.json block -> the kit that reads it
KIT_BLOCKS = tuple(k.rstrip(".") for k in KIT_OF)


def kits_for(setting, tf):
    """The kits the full simulator must put into its copy of the bot to run this setting (sim_run.py --kit NAME): a setting
    that lives in a kit's block of config.json and is not as it comes, or a "kit:" switch that is on."""
    base, out = defaults(tf), []                       # (against the sweep's own values: a kit's block is as it comes when the kit is not in)
    for k, v in setting.items():
        if k not in PARAMS or abs(float(v) - float(base[k])) < 1e-12:
            continue
        where = PARAMS[k][1]
        name = where[4:] if where.startswith("kit:") else next((kit for pre, kit in KIT_OF.items() if where.startswith("set:" + pre)), None)
        if name and name not in out:
            out.append(name)
    return out


def rules_grid(base, tf, rules=None):
    """The settings for "what is each rule worth": the base, the base with each rule off in turn, the base with all of
    them off. Returns ({name: array}, [a label per setting])."""
    start = dict(defaults(tf), **(base or {}))
    names = list(rules or RULES)
    rows, labels = [dict(start)], ["base"]
    for r in names:
        rows.append(dict(start, **RULES[r][0]))
        labels.append("no_" + r)
    every = dict(start)
    for r in names:
        every.update(RULES[r][0])
    rows.append(every)
    labels.append("no_rules")
    return {k: np.array([row[k] for row in rows], dtype=np.float64) for k in start}, labels


def parts_grid(base, tf, parts=None):
    """The settings for "what is each part of the bot worth": the base, the base with each part that is on switched off in
    turn, and the regular bets alone (every other part off). Returns ({name: array}, [a label per setting])."""
    start = dict(defaults(tf), **(base or {}))
    rows, labels = [dict(start)], ["base"]
    alone = dict(start)
    for part in (parts or PARTS):
        off = PARTS[part][0]
        if part not in ("loop_entries", "event_entries") + WALLET_PARTS:
            alone.update(off)
        if part in ("exits", "event_entries") or all(start[k] == v for k, v in off.items()):
            continue                                   # off already, or only there with another part (exits: with the underdog engine)
        rows.append(dict(start, **off))
        labels.append("no_" + part)
    rows.append(alone)
    labels.append("regular_alone")
    return {k: np.array([row[k] for row in rows], dtype=np.float64) for k in start}, labels
