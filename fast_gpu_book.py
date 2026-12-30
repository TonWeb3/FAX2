"""The SCREEN's paper book for ONE setting, in plain Python: what the fast walk on the GPU (gpu_whole.py) computes, and what
gpu_check.py holds that walk to, bet for bet.

This is the whole bot's paper book as the sweep had it up to 2.0. From 2.1 the sweep has two lanes (GPU.md): the screen,
which tries thousands of settings at once and takes some things roughly, and the exact lane (whole.py, live.py,
maker.py), which follows the bot step for step and is checked against the full simulator order by order. The screen is
kept as it was, so that its numbers are still the numbers its own check proves; what it takes roughly is listed in
GPU.md, and every setting a sweep reports as `exact` has been through the exact lane.

Roughly here, exactly in whole.py: the maker (a bid rests from one moment to the next, a seller at or under it fills it
whole); long shots are looked at on the event path only (the bot's pass looks too); the book of the moment however old
(the bot leaves a book alone that is older than ev.max_book_age_s); the order in which a pass's own bet and a long shot
of the same instant are booked; a paper balance at nothing is not set back; take_profit_cents 0 and stop_loss_pct 0 are
"off" here (they are 25 and 50 in the bot).

Everything below is the 2.0 file, unchanged but for this note and the wallet it keeps (screen_wallet.py).
"""

import collections
import math

import numpy as np

import fast_rules as P

SQ2 = math.sqrt(2.0)
CTX_GONE_S = 6.0                      # the pass publishes no entry context with this little left (main.py: time_left_min > 0.1)
FINAL_S = 5.0                         # the regular check stops this long before the end (evaluate_entry)
SETTLE_S = 0.6                        # a window's result when the next window is not in the data: this long after its end
EPS = 1e-9


def _phi(z):
    return 0.5 * P._erfc(-np.asarray(z, dtype=np.float64) / SQ2)


def ls_chance(c, v, strike, length):
    """The long shots' chance of UP at each cell (main.py evaluate_longshot). From Polymarket's price stream when its
    price is there (_ps_chance -> bot/longshot.py prob_up_twap: the chance that the closing 60-second average ends at
    or above the strike), else from Binance (prob_up_exact)."""
    f = lambda k: np.asarray(c[k], dtype=np.float64)
    n = np.maximum(0.0, length - f("tsec"))
    spot, s5 = f("spot"), f("sig") * v["sigma_x"] * math.sqrt(300.0)                # sigma_5m
    with np.errstate(divide="ignore", invalid="ignore"):
        n5 = np.maximum(n, 0.5) / 300.0
        z = (np.log(strike / spot) + 0.5 * s5 * s5 * n5) / (s5 * np.sqrt(n5))
        p_bin = np.clip(0.5 * P._erfc(z / SQ2), 0.0, 1.0)
        p_bin = np.where(s5 > 0, p_bin, np.where(spot > strike, 1.0, np.where(spot < strike, 0.0, 0.5)))
        p_bin = np.where((spot > 0) & (strike > 0), p_bin, 0.5)
        if v["ls_chance_stream"] <= 0:
            return p_bin
        og, oo, oc = f("og"), f("oo"), f("oc")
        live = strike + og
        vol = np.where((s5 > 0) & (live > 0), s5 * live / math.sqrt(300.0), 6.0)    # dollars per square-root second
        elapsed = 60.0 - n
        obs = np.where(np.isfinite(oo) & (oc >= 0.5 * elapsed), oo, og)             # too little of the minute seen: flat at the price now
        gap = np.where(n <= 60.0, (obs * elapsed + og * n) / 60.0, og)              # the expected closing average, less the strike
        sd = np.where(n <= 60.0, vol * np.sqrt(n ** 3 / 3.0) / 60.0, vol * np.sqrt(np.maximum(n - 40.0, 0.0)))
        sd = np.maximum(np.maximum(sd, v["ls_sd_floor"]), 1e-9)
        return np.where(np.isfinite(og), _phi(gap / sd), p_bin)


def decide_ev(p_up, c, v, sig, min_entry, max_odds, late=None, length=None, rsi=None, hag=None, har=None):
    """bot/engines.py decide_ev for an array of cells, with the bot's own rules only -> enter, up, p, price, ev."""
    f = lambda k: np.asarray(c[k], dtype=np.float64)
    ask_u, ask_d, spot, imp = f("ask_u"), f("ask_d"), f("spot"), f("imp")
    rsi = f("rsi") if rsi is None else rsi
    hag, har = (f("hag") if hag is None else hag), (f("har") if har is None else har)
    with np.errstate(invalid="ignore", divide="ignore"):
        ev_u, ev_d = p_up - ask_u, (1.0 - p_up) - ask_d
        if max_odds > 0:
            uo, do = ask_u <= max_odds, ask_d <= max_odds
            up, ok = np.where(uo & ~do, True, np.where(do & ~uo, False, ev_u >= ev_d)), uo | do
        else:
            up, ok = ev_u >= ev_d, np.ones(np.shape(p_up), dtype=bool)
        p, ev, price = np.where(up, p_up, 1.0 - p_up), np.where(up, ev_u, ev_d), np.where(up, ask_u, ask_d)
        ok = ok & np.isfinite(p_up) & np.isfinite(ask_u) & np.isfinite(ask_d)
        ok &= np.where(up, hag, har) < v["exhaustion_bars"]
        ok &= ~(up & (rsi > v["rsi_hi"])) & ~(~up & (rsi < v["rsi_lo"]))
        ok &= price >= min_entry
        if late is not None:
            ok &= (length - f("tsec")) > late
        ok &= (p >= v["min_prob"]) & (ev >= v["ev_threshold"])
        need = np.maximum(spot * v["impulse_min_bps"], spot * sig * math.sqrt(P.IMPULSE_S) * v["impulse_vol_mult"])
        ok &= np.isfinite(imp) & (np.where(up, imp, -imp) >= need)
    return {"enter": ok, "up": up, "p": p, "price": price, "ev": ev}


def underdog(c, v, tf, strike):
    """bot/underdog.py decide for an array of cells -> enter, up, p, price, ev (the chance is the regular model's)."""
    f = lambda k: np.asarray(c[k], dtype=np.float64)
    length = tf * 60.0
    left = length - f("tsec")
    ask_u, ask_d, spot, mom = f("ask_u"), f("ask_d"), f("spot"), f("mom")
    with np.errstate(invalid="ignore", divide="ignore"):
        p_up = P.chance_up(f("x"), f("sig") * v["sigma_x"], left)
        cu, cd = ask_u <= v["ud_max_price"], ask_d <= v["ud_max_price"]
        ev_u, ev_d = p_up - ask_u, (1.0 - p_up) - ask_d
        up = np.where(cu & cd, ev_u >= ev_d, cu)                                    # the better edge; a tie goes to UP
        p, ev, price = np.where(up, p_up, 1.0 - p_up), np.where(up, ev_u, ev_d), np.where(up, ask_u, ask_d)
        z = np.abs(spot - strike) / (spot * f("s1m") * np.sqrt(np.maximum(left / 60.0, 1.0 / 60.0)))
        ok = (cu | cd) & np.isfinite(p_up) & ~(z > v["ud_max_sigma"]) & (p >= v["ud_min_prob"]) & (ev >= v["ud_min_ev"])
        if v["ud_momentum"] > 0:
            ok &= ~np.isfinite(mom) | np.where(up, mom > 0, mom < 0)
        ok &= (f("tsec") >= np.asarray(c.get("ready", 0.0), dtype=np.float64))
    return {"enter": ok, "up": up, "p": p, "price": price, "ev": ev}


def band_ok(ask, p, v):
    """bot/longshot.py decide, one side: its ask is in the sniper's band and the sniper's own minimums hold."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (ask > 0) & (ask >= v["ls_ask_min"]) & (ask <= v["ls_ask_max"]) & (ask <= v["ls_max_price"])
        if v["ls_min_chance"] > 0:
            ok = ok & ~(p < v["ls_min_chance"])
        if v["ls_min_multiple"] > 0:
            ok = ok & ~(p / ask < v["ls_min_multiple"])
    return ok


def band_pick(cu, cd, mult_u, mult_d):
    """bot/longshot.py decide: of the sides in the band, the one with the larger chance / price (a tie goes to UP)."""
    return cu and (not cd or mult_u >= mult_d)


class Halt:
    """bot/halt.py HaltGuard on the book's own clock. record() is its record_result, check() its check."""

    def __init__(self, v, t):
        self.on = v["halt_on"] > 0
        self.loss, self.dd = max(0.0, v["halt_daily_loss_usd"]), min(100.0, max(0.0, v["halt_drawdown_pct"]))
        self.max_losses, self.cool_s = max(0, int(v["halt_streak"])), max(1, int(v["halt_cooldown_min"])) * 60.0
        self.max_open = max(0.0, v["halt_max_open_usd"])
        self.day, self.daily, self.peak, self.losses, self.cool_until, self.dd_halted = int(t // 86400), 0.0, None, 0, 0.0, False
        self.trips = collections.Counter()

    def _roll(self, t):
        if int(t // 86400) != self.day:
            self.day, self.daily = int(t // 86400), 0.0

    def record(self, pnl, bal, t):
        self._roll(t)
        self.daily += pnl
        if bal > 0 and (self.peak is None or bal > self.peak):
            self.peak = bal
        if pnl < 0:
            self.losses += 1
        elif pnl > 0:
            self.losses = 0
        if not self.on:
            return None
        why = None
        if self.loss > 0 and self.daily <= -self.loss:
            why = "daily_loss"
        elif self.dd > 0 and self.peak and self.peak > 0:              # as the bot's: with a drawdown limit set, the streak rule is never reached
            if max(0.0, (self.peak - bal) / self.peak * 100.0) >= self.dd:
                self.dd_halted, why = True, "max_drawdown"
        elif self.max_losses > 0 and self.losses >= self.max_losses:
            self.cool_until, why = t + self.cool_s, "consecutive_losses"
        if why:
            self.trips[why] += 1
        return why

    def check(self, bal, open_usd, t):
        """"" to go on, or why not."""
        if not self.on:
            return ""
        self._roll(t)
        if bal > 0 and (self.peak is None or bal > self.peak):
            self.peak = bal
        if self.loss > 0 and self.daily <= -self.loss:
            return "halt_daily_loss"
        if self.dd_halted:
            return "halt_max_drawdown"
        if self.dd > 0 and self.peak and self.peak > 0 and max(0.0, (self.peak - bal) / self.peak * 100.0) >= self.dd:
            self.dd_halted = True
            self.trips["max_drawdown"] += 1
            return "halt_max_drawdown"
        if self.cool_until > t:
            return "halt_cooldown"
        if self.max_open > 0 and open_usd >= self.max_open:
            return "halt_max_open"
        return ""


class DayStop:
    """The day stop kit's rules (bot/day_stop.py: tick, result, entry, flip_held, maker_hold), paper basis. `eq` is the
    balance plus the open bets at what they cost."""

    def __init__(self, v):
        self.on, self.act = v["day_stop_on"] > 0, v["ds_act"] > 0
        self.level, self.high_rule, self.up = v["ds_level_pct"], v["ds_measure"] > 0, v["ds_up_pct"]
        self.shift = (v["ds_day_start_h"] - v["ds_utc_offset_h"]) * 3600.0          # the day's start in UTC seconds after midnight
        self.carry, self.hours = int(round(v["ds_carry"])), v["ds_carry_hours"]
        self.entries, self.longshots = v["ds_entries"] > 0, v["ds_longshots"] > 0
        self.maker, self.flips = int(round(v["ds_maker"])), int(round(v["ds_flips"]))
        self.start = self.high = self.next_t = self.until = None
        self.results, self.stopped, self.stops, self.refused = 0.0, False, 0, collections.Counter()

    def _begin(self, t, eq, new_day, keep):
        if new_day or self.next_t is None:
            self.next_t = (math.floor((t - self.shift) / 86400.0) + 1) * 86400.0 + self.shift
        self.start = self.high = self.until = None
        self.results, self.stopped = 0.0, bool(keep)
        self._take(eq)

    def _take(self, eq):
        if self.start is None and eq is not None and eq - self.results > 0:
            self.start = eq - self.results
            self.high = max(self.start, eq)

    def _due(self, t):
        return self.next_t is None or t >= self.next_t or (self.until is not None and t >= self.until)

    def _turn(self, t, eq):
        if self.next_t is None or t >= self.next_t:
            self._begin(t, eq, True, self.stopped and self.carry == 2)             # by hand only: a new day, still stopped
        elif self.until is not None and t >= self.until:
            self._begin(t, eq, False, False)

    def _hit(self, pct):
        if pct <= 0 or self.start is None:
            return False
        if self.high_rule:
            return self.start + self.results <= self.high * (1.0 - pct / 100.0)
        return self.results <= -pct / 100.0 * self.start

    def _judge(self, t):
        if not self.on or self.start is None or self.start <= 0:
            return
        if (self._hit(self.level) or (self.up > 0 and self.results >= self.up / 100.0 * self.start)) and self.act and not self.stopped:
            self.stopped, self.stops = True, self.stops + 1
            self.until = t + self.hours * 3600.0 if self.carry == 1 else None

    def tick(self, t, eq):                             # the pass's look
        if self._due(t):
            self._turn(t, eq)
        self._take(eq)
        self._judge(t)

    def result(self, pnl, t, eq):                      # a settled bet (eq: after it was paid)
        if self._due(t):
            self._turn(t, None)                        # the new start is taken below, before this result
        self.results += pnl
        self._take(eq)
        if self.start is not None:
            self.high = max(self.high, self.start + self.results)
        self._judge(t)

    def _held(self, t, eq):
        if not (self.on and self.act and self.stopped):
            return False
        if self._due(t):
            self._turn(t, eq)
        return self.on and self.act and self.stopped

    def entry(self, t, eq, kind):                      # "" to go on, or why not; kind: regular | longshot | flip_entry
        if not self._held(t, eq):
            return ""
        hold = {"regular": self.entries, "longshot": self.longshots, "flip_entry": self.entries and self.flips != 2}[kind]
        if hold:
            self.refused[kind] += 1
        return "day_stop" if hold else ""

    def flip_held(self, t, eq):
        return self._held(t, eq) and self.flips == 0

    def maker_hold(self, t, eq, what):                 # what: "new" (may a bid go up) or "rest" (may one stay)
        return self._held(t, eq) and (self.maker == 2 if what == "rest" else self.maker >= 1)


def _tick(px):
    return 0.001 if (px < 0.04 or px > 0.96) else 0.01


def maker_bid_price(cap, ask):
    """bot/longshot.py maker_bid_price: at cap, or one tick under the ask when the ask is at or under cap."""
    px = cap
    has = ask is not None and ask == ask and ask > 0
    if has and ask <= cap + 1e-9:
        px = ask - _tick(ask)
    if not (has and ask < 0.04):
        px = math.floor(px * 100.0 + 1e-6) / 100.0
    px = math.floor(px * 1000.0 + 1e-6) / 1000.0
    return round(px, 3) if px >= 0.001 - 1e-9 else None


def maker_shares(usd, px, max_usd):
    """bot/longshot.py maker_shares: whole shares for about usd dollars, at least 5, in steps that make whole cents."""
    m = int(round(px * 1000))
    step = 10 // math.gcd(m, 10) if m > 0 else 1
    shares = max(5, math.ceil(max(0.0, usd) / px - 1e-9))
    shares = math.ceil(shares / step) * step
    while shares * px > max_usd + 1e-9 and shares - step >= 5:
        shares -= step
    return float(shares)


class Book:
    """One setting's paper book, carried from day to day: Book(setting, tf, first_time).day(loaded_day)... .finish()."""

    def __init__(self, setting, tf, t0, settle_s=SETTLE_S, pinned=None, wallet=None):
        """pinned (for checks): {market name: {"event": [(seconds in, "UP"/"DOWN", price, chance), ...], "loop": [...],
        "final": [...]}}: the moments and passes at which the regular decision said ENTER are taken from this record (a
        simulator run's decisions.csv) and not worked out here; everything else (slots, stakes, long shots, flips, the
        halt, the day stop) goes on as usual. It separates the book-keeping from how close the inputs are."""
        self.pinned = pinned
        self.wal = wallet                              # the live side (live.py Wallet), or None for the paper book alone
        self.v = v = {k: float(x) for k, x in setting.items()}
        self.tf, self.L = tf, tf * 60.0
        self.cash, self.halt, self.ds = v["start_usd"], Halt(v, t0), DayStop(v)
        self.pending, self.pend_end = [], None         # the bets of the window before, waiting for its result
        self.book_at = {}                              # window end -> when the bot books that window (the layout's book_at)
        self.unwalked, self._unw_days = {}, set()      # (2.4) the windows not walked: start -> (sat, sfb, every pass) (plain.unwalked)
        self.open = []                                 # this window's open bets
        self.trades = []                               # every closed bet
        self.cyc = {"taken": 0.0, "put": 0.0, "withdrawals": 0, "blown": 0}
        self.notes = collections.Counter()             # why bets were refused, by reason
        self.settle_s = settle_s
        self.high_eq = self.low_dd = None

    # ---------------------------------------------------------------- the money
    def open_usd(self):
        return sum(t["amount"] for t in self.open) + sum(t["amount"] for t in self.pending)

    def equity(self):
        return self.cash + self.open_usd()

    def _closed(self, tr, T, pnl, how, px):
        """A bet is over: the day stop hears first, then the halt (main.py _archive, with the kit's line on top)."""
        tr.update(exit=how, exit_t=T, exit_price=px, pnl=pnl)
        self.trades.append(tr)
        self.ds.result(pnl, T, self.equity())
        self.halt.record(pnl, self.cash, T)

    def _settle(self, T):
        """The window before is decided: every bet of it is paid or lost, in the order they were opened."""
        for tr in self.pending[:]:
            self.pending.remove(tr)
            won = tr["up"] == tr["win_up"]
            if won:
                self.cash += tr["shares"]
            self._closed(tr, T, (tr["shares"] - tr["amount"]) if won else -tr["amount"], "settled", 1.0 if won else 0.0)
        self._cycles()

    def _cycles(self):
        v = self.v
        if v["peak_x"] <= 0:
            return
        eq, start = self.equity(), v["start_usd"]
        if eq >= start * v["peak_x"]:                  # withdraw down to the start (never more than the cash there is)
            take = min(eq - start, self.cash)
            if take > 0:
                self.cash -= take
                self.cyc["taken"] += take
                self.cyc["withdrawals"] += 1
        elif eq < start * v["floor_x"]:                # blown: a new cycle starts
            self.cash += start - eq
            self.cyc["put"] += start - eq
            self.cyc["blown"] += 1

    def _stake(self, pct):
        """bot/longshot.py stake_for / engine_stake_for: a share of the cash, never under a dollar; 0 is the regular stake."""
        bal = max(0.0, self.cash)
        pct = pct if pct > 0 else self.v["stake_pct"]
        return max(1.0, min(pct / 100.0 * bal, bal)) if bal >= 1.0 else 0.0

    # ---------------------------------------------------------------- a bet (main.py execute_trade)
    def _execute(self, w, T, t, up, price, liq_usd, p, kind, why, t_live=None):
        """t_live: when the bet's live copy leaves, if not at the bet's own moment (after a flip: when the sell was answered)."""
        v = self.v
        no = self.halt.check(self.cash, self.open_usd(), T)
        if no:
            return no
        band = "sniper" if kind == "longshot" else None
        left = self.L - t
        if kind == "regular" and w["engine_on"] and 0.0 < price <= v["le_max_price"] + 1e-9:        # _le_kind
            if left <= v["le_min_s"]:
                return "le_too_late"
            if v["ls_anytime"] <= 0 and v["ls_look_s"] > 0 and left > v["ls_look_s"]:
                return "le_outside_look_window"
            kind, band, why = "longshot", "engine", "engine"
        is_ls = kind == "longshot"
        if is_ls and t < w["flight"]:                  # the long shot before it is still being copied live (main.py _in_flight_markets)
            return "slot_busy"
        if self.ds.entry(T, self.equity(), "longshot" if is_ls else ("flip_entry" if why == "flip_entry" else "regular")):
            return "day_stop"
        if is_ls:
            if v["ls_only_without"] > 0 and w["regs"]:
                return "has_regular_trade"
            if v["ls_only_without"] <= 0 and v["ls_require_regular"] > 0 and not w["regs"]:
                return "no_regular_trade"
            here = [x for x in self.open if x["kind"] == "longshot"]
            if v["ls_one_at_a_time"] > 0:
                if here or w["ls_entered"]:
                    return "slot_busy"
            elif sum(1 for x in here if x["why"] != "maker") >= int(v["ls_max_per_window"]):
                return "slot_busy"
        elif w["reg"] is not None:
            return "slot_busy"
        if not price > 0:
            return "no_price"
        amount = self._stake(v["le_stake_pct"] if band == "engine" else v["ls_stake_pct"]) if is_ls else v["stake_pct"] / 100.0 * self.cash
        if amount <= 0:
            return "stake_zero"
        if liq_usd == liq_usd:                         # the book's top 5 ask prices: too thin is no bet, and a stake is never more than is there
            if liq_usd < (v["ls_min_liq_usd"] if is_ls else v["min_liq_usd"]):
                return "thin_book"
            amount = min(amount, liq_usd)
        if 0 < self.cash < amount:
            amount = self.cash
        if self.cash < amount or amount <= 0:
            return "insufficient_balance"
        self.cash -= amount
        tr = {"slug": w["slug"], "start": w["t0"], "kind": kind, "why": why, "band": band, "up": bool(up), "entry_s": float(t),
              "entry_t": T, "price": float(price), "chance": float(p), "amount": float(amount), "shares": float(amount / price),
              "win_up": w["win_up"]}
        self.open.append(tr)
        if is_ls:
            if v["ls_one_at_a_time"] > 0:
                w["ls_entered"] = True
        else:
            w["reg"] = tr
            w["regs"].append(tr)
        if self.wal is not None:                       # the live copy (main.py fires it first; its money is the wallet's own)
            t_done = self.wal.entry(tr, t if t_live is None else t_live, liq_usd)
            if is_ls and t_done is not None:
                w["flight"] = max(w["flight"], t_done)
        return "entered"

    # ---------------------------------------------------------------- a window
    def day(self, f, only=None):
        """Every window of a loaded day (features.load_day), in order. only: window numbers to walk (the rest are skipped)."""
        guard = float(f["meta"].get("opts", {}).get("end_guard_s", FINAL_S)) if isinstance(f.get("meta"), dict) else FINAL_S
        for wi in range(len(f["starts"])):
            if only is not None and wi not in only:
                continue
            if f["off"][wi + 1] > f["off"][wi] and int(f["win_bot"][wi]) >= 0 and np.isfinite(f["strike"][wi]):
                self._window(f, wi, guard)
        return self

    def _window(self, f, wi, guard):
        v, L, tf = self.v, self.L, self.tf
        t0 = float(f["starts"][wi])
        if "book_at" in f:                             # (2.2) when the bot books each window, for one the screen does not walk the window after
            for wj in range(len(f["starts"])):
                self.book_at[float(f["starts"][wj]) + L] = float(f["book_at"][wj])
        if len(f["starts"]) and float(f["starts"][0]) not in self._unw_days:
            self._unw_days.add(float(f["starts"][0]))
            P.unwalked(f, self.unwalked)
        if self.pending and self.pend_end is not None and self.pend_end < t0 - 1e-6:      # a gap in the data: the old window was decided long ago
            at = self.book_at.get(self.pend_end, float("inf"))      # (or the window after it has no strike and was not walked)
            # (2.4) ... and then with this setting's own wait (settle_wait_s), at one of that window's own passes
            mine = float(P.book_moment_unwalked(self.unwalked, self.pend_end, float(v.get("settle_wait_s", 90.0))))
            if np.isfinite(mine):
                at = mine
            self._settle(at if at < t0 else self.pend_end + self.settle_s)
        if self.wal is not None:
            self.wal.window(f, wi)
        c, lc = P.window_cells(f, wi), P.loop_cells(f, wi)
        strike = float(f["strike"][wi])
        w = {"slug": str(f["slugs"][wi]), "t0": t0, "win_up": bool(int(f["win_bot"][wi]) == 1), "reg": None, "regs": [],
             "ls_entered": False, "locked": False, "bid": None, "mk_fills": 0, "flight": -math.inf}
        aggressive = v["ls_mode"] > 0
        w["engine_on"] = engine_on = aggressive and v["ls_engine"] > 0
        own_slot = v["ls_only_without"] <= 0
        te, tl = np.asarray(c["tsec"], dtype=np.float64), np.asarray(lc["tsec"], dtype=np.float64)
        ud = v["underdog_on"] > 0
        # --- what does not depend on the book: the decision at every moment and at every pass
        if ud:
            DE, DL = underdog(c, v, tf, strike), underdog(lc, v, tf, strike)
            DE["enter"] &= (L - te) > guard
            liq_e = np.where(DE["up"], c["liq_u"], c["liq_d"]).astype(np.float64) * DE["price"]
            liq_l = np.where(DL["up"], lc["liq_u"], lc["liq_d"]).astype(np.float64) * DL["price"]
        else:
            VE, VL = P.view(c, v, tf, guard), P.view(lc, v, tf, 0.0)

            def dec(V):                                # the decision is every rule but the thin book, which the bet itself checks
                ok = np.ones(V["ok"].shape, dtype=bool)
                for k, m in V["rules"].items():
                    if k != "thin_book":
                        ok &= m
                return {"enter": ok, "up": V["up"], "p": V["p"], "price": V["price"], "ev": V["ev"]}
            DE, DL, liq_e, liq_l = dec(VE), dec(VL), VE["liq_usd"], VL["liq_usd"]
        # (2.4) main.py _on_book_update: a moment nothing but books' messages make wakes the entry check only inside this
        # setting's long-shot look window, while one of its long shots is on (gpu.wake_window, the same rule as the walk's)
        src_ = c.get("src")
        lo_opts = (f["meta"].get("opts") or {}) if isinstance(f.get("meta"), dict) else {}
        awake = None
        if src_ is not None and len(src_) == len(te) and not lo_opts.get("wake_book"):
            any_ls = v["ls_sniper"] > 0 or (v["ls_maker"] > 0 and v["mk_price"] > 0) or (v["ls_mode"] > 0 and v["ls_engine"] > 0)
            wake_s = (9000.0 if v["ls_anytime"] > 0 else float(v["ls_look_s"])) if any_ls else -1.0
            awake = ((np.asarray(src_, dtype=np.int64) & 16) != 0) | ((L - te) <= wake_s + 1e-9)
            DE["enter"] = DE["enter"] & awake
        pin = None if self.pinned is None else self.pinned.get(w["slug"], {})
        if pin is not None:                            # for checks: the record's ENTER decisions, at their own moments and passes
            def pinned_dec(D, times, rows, liq_of, tol):
                D = {k: np.array(a, copy=True) for k, a in D.items()}
                D["enter"][:] = False
                liq = np.full(len(times), np.nan)
                for sec, side, px, ch in rows:
                    i = int(np.argmin(np.abs(times - sec))) if len(times) else -1
                    if i >= 0 and abs(times[i] - sec) <= tol:
                        D["enter"][i], D["up"][i], D["price"][i], D["p"][i] = True, side == "UP", px, ch
                        liq[i] = float(liq_of(side == "UP")[i]) * px
                return D, liq
            DE, liq_e = pinned_dec(DE, te, pin.get("event", ()), lambda u: c["liq_u"] if u else c["liq_d"], 2e-3)
            # the record's passes are at their own times: the pass nearest each one is moved there, with the book as it stood then
            lo, hi = int(f["boff"][wi]), int(f["boff"][wi + 1])
            bt = np.asarray(f["bt"][lo:hi], dtype=np.float64)
            lc = {k: (np.array(a, copy=True) if isinstance(a, np.ndarray) else a) for k, a in lc.items()}
            tl = np.asarray(lc["tsec"], dtype=np.float64)
            for sec, _, _, _ in pin.get("loop", ()):
                j = int(np.argmin(np.abs(tl - sec))) if len(tl) else -1
                k = int(np.searchsorted(bt, sec, side="right")) - 1
                if j >= 0 and abs(tl[j] - sec) <= 0.75 and k >= 0:
                    tl[j] = sec
                    for name, col in (("ask_u", "b_au"), ("ask_d", "b_ad"), ("bid_u", "b_bu"), ("bid_d", "b_bd")):
                        lc[name][j] = f[col][lo + k]
            lc["tsec"] = tl
            DL, liq_l = pinned_dec(DL, tl, pin.get("loop", ()), lambda u: lc["liq_u"] if u else lc["liq_d"], 1e-6)
        # the passes: the first one with CTX_GONE_S or less left publishes no context, and the regular check ends there
        gone = tl[(L - tl) <= CTX_GONE_S]
        t_gone = float(gone[0]) if len(gone) else L
        last_ctx = int(np.searchsorted(tl, t_gone, side="left")) - 1                 # the pass whose context is kept for the final seconds
        cheap_e = (DE["price"] > 0) & (DE["price"] <= v["le_max_price"] + 1e-9)
        in_final = (te >= min(t_gone, L - FINAL_S)) & ((L - te) > v["le_min_s"])
        EF = None
        if engine_on and v["le_min_s"] < FINAL_S and last_ctx >= 0 and in_final.any():   # _le_final_check: the kept context's volatility, RSI and streaks
            k = lambda name: np.full(len(te), float(lc[name][last_ctx]))
            sig_k = k("sig") * v["sigma_x"]
            with np.errstate(invalid="ignore", divide="ignore"):
                p_fin = P.chance_up(np.asarray(c["x"], dtype=np.float64), sig_k, L - te)
            EF = decide_ev(p_fin, c, v, sig_k, 0.0, v["max_odds_cents"] / 100.0, rsi=k("rsi"), hag=k("hag"), har=k("har"))
            EF["enter"] &= in_final & (EF["price"] > 0) & (EF["price"] <= v["le_max_price"] + 1e-9) & np.isfinite(np.asarray(c["x"], dtype=np.float64))
            if awake is not None:                      # (2.4) this setting's own book-wake window, as for the regular decision
                EF["enter"] &= awake
            liq_f = np.where(EF["up"], c["lq_u"], c["lq_d"]).astype(np.float64) * EF["price"]       # the final check reads the book of the moment
            if pin is not None:                        # the record's final-seconds ENTERs: only the cheap ones are the engine's, as above
                EF, liq_f = pinned_dec(EF, te, pin.get("final", ()), lambda u: c["lq_u"] if u else c["lq_d"], 2e-3)
                EF["enter"] &= in_final & (EF["price"] > 0) & (EF["price"] <= v["le_max_price"] + 1e-9)
        # the long shots' look window
        left_e = L - te
        look = 9000.0 if v["ls_anytime"] > 0 else v["ls_look_s"]
        in_look = (left_e >= v["ls_cutoff_s"]) & (left_e <= look) & (te >= float(c["ready"]) - 1e-9)
        sniper_on, maker_on = v["ls_sniper"] > 0, v["ls_maker"] > 0 and v["mk_price"] > 0
        ask_u, ask_d = np.asarray(c["ask_u"], dtype=np.float64), np.asarray(c["ask_d"], dtype=np.float64)
        ls_any = (sniper_on or maker_on) and in_look.any()
        if ls_any:
            p_ls = ls_chance(c, v, strike, L)
            with np.errstate(invalid="ignore", divide="ignore"):
                if aggressive:                         # bot/longshot.py decide: the band, the sniper's own minimums
                    band_u, band_d = band_ok(ask_u, p_ls, v) & in_look, band_ok(ask_d, 1.0 - p_ls, v) & in_look
                    mult_u, mult_d = p_ls / ask_u, (1.0 - p_ls) / ask_d
                else:                                  # safe: the full decision on the long shots' chance, under the sniper's cap
                    SF = decide_ev(p_ls, c, v, np.asarray(c["sig"], dtype=np.float64) * v["sigma_x"], 0.0, v["ls_sniper_max_price"])
                    SF["enter"] &= in_look
                p_reg = P.chance_up(np.asarray(c["x"], dtype=np.float64), np.asarray(c["sig"], dtype=np.float64) * v["sigma_x"], np.maximum(left_e, 0.5))
        # --- the cells where something could happen, in time order (a moment before a pass at the same instant)
        e_hot = DE["enter"].copy()
        if EF is not None:
            e_hot |= EF["enter"]
        if ls_any:
            e_hot |= in_look
        l_hot = np.ones(len(tl), dtype=bool)           # every pass: flips, exits, the halt's looks, the day stop's clock
        order = sorted([(float(te[i]), 0, int(i)) for i in np.flatnonzero(e_hot)] + [(float(tl[j]), 1, int(j)) for j in np.flatnonzero(l_hot)])
        settled = not self.pending
        t_set = P.book_moment(f, wi, float(v.get("settle_wait_s", 90.0)), tl)     # (2.2) the pass that books the window before
        for t, is_pass, i in order:
            T = t0 + t
            if self.wal is not None:
                self.wal.pay_due(T)                    # the window before: the wallet's winnings arrive
            if is_pass:
                self._pass(w, T, t, i, DL, liq_l, lc, ud)
                if not settled and t >= t_set - 1e-9:  # the pass the window's first settlement price woke: the window before is decided
                    self._settle(T)                    # (2.2: or the pass the bot's fallback books it at, 90 s in)
                    settled = True
                self.ds.tick(T, self.equity())
                continue
            left = L - t
            # main.py evaluate_entry, then evaluate_longshot
            busy_reg = w["reg"] is not None
            busy_ls = self._ls_busy(w, t)
            if engine_on:
                blocked = (busy_reg and busy_ls) if own_slot else (busy_reg or any(x["why"] == "engine" for x in self.open))
            else:
                blocked = busy_reg
            if w["locked"]:
                blocked = True
            if t < t_gone and left > guard:
                if (DE["enter"][i] and not blocked and v["event_entries"] > 0
                        and not (engine_on and busy_reg and not cheap_e[i])):                           # _le_block_regular
                    self._note(self._execute(w, T, t, DE["up"][i], DE["price"][i], liq_e[i], DE["p"][i], "regular", "event"))
            elif EF is not None and EF["enter"][i] and not blocked:
                self._note(self._execute(w, T, t, EF["up"][i], EF["price"][i], liq_f[i], EF["p"][i], "regular", "event"))
            if not (ls_any and in_look[i]):
                continue
            if (v["ls_only_without"] > 0 and w["regs"]) or (v["ls_only_without"] <= 0 and v["ls_require_regular"] > 0 and not w["regs"]):
                self._mk_cancel(w)
                continue
            here = [x for x in self.open if x["kind"] == "longshot"]
            maker_has_fill = False
            if v["ls_one_at_a_time"] > 0:
                if any(x["why"] != "maker" for x in here) or w["ls_entered"]:
                    self._mk_cancel(w)
                    continue
                maker_has_fill = bool(here)
            # the sides a long shot may take (longshot.follow)
            sides = sorted({("UP" if x["up"] else "DOWN") for x in w["regs"]})
            if v["ls_only_without"] > 0 or int(round(v["ls_follow"])) == 2:
                allowed = None
            elif int(round(v["ls_follow"])) == 0:
                allowed = sides if sides else (None if v["ls_require_regular"] <= 0 else [])
            else:
                pred = ["UP"] if p_reg[i] > 0.5 else (["DOWN"] if p_reg[i] < 0.5 else [])
                allowed = sorted(set(sides) | set(pred)) if (sides or v["ls_require_regular"] > 0) else (pred or None)
            may = lambda s: allowed is None or s in allowed
            if maker_on:
                self._maker(w, T, t, i, p_ls[i], ask_u[i], ask_d[i], may)
                if maker_has_fill:
                    continue
            if not sniper_on or maker_has_fill:
                continue
            if aggressive:
                cu, cd = bool(band_u[i]) and may("UP"), bool(band_d[i]) and may("DOWN")
                if not (cu or cd):
                    continue
                up = band_pick(cu, cd, mult_u[i], mult_d[i])
                p_side = p_ls[i] if up else 1.0 - p_ls[i]
            else:
                if not SF["enter"][i] or not may("UP" if SF["up"][i] else "DOWN"):
                    continue
                up, p_side = bool(SF["up"][i]), float(SF["p"][i])
            ask = ask_u[i] if up else ask_d[i]
            if not (0.0 < ask <= v["ls_sniper_max_price"] + 1e-9):
                continue
            liq = float((c["lq_u"] if up else c["lq_d"])[i]) * ask          # the long shots read the book of the moment
            if self._note(self._execute(w, T, t, up, ask, liq, p_side, "longshot", "sniper")) == "entered":
                w["ls_entered"] = True
                if v["ls_one_at_a_time"] > 0:
                    self._mk_cancel(w)
        # the window is over: its bets wait for the result
        if not settled:
            self._settle(t0 + (t_set if np.isfinite(t_set) else (float(f["wake"][wi]) if np.isfinite(f["wake"][wi]) else self.settle_s)))
        self._mk_cancel(w)
        if self.wal is not None:
            self.wal.end_window(self.open)
        self.pending, self.open, self.pend_end = self.open, [], t0 + L

    def _note(self, r):
        self.notes[r] += 1
        return r

    def _ls_busy(self, w, t):
        """main.py _le_window_busy: the window's long-shot slot is taken (or a long shot's live copy is still on its way)."""
        v = self.v
        if t < w["flight"]:
            return True
        here = [x for x in self.open if x["kind"] == "longshot"]
        if v["ls_one_at_a_time"] > 0:
            return bool(here) or w["ls_entered"]
        return sum(1 for x in here if x["why"] != "maker") >= int(v["ls_max_per_window"])

    # ---------------------------------------------------------------- the once-a-second pass (main.py update_loop)
    def _pass(self, w, T, t, j, DL, liq_l, lc, ud):
        v, L = self.v, self.L
        enter, up = bool(DL["enter"][j]), bool(DL["up"][j])
        if w["locked"]:
            enter = False                              # locked_after_tp_sl
        tr = w["reg"]
        bid = lambda held_up: float((lc["bid_u"] if held_up else lc["bid_d"])[j])
        ask = lambda held_up: float((lc["ask_u"] if held_up else lc["ask_d"])[j])

        def out_price(held_up):                        # the best bid, or the price the bot has for the side when there is none
            b = bid(held_up)
            return b if b == b and b > 0 else ask(held_up)
        stuck = False
        if self.wal is not None:
            stuck = tr is not None and self.wal.blocks(tr)             # the live sell would be refused: the bot leaves the bet alone
        # early exits: underdog bets the pass itself opened (maybe_tp_sl)
        if ud and v["tp_sl_on"] > 0 and tr is not None and tr["why"] == "underdog_entry" and not stuck:
            px = out_price(tr["up"])
            if px == px and px > 0:
                pl_pct = (tr["shares"] * px - tr["amount"]) / tr["amount"] * 100.0
                hit = None
                if v["tp_cents"] > 0 and px * 100.0 >= v["tp_cents"] and px > tr["price"]:
                    hit = "take_profit"
                elif v["sl_pct"] > 0 and pl_pct <= -v["sl_pct"]:
                    hit = "stop_loss"
                if hit:
                    self._sell(w, tr, T, px, hit)
                    w["locked"] = True
                    return
        # flips (maybe_flip_position)
        flipped, t_live = False, None
        if (v["flip_on"] > 0 and enter and tr is not None and DL["p"][j] >= v["flip_conviction"]
                and (L - t) / 60.0 >= min(v["flip_min_left_min"], self.tf * 0.6) and up != tr["up"]
                and not stuck and not self.ds.flip_held(T, self.equity())):
            px = out_price(tr["up"])
            if px == px and px > 0:
                t_live = self._sell(w, tr, T, px, "flip")
                flipped = True
        if enter and (flipped or v["loop_entries"] > 0):
            why = "flip_entry" if flipped else ("underdog_entry" if ud else "loop")
            self._note(self._execute(w, T, t, up, DL["price"][j], liq_l[j], DL["p"][j], "regular", why, t_live=t_live))

    def _sell(self, w, tr, T, px, how):
        """-> when the paper side goes on (window seconds): at once, or with a wallet when its live sell is answered."""
        t = T - w["t0"]
        t_on = self.wal.sell(tr, t, px) if self.wal is not None else t        # the live copy is sold first (main.py maybe_flip_position)
        self.open.remove(tr)
        w["reg"] = None
        self.cash += tr["shares"] * px
        self._closed(tr, T, tr["shares"] * px - tr["amount"], how, px)
        self._cycles()
        return t_on

    # ---------------------------------------------------------------- the maker's resting bid, roughly (bot/ls_maker.py)
    def _mk_cancel(self, w):
        w["bid"] = None

    def _maker(self, w, T, t, i, p_up, ask_u, ask_d, may):
        """Roughly: a bid is taken to rest from one moment of the look window to the next while its side is wanted (its
        chance at least mk_min_prob, its ask at most mk_max_ask); a seller at or under it at the next moment fills it,
        whole. The bot's own paper rule also counts trades through the bid and keeps a bid a little past its limits."""
        v, b = self.v, w["bid"]
        w["bid"] = None
        if b is not None and not self.ds.maker_hold(T, self.equity(), "rest"):
            a = ask_u if b[0] else ask_d
            if a == a and 0 < a <= b[1] + 1e-9:
                usd = v["mk_stake_pct"] / 100.0 * max(0.0, self.cash) if v["mk_stake_pct"] > 0 else self._stake(0.0)
                shares = maker_shares(usd, b[1], self.cash) if usd > 0 else 0.0
                if shares > 0 and shares * b[1] <= self.cash + 1e-9:
                    self.cash -= shares * b[1]
                    tr = {"slug": w["slug"], "start": w["t0"], "kind": "longshot", "why": "maker", "band": "maker", "up": b[0],
                          "entry_s": float(t), "entry_t": T, "price": b[1], "chance": b[2], "amount": shares * b[1],
                          "shares": shares, "win_up": w["win_up"]}
                    self.open.append(tr)
                    w["mk_fills"] += 1
                    if self.wal is not None:
                        self.wal.maker(tr, t)
        if w["mk_fills"] >= 1 or self.ds.maker_hold(T, self.equity(), "new"):
            return
        if self.L - t > v["ls_look_s"] + 1e-9:         # (2.4) the maker's own window: the last look_s seconds, enter_anytime or not
            return
        if v["ls_one_at_a_time"] > 0 and (w["ls_entered"] or any(x["kind"] == "longshot" and x["why"] != "maker" for x in self.open)):
            return
        for s_up, p, a in ((True, p_up, ask_u), (False, 1.0 - p_up, ask_d)):
            if may("UP" if s_up else "DOWN") and p >= v["mk_min_prob"] and not (a == a and a > v["mk_max_ask"] + 1e-9):
                px = maker_bid_price(v["mk_price"], a)
                if px is not None:
                    w["bid"] = (s_up, px, float(p))
                    break

    # ---------------------------------------------------------------- the end
    def finish(self):
        """The last window's bets are paid too. Returns self."""
        if self.pending:
            self._settle((self.pend_end or 0.0) + self.settle_s)
        if self.wal is not None:
            self.wal.finish()
        return self

    def summary(self):
        """The book in numbers: by kind of bet, and the balance."""
        v = self.v
        out = {"balance": self.cash + self.open_usd(), "growth": (self.cash + self.open_usd() + self.cyc["taken"] - self.cyc["put"]) / v["start_usd"],
               "taken": self.cyc["taken"], "put": self.cyc["put"], "withdrawals": self.cyc["withdrawals"], "blown": self.cyc["blown"],
               "halt_trips": dict(self.halt.trips), "day_stops": self.ds.stops, "refused": dict(self.notes)}
        for kind, pick in (("regular", lambda x: x["kind"] == "regular"), ("longshot", lambda x: x["kind"] == "longshot"),
                           ("flips", lambda x: x["exit"] == "flip"), ("exits", lambda x: x["exit"] in ("take_profit", "stop_loss"))):
            rows = [x for x in self.trades if pick(x)]
            out[kind] = {"bets": len(rows), "won": sum(1 for x in rows if x["pnl"] > 0), "staked": sum(x["amount"] for x in rows),
                         "result": sum(x["pnl"] for x in rows)}
        if self.wal is not None:
            out["wallet"] = self.wal.summary()
        return out


def run(days, setting, tf, only=None, pinned=None, live=None):
    """One setting over loaded days (features.load_day), in order -> the finished Book (its .trades, .summary()).
    live: (the simulator's settings, seed[, a run's balance reads[, train_until]]) to keep the wallet (live.py) beside the
    paper book; None: the paper book alone."""
    book = None
    for f in days:
        if f is None or not len(f["starts"]):
            continue
        if book is None:
            wallet = None
            if live is not None and float(setting.get("wallet_on", 1.0)) > 0:
                from fast_gpu_wallet import Wallet
                wallet = Wallet(setting, tf, live[0], live[1], live[2] if len(live) > 2 else None, live[3] if len(live) > 3 else None)
            book = Book(setting, tf, float(f["starts"][0]), pinned=pinned, wallet=wallet)
        book.day(f, only)
    return book.finish() if book is not None else None


# ---------------------------------------------------------------------- against a run of the bot itself
def pinned_from_decisions(path, tf):
    """A simulator run's decisions.csv (--set record.decisions_csv=true) -> the `pinned` record Book takes: every moment
    and pass at which the bot's own regular decision said ENTER, with its side, price and chance."""
    import csv
    pinned, length, seen = {}, tf * 60, set()
    kinds = {"evaluate_entry": "event", "update_loop": "loop", "_le_final_check": "final"}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["where"] == "update_loop":            # two looks a pass: this timeframe's, then the other's
                if r["time"] in seen:
                    continue
                seen.add(r["time"])
            if r["action"] != "ENTER" or r["where"] not in kinds:
                continue
            t = float(r["time"])
            w0 = int(t // length) * length
            if r["where"] == "update_loop" and abs((length - (t - w0)) - float(r["seconds_left"] or 0)) > 1.5:
                continue                               # the other timeframe's look
            up = r["side"] == "UP"
            ch = float(r["chance_up"])
            pinned.setdefault(f"btc-updown-{tf}m-{w0}", {}).setdefault(kinds[r["where"]], []).append(
                (t - w0, r["side"], float(r["ask_up"] if up else r["ask_down"]), ch if up else 1.0 - ch))
    return pinned


def run_trades(folder, tf):
    """A simulator run's own paper bets of this timeframe (its trades.csv), in the shape of Book.trades."""
    import csv
    from sim_clock import parse_time
    out = []
    with open(folder if folder.endswith(".csv") else __import__("os").path.join(folder, "trades.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if f"-{tf}m-" not in r.get("market_slug", ""):
                continue
            t_in = parse_time(r.get("paper_entry_time") or r["entry_time"])
            done = r.get("paper_closed_time") or r.get("close_time") or ""
            out.append({"slug": r["market_slug"], "kind": r.get("kind") or "regular", "why": r.get("open_reason", ""), "up": r["side"] == "UP",
                        "entry_t": t_in, "price": float(r.get("paper_entry_price") or r["entry_price"]),
                        "amount": float(r.get("paper_amount") or r["amount_usd"]), "pnl": float(r.get("paper_profit_loss") or r.get("profit_loss") or 0.0),
                        "exit": r.get("exit_reason") or "", "closed_t": parse_time(done) if done else None})
    return sorted(out, key=lambda x: x["entry_t"])


def against(mine, theirs):
    """Two lists of bets (Book.trades, run_trades) -> {kind: {"bot", "port", "same", "price", "moment", "stake", "result"}}:
    how many of the bot's bets the port has on the same window and side, and of those how many agree further."""
    out = {}
    for kind in ("regular", "longshot"):
        b, left = [x for x in theirs if x["kind"] == kind], [x for x in mine if x["kind"] == kind]
        c = {"bot": len(b), "port": len(left), "same": 0, "price": 0, "moment": 0, "stake": 0, "result": 0}
        for x in b:
            cand = [y for y in left if y["slug"] == x["slug"] and y["up"] == x["up"]]
            if not cand:
                continue
            y = min(cand, key=lambda y: abs(y["entry_t"] - x["entry_t"]))
            left.remove(y)
            c["same"] += 1
            c["price"] += abs(y["price"] - x["price"]) < 1e-6
            c["moment"] += abs(y["entry_t"] - x["entry_t"]) < 0.0015
            c["stake"] += abs(y["amount"] - x["amount"]) <= 1e-6 * max(1.0, x["amount"])
            c["result"] += abs(y["pnl"] - x["pnl"]) <= 1e-6 * max(1.0, abs(x["pnl"]))
        out[kind] = c
    return out
