"""The SCREEN's wallet for ONE setting, in plain Python: what the fast walk on the GPU (gpu_live.py) computes, and what
gpu_check.py holds that walk to.

This is the whole bot's live side as the sweep had it up to 2.0: every order's life worked out when it is sent. From 2.1
the exact lane's wallet (live.py) lets everything happen in the order of its own time and is checked against the full
simulator order by order; this file is kept as it was, as the screen's own twin.

Roughly here, exactly in live.py: a sell that waits on the book (its whole life worked out at once, its dollars booked
in eight parts); the maker (the bid is not an order); the copy's later tries priced from the ask as received (the bot
also asks Polymarket); a flip while the copy's order is still out is not followed. Not here at all, and in live.py:
lost orders and lost answers, the longer wait after a BTC jump, a fee taken in shares, fill-or-kill and GTD-at-the-cap
copies, NEX's rules (finer shares, the self-match rule, the small rest dropped), the halt and the day stop on the live
balance.

Everything below is the 2.0 file, unchanged but for this note.
"""

import collections
import math
import random

import numpy as np

from sim_clock import parse_time

EPS = 1e-9
PEPS = 1e-6                                            # prices, as exchange.py compares them
INF = float("inf")
KMAX = 24                                              # orders on one market whose luck is laid out (the 24th's is used for any after it)
HIST = 24                                              # the wallet's last changes kept, to tell what the bot had seen of them
STEPS = 8                                              # a resting sell's dollars are booked in this many equal parts, each when half of it is in
TOOK = 32                                              # prices of a window's books at which the wallet's own takes are remembered
GROUPS = 6                                             # a resting sell: bids 0, 1, .. 4 ticks above its price are told apart; further up they count as one
MISSES = ("MISSED", "TIMEOUT", "INSUFFICIENT_FUNDS", "FAILED", "PRICE_ABOVE_CAP")


def tick_px(px, digits):
    """live.py tick_px: the price an order is signed with. The bot rounds to 4 places, its order builder rounds that to the
    tick with a half UP (0.595 -> 0.60, where round(0.595, 2) gives 0.59)."""
    n = round(round(float(px), 4) * 1e4)
    k = 10 ** (4 - int(digits))
    return math.floor((n + k / 2.0) / k) / (10.0 ** int(digits))


def r2(x):                                             # the bot rounds with Python's round(x, n), so this does: the number's exact
    return round(x, 2)                                 # value decides a half (8.055 is stored a hair under it: 8.05)


def r3(x):
    return round(x, 3)


def r4(x):
    return round(x, 4)


def r5(x):
    return round(x, 5)


def r6(x):
    return round(x, 6)


# ---------------------------------------------------------------------- the bot's own sums (each named after the bot's)
def copy_limit(ask, cap_cents, extra_cents=0.0):
    """bot/copy_fak.py order_price: the copy's limit is the price it starts from plus the cap plus the sweep, 1c to 99c."""
    return r4(min(0.99, max(0.01, ask + (cap_cents + extra_cents) / 100.0)))


def cap_for(cap_cents, slip):
    """bot/copy_fak.py cap_cents_for: the copy's cap in cents; a cap set to 0 falls back to live.max_slippage."""
    return cap_cents if cap_cents > 0 or slip <= 0 else r2(slip * 100.0)


def min_order_usd(price):
    """bot/copy_fak.py min_order_usd: Polymarket's minimum order in dollars at this price: $1, and 5 shares."""
    return r2(max(1.0, math.ceil(5.0 * price * 100.0 - 1e-6) / 100.0))


def bot_stake(balance, pct):
    """The bot's live stake as it keeps it ready (main.py live_balance_updater, bot/copy_fak.py bot_stake): pct percent of
    the live balance, a dollar at least, the balance at most, to the cent; nothing under a dollar of balance."""
    if balance < 1.0:
        return 0.0
    return r2(max(1.0, min(pct / 100.0 * balance, balance)))


def raw_stake(balance, pct):
    """bot/longshot.py stake_for / engine_stake_for: the same share of the balance, not rounded."""
    if balance < 1.0:
        return 0.0
    return max(1.0, min(pct / 100.0 * balance, balance))


def order_usd(stake, price, balance, fee_rate):
    """bot/copy_fak.py order_usd: the dollars to send: the stake, Polymarket's minimum at least, and at most what the
    balance pays for with the fee the bot counts on top. 0 when the balance can't pay for the minimum."""
    low = min_order_usd(price)
    room = math.floor(balance / (1.0 + max(0.0, fee_rate) * max(0.0, 1.0 - price)) * 100.0 + 1e-6) / 100.0
    if room < low:
        return 0.0
    return r2(min(max(stake, low), room))


def share_step(px):
    """bot/longshot.py share_step: the fewest whole shares whose cost at px is whole cents (1, 2, 5 or 10)."""
    m = int(round(px * 1000.0))
    return 10 // math.gcd(m, 10) if m > 0 else 1


def order_shares(usd, px, max_usd):
    """bot/longshot.py order_shares: whole shares for about usd dollars at px: 5 shares and $1 at least, in steps whose
    cost is whole cents, stepping down to stay inside max_usd while the minimums allow."""
    if px <= 0:
        return 0.0
    step = share_step(px)
    shares = max(5, math.ceil(max(usd, 1.0) / px - 1e-9))
    shares = math.ceil(shares / step) * step
    while shares * px < 1.0 - 1e-9:
        shares += step
    while shares * px > max_usd + 1e-9 and shares - step >= 5 and (shares - step) * px >= 1.0 - 1e-9:
        shares -= step
    return float(shares)


def engine_price(ask, cap_cents):
    """bot/longshot.py engine_order_price: the paper entry plus engine_cap_cents, down to the book's tick."""
    raw = ask + max(0.0, cap_cents) / 100.0
    t = 0.001 if raw < 0.04 else 0.01
    return r3(min(0.99, max(0.001, math.floor(raw / t + 1e-9) * t)))


def booked_fee(shares, usd, rate):
    """bot/copy_fak.py taker_fee as book_fill calls it: the fee the BOT counts for a fill, from its average price."""
    if shares <= 0:
        return 0.0
    p = max(0.0, min(1.0, usd / shares))
    return r5(shares * max(0.0, rate) * p * (1.0 - p))


def maker_shares(usd, px, max_usd):
    """bot/longshot.py maker_shares (as whole.py has it)."""
    m = int(round(px * 1000))
    step = 10 // math.gcd(m, 10) if m > 0 else 1
    shares = max(5, math.ceil(max(0.0, usd) / px - 1e-9))
    shares = math.ceil(shares / step) * step
    while shares * px > max_usd + 1e-9 and shares - step >= 5:
        shares -= step
    return float(shares)


# ---------------------------------------------------------------------- Polymarket's side (exchange.py)
def take_asks(prices, sizes, limit, usd, rate, sized=True, share=1.0, avail=None):
    """exchange.py _match for a fill-and-kill BUY of usd dollars at limit or better: the asks are taken price by price,
    each for at most the size recorded there, shares in hundredths -> (shares, dollars, fee, [(price, shares, recorded
    size) taken]). avail(price, size): what of a recorded size is still there for this wallet (its own earlier takes)."""
    budget, got, spent, fee, plan = usd, 0.0, 0.0, 0.0, []
    for p, s in zip(prices, sizes):
        if not p == p or p > limit + PEPS:             # no more prices, or above the limit
            break
        a = s * share if sized else 1e18
        if sized and avail is not None:
            a = avail(p, a)
        if a <= EPS:
            continue
        q = math.floor(min(a, budget / p) * 100.0 + 1e-7) / 100.0
        if q <= 0:
            continue
        got += q
        spent += q * p
        fee += q * rate * p * (1.0 - p)
        budget -= q * p
        plan.append((p, q, s))
        if budget < 0.005:
            break
    return got, spent, fee, plan


def take_bids(prices, sizes, limit, shares, rate, sized=True, share=1.0, avail=None):
    """exchange.py _match for a limit SELL of shares at limit or better: the bids at its price or above are taken, each
    for at most its size -> (shares sold, dollars, fee, [taken]). What is left rests on the book at its price."""
    want, sold, got, fee, plan = shares, 0.0, 0.0, 0.0, []
    for p, s in zip(prices, sizes):
        if not p == p or p < limit - PEPS:
            break
        a = s * share if sized else 1e18
        if sized and avail is not None:
            a = avail(p, a)
        if a <= EPS:
            continue
        q = min(a, want)
        if q <= 0:
            continue
        sold += q
        got += q * p
        fee += q * rate * p * (1.0 - p)
        want -= q
        plan.append((p, q, s))
        if want <= EPS:
            break
    return sold, got, fee, plan


class Luck:
    """An order's luck, drawn as the simulated exchange draws it (exchange.py _luck, _gauss_leg, _queue_wait): from the
    run's seed and which order this is on its market. order() gives seconds: the trip out, the answer's trip back, and
    the wait inside Polymarket for each kind of order (a cheap one or not; one sent soon after another or not)."""

    def __init__(self, cfg, seed, tf):
        self.seed, self.tf = int(seed), int(tf)
        self.lat, self.exc = cfg["latency"], cfg["exchange"]

    def _leg(self, ms, z):
        return max(ms / 3.0, ms + float(self.lat["net_sd_ms"]) * z) / 1000.0 if ms > 0 else 0.0

    def _wait(self, low, again, u, z):
        lat = self.lat
        model = str(lat.get("wait_model", "table")).lower()
        if model == "none":
            return 0.0
        tab = None
        if model == "table":
            tabs, band, tf = lat.get("wait_ms") or {}, ("low" if low else "mid"), f"{self.tf}m_"
            for n in ([tf + band + "_again"] if again else []) + [tf + band] + ([band + "_again"] if again else []) + [band]:
                t = tabs.get(n)
                if t and len(t) >= 2:
                    tab = t
                    break
        if tab:
            pos = u * (len(tab) - 1)
            i = min(len(tab) - 2, int(pos))
            w = float(tab[i]) + (float(tab[i + 1]) - float(tab[i])) * (pos - i)
        else:
            med = float(lat.get("wait_median_ms", 600.0))
            w = med * math.exp(float(lat.get("wait_sigma", 0.8)) * z) if med > 0 else 0.0
        return w * float(lat.get("wait_x", 1.0)) / 1000.0

    def order(self, slug, k):
        """-> (out, back, [wait: not cheap & first, not cheap & again, cheap & first, cheap & again]), seconds."""
        r = random.Random(f"{self.seed}:order:{slug}:{min(int(k), KMAX)}")
        _, _, u_wait = r.random(), r.random(), r.random()
        z_out, z_back, z_wait = r.gauss(0.0, 1.0), r.gauss(0.0, 1.0), r.gauss(0.0, 1.0)
        return (self._leg(float(self.lat["net_out_ms"]), z_out), self._leg(float(self.lat["net_back_ms"]), z_back),
                [self._wait(low, again, u_wait, z_wait) for low in (False, True) for again in (False, True)])

    def table(self, slug):
        """The same for orders 1..KMAX of a market, as arrays: out [K], back [K], wait [K, 4]."""
        rows = [self.order(slug, k) for k in range(1, KMAX + 1)]
        return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))

    def resolve_s(self, slug):
        """Seconds after its window's end at which the market has its result (exchange.py resolve_time)."""
        lo, hi = (float(x) for x in self.exc.get("resolve_s", [35.0, 70.0]))
        return lo + (hi - lo) * random.Random(f"{self.seed}:resolve:{slug}").random()

    def pay_s(self, slug):
        """... and at which a won bet's dollars are in the wallet: the bot's own redeem is refused before the result is
        in and it does not ask again (settlement.redeem_after_resolution off), so they come when the shares are redeemed
        by themselves, auto_redeem_s after the result."""
        return self.resolve_s(slug) + (float(self.exc.get("auto_redeem_s", 60.0)) if self.exc.get("auto_redeem", True) else 0.0)


def fee_rate(cfg, t):
    """The taker fee coefficient in force at t (exchange.py fee_rate)."""
    r = 0.0
    for t0, rate in sorted((parse_time(a), float(b)) for a, b in cfg["exchange"].get("fee_schedule", [])):
        if t >= t0:
            r = rate
    return r


def notes(cfg):
    """What of the simulator's settings the wallet does not follow, as lines to print."""
    lat, exc, out = cfg["latency"], cfg["exchange"], []
    if float(lat.get("busy_x", 1.0)) > 1.0:
        out.append("latency.busy_x: the wallet's waits do not grow after a BTC jump")
    if float(lat.get("fail_rate", 0.0)) > 0 or float(lat.get("timeout_rate", 0.0)) > 0:
        out.append("latency.fail_rate / timeout_rate: no order of the wallet's is lost")
    if str(exc.get("fee_in", "usdc")).lower() != "usdc":
        out.append("exchange.fee_in: the wallet pays its fee in dollars on top")
    if not exc.get("auto_redeem", True):
        out.append("exchange.auto_redeem off: the wallet is paid when the market has its result")
    if float(exc.get("impact_forget_s", 0.0)) > 0:
        out.append("exchange.impact_forget_s: what the wallet's own orders took stays gone until the recorded book shows it refilled")
    if str(exc.get("queue_model", "trades")).lower() != "trades":
        out.append("exchange.queue_model: a resting sell of the wallet's moves up its line by recorded trades alone")
    return out


class Wallet:
    """One setting's live wallet, carried from window to window beside its paper Book (whole.py calls it)."""

    def __init__(self, setting, tf, cfg, seed=1, reads=None, train_until=None):
        """reads (for checks): a simulator run's own balance reads (its balance.csv, read_balance_csv), so the bot's
        knowledge of its wallet is taken at the very moments that run's bot had it.
        train_until: UNIX seconds from which the held-back part of the span begins (the sweep's --train-until)."""
        v = self.v = {k: float(x) for k, x in setting.items()}
        self.tf, self.L, self.cfg = int(tf), tf * 60.0, cfg
        lat, exc = cfg["latency"], cfg["exchange"]
        self.luck = Luck(cfg, seed, tf)
        self.order_s = float(cfg["think"]["order_us"]) / 1e6
        self.front_s, self.hold_s = float(lat["front_ms"]) / 1000.0, float(lat["taker_hold_ms"]) / 1000.0
        self.low_px, self.again_s = float(lat["wait_low_price"]), float(lat["wait_again_s"])
        self.at_send = str(exc.get("match_book", "match")).lower() == "send"
        self.sized, self.share = bool(exc.get("sizes", True)), float(exc.get("take_share", 1.0))
        self.impact = self.sized and bool(exc.get("impact", True))
        self.took, self.took_i = [None] * TOOK, 0      # what its own orders took of this window's books: [(Up?, bid?), price, shares, size then]
        self.door = bool(exc.get("door_checks", True))
        self.min_sh, self.min_usd = float(exc.get("min_shares", 5.0)), float(exc.get("min_usd", 1.0))
        self.rest_fills, self.expire = bool(exc.get("rest_fills", True)), bool(exc.get("expire_cancel", True))
        self.cross = bool(exc.get("cross_fills", True))
        self.on = v["wallet_on"] > 0
        self.start = v["start_usd"] if v["peak_x"] > 0 else v["wallet_usd"]     # with cycles both books start a cycle alike
        self.cash = self.start                         # the wallet's dollars
        self.hist = collections.deque(maxlen=HIST)     # its last changes: (when, dollars, when the bot booked it itself, how much it booked)
        self.poll_s = v["live_poll_s"]                 # the bot's own clockwork: it takes its balance every poll_s ...
        self.read_every = max(1, math.ceil(v["live_read_s"] / self.poll_s - 1e-9)) * self.poll_s if self.poll_s > 0 else 0.0
        self.phase = random.Random(f"{int(seed)}:polls").random() * self.read_every      # ... and really asks every read_every
        self.read_half = float(lat.get("rest_ms", 40.0)) / 2000.0
        self.reads = reads
        self.open_cost = 0.0                           # what the shares it holds cost, fees in
        self.pend = None                               # the window before: shares waiting for the result and the redeem
        self.loose = {True: [0.0, 0.0], False: [0.0, 0.0]}   # shares no order is out for, by side: [shares, cost]
        self.k, self.last_send, self.t0, self.slug, self.rate = 0, -INF, 0.0, "", 0.0
        self.taken = self.put = self.fees = 0.0
        self.top, self.mdd = self.start, 0.0
        self.n = {k: 0 for k in ("orders", "withdrawals", "blown", "sells", "sells_rested", "rest_fills", "blocked", "levels_out")}
        self.by = {kind: {"bets": 0, "missed": 0, "staked": 0.0, "result": 0.0} for kind in ("regular", "longshot")}
        self.results = []                              # (counted at, when, dollars, kind): every sale and every pay. Counted at:
        self.attr = -INF                               #   the start of the window it happened in, or its own time between windows
        self.marks = []                                # (window start, what the wallet is worth) at each window's start
        self.train_until, self.split = train_until, None   # ... and what it was worth where the held-back part begins
        self.orders = []                               # every order it sent, as the simulator's orders.csv has them

    # ---------------------------------------------------------------- a window's books
    def window(self, f, wi):
        """A new window starts: its market, its books, the luck of its orders."""
        if self.pend is not None and self.pend["t"] <= float(f["starts"][wi]):        # paid between windows (a hole in the data)
            self.attr = self.pend["t"]
            self._mark(self.attr)
            self.pay(self.pend["t"])
        self.t0, self.slug = float(f["starts"][wi]), str(f["slugs"][wi])
        self.attr = self.t0
        self._mark(self.t0)
        lo, hi = int(f["xoff"][wi]), int(f["xoff"][wi + 1])
        self.xt = np.asarray(f["xt"][lo:hi], dtype=np.float64)
        self.lv = {(side, up): np.asarray(f[name][lo:hi]) for side, up, name in (
            ("ap", True, "x_apu"), ("as", True, "x_asu"), ("ap", False, "x_apd"), ("as", False, "x_asd"),
            ("bp", True, "x_bpu"), ("bs", True, "x_bsu"), ("bp", False, "x_bpd"), ("bs", False, "x_bsd"))}
        lo, hi = int(f["boff"][wi]), int(f["boff"][wi + 1])
        self.bt = np.asarray(f["bt"][lo:hi], dtype=np.float64)
        qlo, qhi = int(f["qoff"][wi]), int(f["qoff"][wi + 1])
        qu = np.asarray(f["qu"][qlo:qhi], dtype=bool)
        self.q = {up: tuple(np.asarray(f[k][qlo:qhi])[qu == up] for k in ("qt", "qp", "qs", "qd")) for up in (True, False)}
        self.seen_ask = {True: np.asarray(f["b_au"][lo:hi], dtype=np.float64), False: np.asarray(f["b_ad"][lo:hi], dtype=np.float64)}
        self.k, self.last_send = 0, -INF
        self.took, self.took_i = [None] * TOOK, 0
        self.rate = fee_rate(self.cfg, float(f["starts"][0]))                 # the day's rate (a change inside a day waits for the next)
        mkt = int(f["win_mkt"][wi])
        self.win_up = bool((mkt if mkt >= 0 else int(f["win_bot"][wi])) == 1)  # the market's own result: what a wallet is paid on
        self.pay_at = self.t0 + self.L + self.luck.pay_s(self.slug)
        self.until_close = self.L + self.luck.resolve_s(self.slug)
        self.marks.append((self.t0, self.worth()))

    def _row(self, t):
        return max(0, int(np.searchsorted(self.xt, t, side="right")) - 1) if len(self.xt) else -1

    def _levels(self, side, up, t):
        """The exchange's book for a side at window time t: (prices, sizes) best first."""
        i = self._row(t)
        if i < 0:
            return [], []
        return ([r4(float(x)) if x == x else float("nan") for x in self.lv[(side + "p", up)][i]],
                [r4(float(x)) if x == x else 0.0 for x in self.lv[(side + "s", up)][i]])

    def ask_seen(self, t, up, fallback):
        """The side's best ask as the bot has received it by window time t (its retries price from it)."""
        if not len(self.bt):
            return fallback
        i = min(max(int(np.searchsorted(self.bt, t, side="right")) - 1, 0), len(self.bt) - 1)
        a = float(self.seen_ask[up][i])
        return a if a == a and a > 0 else fallback

    # ---------------------------------------------------------------- what the bot knows of its balance
    def _polls(self, T):
        """-> (when the bot last took its balance, the moment of the wallet that balance shows). Every 2.5 s the bot
        takes the balance its order client hands it (main.py live_balance_updater), and the client asks Polymarket only
        when its last answer is 15 s old (bot/clob_trader.py get_usdc_balance): in between it hands the old answer back."""
        if self.reads is not None:                     # a run's own reads
            ans, real_ans, real_seen = self.reads
            i = int(np.searchsorted(ans, T, side="right")) - 1
            if i < 0:
                return -INF, -INF
            j = int(np.searchsorted(real_ans, ans[i], side="right")) - 1
            return float(ans[i]), (float(real_seen[j]) if j >= 0 else -INF)
        if self.poll_s <= 0:                           # live_poll_s 0: it knows its wallet as it is
            return T, T
        return (self.phase + math.floor((T - self.phase) / self.poll_s) * self.poll_s,
                self.phase + math.floor((T - self.phase) / self.read_every) * self.read_every + self.read_half)

    def known(self, T, least=0.0):
        """What the bot believes its wallet holds at T: the wallet as its last real read saw it, less what it has booked
        itself since it last took its balance. So a fill it booked comes back into its count at its next look, until the
        next real read; a sale's dollars and a redeem are not there before one. When its own count is at `least` or
        under, it asks its client, and gets that same kept answer."""
        P, R = self._polls(T)
        base = self.cash
        for tw, d, _, _ in self.hist:
            if tw > R:
                base -= d
        seen = base
        for _, _, tb, b in self.hist:
            if P < tb <= T:
                seen -= b
        return seen if seen > least else base

    def _change(self, T, usd, booked_at=-INF, booked=0.0):
        """The wallet's dollars move at T; the bot books `booked` of it itself at booked_at (its own fills only)."""
        self.cash += usd
        self.hist.append((T, usd, booked_at, booked))

    def worth(self):
        return self.cash + self.open_cost + self.taken - self.put

    def _mark(self, T):
        if self.split is None and self.train_until is not None and T >= self.train_until:
            self.split = self.worth()

    def _track(self):
        nw = self.worth()
        self.top = max(self.top, nw)
        self.mdd = max(self.mdd, 1.0 - nw / self.top)

    def _cycles(self, T):
        v = self.v
        if v["peak_x"] > 0:
            eq, start = self.cash + self.open_cost, self.start
            if eq >= start * v["peak_x"]:
                take = min(eq - start, self.cash)
                if take > 0:
                    self._change(T, -take)
                    self.taken += take
                    self.n["withdrawals"] += 1
            elif eq < start * v["floor_x"]:
                self._change(T, start - eq)
                self.put += start - eq
                self.n["blown"] += 1
        self._track()

    # ---------------------------------------------------------------- one order at Polymarket (exchange.py)
    def _avail(self, up, bid):
        """exchange.py _avail: what this wallet's own orders took at a price stays gone, until the size recorded there is
        larger than it was when they took (someone quoted there again). bid: a bid of the book (a sell takes it), else
        an ask."""
        if not self.impact:
            return None
        side = (up, bid)

        def avail(p, a):
            for i, e in enumerate(self.took):
                if e is not None and e[0] == side and e[1] == p:
                    if a > e[3] + EPS:
                        self.took[i] = None
                        return a
                    return max(0.0, a - e[2])
            return a
        return avail

    def _taken(self, up, bid, plan):
        """exchange.py _take: remember what was just taken, price by price (TOOK prices; a new one over the oldest place)."""
        if not self.impact:
            return
        side = (up, bid)
        for p, q, size in plan:
            for e in self.took:
                if e is not None and e[0] == side and e[1] == p:
                    e[2] += q
                    e[3] = min(e[3], size)
                    break
            else:
                self.took[self.took_i] = [side, p, q, size]
                self.took_i = (self.took_i + 1) % TOOK

    def _trip(self, t):
        self.k += 1
        self.n["orders"] += 1
        out, back, waits = self.luck.order(self.slug, self.k)
        t_send = t + self.order_s
        return t_send, t_send + out + self.front_s, back, waits

    def _held(self, t_send, t_arr, price, waits):
        """The order can match: it is held, then waits its turn -> when it is matched."""
        again = (t_send - self.last_send) <= self.again_s
        self.last_send = t_send
        return t_arr + self.hold_s + waits[2 * int(price <= self.low_px + PEPS) + int(again)]

    def fak(self, t, up, limit, usd, booked_rate):
        """A fill-and-kill BUY of usd dollars at limit or better, sent at window time t -> what came of it. booked_rate: the
        fee rate the BOT adds when it books the fill (a regular copy: its own rate; a long shot: none)."""
        t_send, t_arr, back, waits = self._trip(t)
        none = {"status": "no_match", "shares": 0.0, "usd": 0.0, "fee": 0.0, "t_answer": t_arr + back, "limit": limit, "order_usd": usd}
        rec = {"slug": self.slug, "k": self.k, "side": "BUY", "up": up, "price": limit, "usd": usd, "sent": t_send, "arrived": t_arr,
               "matched": None, "filled": 0.0, "spent": 0.0, "fee": 0.0, "status": "no_match"}
        self.orders.append(rec)
        if self.door and (usd + EPS < self.min_usd or usd + usd * self.rate * (1.0 - limit) > self.cash + 1e-6):
            rec["status"] = "refused"
            return dict(none, status="refused")
        pr, _ = self._levels("a", up, t_send if self.at_send else t_arr)
        if not (pr and pr[0] == pr[0] and pr[0] <= limit + PEPS):            # nothing to take at its price: answered at once
            return none
        t_match = rec["matched"] = self._held(t_send, t_arr, limit, waits)
        pr, sz = self._levels("a", up, t_send if self.at_send else t_match)
        got, spent, fee, plan = take_asks(pr, sz, limit, usd, self.rate, self.sized, self.share, self._avail(up, False))
        if self.sized and pr and pr[-1] == pr[-1] and pr[-1] <= limit + PEPS and usd - spent >= 0.005:
            self.n["levels_out"] += 1                  # every price kept was inside its limit and it wanted more: the layout's ask_levels
        if got <= 0:
            return dict(none, t_answer=t_match + back)
        self._taken(up, False, plan)
        self._change(self.t0 + t_match, -(spent + fee), self.t0 + t_match + back, spent + booked_fee(got, spent, booked_rate))
        self.fees += fee
        self.open_cost += spent + fee
        rec.update(filled=got, spent=spent, fee=fee, status="matched")
        return {"status": "filled", "shares": got, "usd": spent, "fee": fee, "t_answer": t_match + back, "limit": limit, "order_usd": usd}

    # ---------------------------------------------------------------- the bot's live copy of a bet
    def entry(self, tr, t, liq_usd):
        """A bet has just been entered on paper (whole.py _execute): its live copy, by the kind of bet. t: when the copy
        leaves, in window seconds (the bet's own moment; after a flip, when the sell was answered).
        -> when the copy is over (until then the bot takes no other bet of its kind in this market), or None."""
        v = self.v
        if not self.on:
            return None
        if tr["kind"] == "longshot":
            if v["ls_live"] <= 0 or v["live_" + ("engine" if tr["band"] == "engine" else "sniper")] <= 0:
                return None
            lv = self._engine(tr, t) if tr["band"] == "engine" else self._snipe(tr, t, liq_usd)
        elif v["live_regular"] <= 0:
            return None
        else:
            lv = self._copy(tr, t)
        self._booked(tr, lv)
        return lv["t_done"]

    def _booked(self, tr, lv):
        lv["cost"], lv["bought"] = lv["usd"] + lv["fee"], lv["shares"]
        tr["live"] = lv
        b = self.by[tr["kind"]]
        if lv["shares"] > 0:
            b["bets"] += 1
            b["staked"] += lv["cost"]
        else:
            b["missed"] += 1

    def _copy(self, tr, t):
        """bot/copy_fak.py live_copy (order type FAK): up to copy_attempts fill-and-kill buys. The first at the paper price
        plus the cap; each later one at the ask the bot then holds plus the cap plus the sweep, and never at or under a
        limit that has just failed. The dollars: the stake the bot had ready, less what is filled already."""
        v, up, px = self.v, tr["up"], tr["price"]
        target = bot_stake(self.known(self.t0 + t), v["stake_pct"])
        cap = cap_for(v["cap_cents"], v["live_slip"])
        sh = usd = fee = 0.0
        failed, tl, tries, status, limit = None, t, 0, "TIMEOUT", None
        for a in range(1, int(v["copy_attempts"]) + 1):
            if tl >= self.L:
                break
            tries = a
            ask = px if a == 1 else self.ask_seen(tl, up, px)
            limit = copy_limit(ask, cap, min(v["sweep_max_cents"], (a - 1) * v["sweep_cents"]))
            if failed is not None and limit <= failed:
                top, stepped = copy_limit(ask, cap, v["sweep_max_cents"]), min(0.99, r2(failed + 0.01))
                limit = min(top, stepped) if top > failed else stepped
            want = order_usd(max(0.0, target - usd) if usd > 0 else target, limit, self.known(self.t0 + tl), v["bot_fee_rate"])
            if want <= 0:
                status = "INSUFFICIENT_FUNDS"
                break
            o = self.fak(tl, up, r3(limit), want, v["bot_fee_rate"])
            tl = o["t_answer"]
            if o["status"] == "filled":
                failed = None
                sh, usd, fee = sh + o["shares"], usd + o["usd"], fee + o["fee"]
                if max(0.0, target - usd) < max(1.0, limit * 5.0) or usd >= target * 0.99:
                    break
            elif o["status"] == "refused":             # "not enough balance": the bot stops
                status = "FAILED"
                break
            else:
                failed = limit
            tl += v["copy_retry_ms"] / 1000.0
        return {"status": "FILLED" if sh > 0 else status, "shares": sh, "usd": usd, "fee": fee, "tries": tries, "limit": limit,
                "target": target, "partial": bool(sh > 0 and usd < target * 0.99), "t_done": tl}

    def _snipe(self, tr, t, liq_usd):
        """main.py _continuous_live_copy_fill for a sniper long shot sent fill-and-kill: at its price cap, whole shares,
        again after a miss; the first fill, whole or part, ends it."""
        v, up, px = self.v, tr["up"], tr["price"]
        aggressive = v["ls_mode"] > 0
        cap_check, cap = (v["ls_max_price"] if aggressive else 0.04), (v["ls_max_price"] if aggressive else 0.99)
        tl, tries, status, price = t, 0, "TIMEOUT", None
        for a in range(1, int(v["copy_attempts"]) + 1):
            if tl >= self.L:
                break
            tries = a
            ask = px if a == 1 else self.ask_seen(tl, up, px)
            bal = self.known(self.t0 + tl, 1.0 - 1e-12)                       # under a dollar no stake is ready: it asks its client
            amount = raw_stake(bal, v["ls_stake_pct"]) if v["ls_stake_pct"] > 0 else bot_stake(bal, v["stake_pct"])
            if ask > cap_check + 1e-9:
                status = "PRICE_ABOVE_CAP"
                break
            low = r2(max(1.0, math.ceil(5.0 * ask * 100.0) / 100.0))
            if bal < low:
                status = "INSUFFICIENT_FUNDS"
                break
            amount = max(amount, low)
            if liq_usd == liq_usd and liq_usd >= low and amount > liq_usd:
                amount = r2(liq_usd)
            price = min(cap, r4(ask + v["live_slip"] + min(0.08, (a - 1) * 0.015)))
            shares = order_shares(max(1.0, amount), price, bal)
            price = tick_px(price, 3 if price < 0.04 else 2)                 # the tick the order is signed with: half UP
            o = self.fak(tl, up, price, r6(shares * price), 0.0)
            tl = o["t_answer"]
            if o["status"] == "filled":
                return {"status": "FILLED", "shares": o["shares"], "usd": o["usd"], "fee": o["fee"], "tries": a, "limit": price,
                        "target": amount, "partial": o["usd"] < o["order_usd"] * 0.999, "t_done": tl}
            if o["status"] == "refused":
                status = "FAILED"
                break
            tl += v["copy_retry_ms"] / 1000.0
        return {"status": status, "shares": 0.0, "usd": 0.0, "fee": 0.0, "tries": tries, "limit": price, "target": 0.0, "partial": False,
                "t_done": tl}

    def _engine(self, tr, t):
        """main.py _le_live_fak: ONE fill-and-kill buy of the engine's stake at the paper entry plus engine_cap_cents."""
        v, up = self.v, tr["up"]
        price = engine_price(tr["price"], v["le_cap_cents"])
        bal = self.known(self.t0 + t)
        stake = raw_stake(bal, v["le_stake_pct"] if v["le_stake_pct"] > 0 else v["stake_pct"])
        shares = order_shares(stake, price, bal)
        usd = r2(shares * price)
        none = {"shares": 0.0, "usd": 0.0, "fee": 0.0, "tries": 0, "limit": price, "target": stake, "partial": False, "t_done": t}
        if usd <= 0 or bal < usd:
            return dict(none, status="INSUFFICIENT_FUNDS")
        o = self.fak(t, up, price, r6(shares * price), 0.0)
        if o["status"] != "filled":
            return dict(none, status="FAILED" if o["status"] == "refused" else "MISSED", tries=1, t_done=o["t_answer"])
        return {"status": "FILLED", "shares": o["shares"], "usd": o["usd"], "fee": o["fee"], "tries": 1, "limit": price,
                "target": stake, "partial": o["shares"] < shares * 0.999, "t_done": o["t_answer"]}

    def maker(self, tr, t):
        """A maker bid was filled on paper (whole.py _maker): the same fill in the wallet, the bid's size taken from the
        live balance as the bot sizes a live bid. A maker pays no fee. Roughly: the bid itself is not an order here."""
        v = self.v
        if not self.on or v["ls_live"] <= 0 or v["live_maker"] <= 0:
            return
        px, bal = tr["price"], max(0.0, self.known(self.t0 + t))
        usd = v["mk_stake_pct"] / 100.0 * bal if v["mk_stake_pct"] > 0 else raw_stake(bal, v["stake_pct"])
        shares = maker_shares(usd, px, bal) if usd > 0 else 0.0
        none = {"shares": 0.0, "usd": 0.0, "fee": 0.0, "tries": 0, "limit": px, "target": usd, "partial": False, "t_done": t}
        if shares <= 0 or shares * px > bal + 1e-9:
            self._booked(tr, dict(none, status="INSUFFICIENT_FUNDS"))
            return
        self._change(self.t0 + t, -(shares * px), self.t0 + t, shares * px)
        self.open_cost += shares * px
        self._booked(tr, dict(none, status="FILLED", shares=shares, usd=shares * px, tries=1))

    # ---------------------------------------------------------------- flips and early exits: the live sell
    def blocks(self, tr):
        """True when the bot's live sell of this bet would be refused (under Polymarket's 5 shares for an order that can
        rest): the bot then leaves the bet as it is, on paper too, and tries again at its next pass."""
        lv = tr.get("live")
        if not self.on or lv is None or lv["shares"] <= 0 or self.v["live_sells"] <= 0 or self.v["live_blocks_flip"] <= 0:
            return False
        return self.door and r2(lv["shares"]) + EPS < self.min_sh

    def sell(self, tr, t, px):
        """main.py maybe_flip_position / maybe_tp_sl: the copy's shares are offered at the paper exit price with a limit
        SELL. The bids at that price or above are taken when its turn comes; what is left rests on the book.
        -> the window time at which the sell is answered (the paper side goes on from there)."""
        lv = tr.get("live")
        if not self.on or lv is None or lv["shares"] <= 0:
            return t
        if self.v["live_sells"] <= 0:                  # the copy is kept to the result
            self._to_loose(tr["up"], lv["shares"], lv["cost"])
            lv["shares"] = 0.0
            return t
        sh, price, up, cost = r2(lv["shares"]), r4(px), tr["up"], lv["cost"]
        t_send, t_arr, back, waits = self._trip(t)
        if self.door and sh + EPS < self.min_sh:       # refused (live_blocks_flip off: the paper side goes on, the shares stay)
            self.n["blocked"] += 1
            self._to_loose(up, lv["shares"], cost)
            lv["shares"] = 0.0
            return t_arr + back
        self.n["sells"] += 1
        rec = {"slug": self.slug, "k": self.k, "side": "SELL", "up": up, "price": price, "shares": sh, "sent": t_send, "arrived": t_arr,
               "matched": None, "filled": 0.0, "spent": 0.0, "fee": 0.0, "status": "live"}
        self.orders.append(rec)
        bp, _ = self._levels("b", up, t_send if self.at_send else t_arr)
        sold = got = fee = 0.0
        plan = []
        if bp and bp[0] == bp[0] and bp[0] >= price - PEPS:
            t_done = rec["matched"] = self._held(t_send, t_arr, price, waits)
            bp, bs = self._levels("b", up, t_send if self.at_send else t_done)
            sold, got, fee, plan = take_bids(bp, bs, price, sh, self.rate, self.sized, self.share, self._avail(up, True))
            if self.sized and bp and bp[-1] == bp[-1] and bp[-1] >= price - PEPS and sh - sold > EPS:
                self.n["levels_out"] += 1
            self._taken(up, True, plan)
            rec.update(filled=sold, spent=got, fee=fee, status="matched" if sh - sold <= 0.005 else "live")
        else:
            t_done = t_arr                              # not at its price: it rests from its arrival
        left = sh - sold
        part = cost * (sold / sh) if left > 0.005 else cost
        if sold > 0:
            self._change(self.t0 + t_done, got - fee)
        self.fees += fee
        self.open_cost -= part
        if sold > 0 or left <= 0.005:
            self._result("regular", self.t0 + t_done, got - fee - part)
        more = 0.0
        if left > 0.005:                                # the rest stays on the book at its price (exchange.py _rest, _work)
            self.n["sells_rested"] += 1
            pr, sz = self._levels("a", up, t_done)
            queue = next((z for p_, z in zip(pr, sz) if p_ == p_ and abs(p_ - price) < 5e-7), 0.0)     # the size already offered there is ahead of it
            until = INF
            if self.expire:                             # Polymarket takes a GTD order down a minute before its stamp, and every order at the close
                until = min(math.floor(max(self.t0 + t + 300.0, self.t0 + self.L)) - 60.0 - self.t0, self.until_close)
            more, when = self._rest_life(up, price, left, t_done, until, queue, plan)
            keep = cost - part
            if more > 0:
                part2 = keep * (more / left) if left - more > 0.005 else keep
                for t_k in when:                        # its dollars come as it is filled: booked in equal parts
                    self._change(self.t0 + t_k, more * price / STEPS)
                self.open_cost -= part2
                self._result("regular", self.t0 + when[-1], more * price - part2)
                self.n["rest_fills"] += 1
                keep -= part2
            if left - more > 0.005:                     # never bought: the shares stay in the wallet to the result
                self._to_loose(up, left - more, keep)
        rec.update(rest_filled=more)
        lv.update(sold=sold, sold_usd=got, sold_fee=fee, rested=left if left > 0.005 else 0.0, rest_filled=more)
        lv["shares"] = 0.0
        self._cycles(self.t0 + t_done)
        return t_done + back

    def _to_loose(self, up, sh, cost):
        self.loose[up][0] += sh
        self.loose[up][1] += cost

    def _result(self, kind, T, usd, of=None):
        self.by[kind]["result"] += usd
        self.results.append((self.attr, T, usd, kind, self.t0 if of is None else of))     # of: the start of the bet's own window

    def _rest_life(self, up, price, left, t_from, until, queue, plan):
        """What becomes of a SELL resting at `price` from window time t_from until `until` (exchange.py _rest, _work),
        worked out at once from what was recorded after it:
          trades   a buyer who took at a higher price would have taken this order first, so it is filled for that
                   trade's size; a trade at its own price fills it once the size that was offered there before it
                   (queue) is used up
          bids     when the exchange's book shows a bid at its price or above, it is filled for that bid's size; the same
                   bid does not fill it twice (a bid counts again when its size is larger than it was at the last fill)
        plan: what the order itself took when it was matched (those bids are gone the same way).
        -> (shares filled, [when each of STEPS equal parts of them was half in])."""
        none = (0.0, [t_from] * STEPS)
        if not self.rest_fills:
            return none
        tt, tp, ts, td = self.q[up]
        a = np.zeros(len(tt))
        if len(tt):
            px, sz = np.round(tp.astype(np.float64) * 1e4) / 1e4, ts.astype(np.float64)
            m = (tt > t_from) & (tt <= until) & (td >= 0) & (sz > 0)
            above = np.cumsum(np.where(m & (px > price + 5e-7), sz, 0.0))
            at = np.cumsum(np.where(m & (np.abs(px - price) <= 5e-7), sz, 0.0))
            a = above + np.maximum(at - queue, 0.0)                           # what trades have brought its way by each of them
        xt = self.xt
        d = np.zeros(len(xt))
        if self.cross and len(xt):
            b0 = np.round(np.asarray(self.lv[("bp", up)][:, 0], dtype=np.float64) * 1e4) / 1e4
            s0 = np.round(np.asarray(self.lv[("bs", up)][:, 0], dtype=np.float64) * 1e4) / 1e4 * self.share
            ok = (xt > t_from) & (xt <= until) & (b0 >= price - PEPS) & (s0 > 0)
            tick = 0.001 if (price < 0.04 - 1e-9 or price > 0.96 + 1e-9) else 0.01
            with np.errstate(invalid="ignore"):
                grp = np.clip(np.round((b0 - price) / tick), 0, GROUPS - 1)
            came = np.zeros(len(xt))
            for g in range(GROUPS):
                first = max([z for p_, _, z in plan if min(max(round((p_ - price) / tick), 0), GROUPS - 1) == g], default=0.0)
                mine = ok & (grp == g)
                seen = np.maximum.accumulate(np.where(mine, s0, -INF))
                before = np.maximum(np.concatenate([[-INF], seen[:-1]]), first)   # the largest size this price has been filled for
                came += np.where(mine & (s0 > before + EPS), s0, 0.0)
            d = np.cumsum(came)                                               # what bids have brought its way by each change of the book
        a_end, d_end = (float(a[-1]) if len(a) else 0.0), (float(d[-1]) if len(d) else 0.0)
        total = a_end + d_end
        if total <= 0:
            return none
        filled = min(left, total)
        if left - filled <= 0.005:
            filled = left
        # the two together, each on its own clock (at one instant a trade comes before a change of the book)
        ix, jx = np.searchsorted(xt, tt, side="left") - 1, np.searchsorted(tt, xt, side="right") - 1
        s_tr = a + np.where(ix >= 0, d[np.clip(ix, 0, None)] if len(d) else 0.0, 0.0) if len(tt) else np.zeros(0)
        s_x = d + np.where(jx >= 0, a[np.clip(jx, 0, None)] if len(a) else 0.0, 0.0) if len(xt) else np.zeros(0)
        times = []
        for k in range(1, STEPS + 1):
            need = filled * (k - 0.5) / STEPS - 1e-9
            t = INF
            for clock, reach in ((tt, s_tr), (xt, s_x)):
                hit = reach >= need
                if len(clock) and hit.any():
                    t = min(t, float(clock[int(np.argmax(hit))]))
            times.append(t)
        return filled, times

    # ---------------------------------------------------------------- the result
    def end_window(self, open_bets):
        """The window is over: what the wallet holds of it waits for the market's result and the redeem."""
        if self.pend is not None:                      # the window before was not paid inside this one: it is now
            self.pay(min(self.pend["t"], self.t0 + self.L))
        p = {"t": self.pay_at, "win_up": self.win_up, "t0": self.t0, "regular": {True: 0.0, False: 0.0}, "longshot": {True: 0.0, False: 0.0},
             "cost": {"regular": 0.0, "longshot": 0.0}}
        for up in (True, False):
            p["regular"][up] += self.loose[up][0]
            p["cost"]["regular"] += self.loose[up][1]
            self.loose[up] = [0.0, 0.0]
        for tr in sorted(open_bets, key=lambda x: x["kind"] != "regular"):       # the regular bet first, then the long shots as they came
            lv = tr.get("live")
            if lv is not None and lv["shares"] > 0:
                p[tr["kind"]][tr["up"]] += lv["shares"]
                p["cost"][tr["kind"]] += lv["cost"]
        if any(p[k][u] > 0 for k in ("regular", "longshot") for u in (True, False)) or p["cost"]["regular"] or p["cost"]["longshot"]:
            self.pend = p

    def pay_due(self, T):
        if self.pend is not None and T >= self.pend["t"]:
            self.pay(self.pend["t"])

    def pay(self, T):
        """The market has its result and the shares are redeemed: a dollar a share for the side that won."""
        p, self.pend = self.pend, None
        for kind in ("regular", "longshot"):
            won = p[kind][p["win_up"]]
            if won > 0:
                self._change(T, won)
            self.open_cost -= p["cost"][kind]
            self._result(kind, T, won - p["cost"][kind], of=p["t0"])
        self._cycles(T)

    def finish(self):
        """The last window's shares are paid too (after the data's end: counted with the held-back part when there is one)."""
        if self.pend is not None:
            self.attr = INF
            self.pay(self.pend["t"])
        return self

    def summary(self):
        nw = self.worth()
        split = nw if self.split is None else self.split
        cut = INF if self.train_until is None else self.train_until
        out = {"balance": self.cash + self.open_cost, "growth": nw / self.start, "worst_drop": self.mdd, "fees": self.fees,
               "taken": self.taken, "put": self.put, "train_growth": split / self.start, "test_growth": nw / split,
               "train_result": sum(x[2] for x in self.results if x[0] < cut or self.train_until is None),      # no split: all of it is "train"
               "test_result": sum(x[2] for x in self.results if x[0] >= cut and self.train_until is not None)}
        out.update(self.n)
        for kind, b in self.by.items():
            out[kind] = dict(b)
        return out


def read_balance_csv(path):
    """A simulator run's balance.csv (record.balance_csv) -> what Wallet takes as `reads`: when each of the bot's looks at
    its balance was answered, and for the real reads among them when they were answered and what moment they saw."""
    import csv
    ans, real_ans, real_seen = [], [], []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            ans.append(float(r["answered"]))
            if r["asked_polymarket"] == "1" and r["seen_at"]:
                real_ans.append(float(r["answered"]))
                real_seen.append(float(r["seen_at"]))
    return np.array(ans), np.array(real_ans), np.array(real_seen)
