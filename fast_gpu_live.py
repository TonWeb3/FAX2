"""The whole bot's live side for many settings at once: the wallet in the sweep's walk.

live.py follows one setting's wallet order by order. This file does the same for thousands of settings together, as
gpu_whole.py does for the paper book, and must end with the same shares, fees and dollars: gpu_check.py holds it to
live.py. Read live.py first: every function here is the function of the same name there, with one number per setting
in place of one number.

What is kept per setting (the names start with L, H, K, X or OL):
  Lc, L_open        the wallet's dollars; what the shares it holds cost
  H_tw .. H_b       its last changes (when, dollars, when the bot booked it, how much): what the bot knows of its balance
  LP_*              the window before: shares waiting for the result and the redeem
  per window: Lk the orders sent on its market, Llast the last one that could match, OL_sh / OL_cost the live copy of
  each open bet (the paper book's own slots), X_* shares no order is out for, K_* what its own orders took of the books,
  flight until when a long shot's copy is on its way."""
import random

import numpy as np

try:
    import torch
except ImportError:                                    # pragma: no cover
    torch = None

import fast_gpu_wallet as L1

INF = float("inf")
EPS = L1.EPS
PEPS = L1.PEPS
KEY = 4096.0                                           # as gpu.py: (window, time) as one number
SLOTS = 6                                              # as gpu_whole.py
STATS = ("w_orders", "w_sells", "w_rested", "w_restf", "w_blocked", "w_wd", "w_blown", "w_reg_n", "w_reg_miss", "w_reg_st", "w_reg_pl",
         "w_ls_n", "w_ls_miss", "w_ls_st", "w_ls_pl", "w_pl_tr", "w_pl_te", "w_k_out", "w_lvl_out")


def tick_up(price, digits):
    """live.py tick_px for every number at once: a price already rounded to 4 places goes to `digits` places with a half
    UP, as the bot's order builder signs it (0.595 -> 0.60, where round(0.595, 2) gives 0.59)."""
    n = torch.round(price.to(torch.float64) * 1e4)     # the price as a whole count of 0.0001
    k = 10.0 ** (4 - digits)
    return torch.floor((n + k / 2.0) / k) / (10.0 ** digits)


def rnd(x, digits):
    """Python's round(x, digits) for every number at once, as the bot and live.py's r2 .. r6 round. Python rounds the
    number's exact value: 8.055 is stored a hair under 8.055, so it gives 8.05, while "times 100, round, over 100" gives
    8.06. So x times 10^digits is worked out with its rounding error (Dekker's product: p + e is the exact product), and
    the half is decided on that; an exact half goes to the even neighbour."""
    x = x.to(torch.float64)
    k = 10.0 ** digits
    p = x * k
    c = 134217729.0                                    # 2^27 + 1: splits a number into two halves of 26 bits
    a1 = x * c
    a_hi = a1 - (a1 - x)
    a_lo = x - a_hi
    b1 = k * c
    b_hi = b1 - (b1 - k)
    b_lo = k - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    n = torch.floor(p)
    d = (p - n) - 0.5
    up = (d > 0) | ((d == 0) & ((e > 0) | ((e == 0) & (torch.remainder(n, 2.0) == 1.0))))
    out = (n + up.to(torch.float64)) / k
    return torch.where(torch.isfinite(p) & (p.abs() < 4.0e15), out, x)


def copy_limit(ask, cap_cents, extra_cents):
    return rnd(torch.clamp(ask + (cap_cents + extra_cents) / 100.0, 0.01, 0.99), 4)


def cap_for(cap_cents, slip):
    return torch.where((cap_cents > 0) | (slip <= 0), cap_cents, rnd(slip * 100.0, 2))


def min_order_usd(price):
    return rnd(torch.clamp(torch.ceil(5.0 * price * 100.0 - 1e-6) / 100.0, min=1.0), 2)


def raw_stake(balance, pct):
    return torch.where(balance < 1.0, torch.zeros_like(balance), torch.clamp(torch.minimum(pct / 100.0 * balance, balance), min=1.0))


def bot_stake(balance, pct):
    return torch.where(balance < 1.0, torch.zeros_like(balance), rnd(torch.clamp(torch.minimum(pct / 100.0 * balance, balance), min=1.0), 2))


def order_usd(stake, price, balance, fee_rate):
    low = min_order_usd(price)
    room = torch.floor(balance / (1.0 + fee_rate.clamp(min=0.0) * (1.0 - price).clamp(min=0.0)) * 100.0 + 1e-6) / 100.0
    return torch.where(room < low, torch.zeros_like(room), rnd(torch.minimum(torch.maximum(stake, low), room), 2))


def share_step(px):
    m = torch.round(px * 1000.0).long()
    r = m % 10
    g = torch.where(r == 0, 10, torch.where(r == 5, 5, torch.where(r % 2 == 0, 2, 1)))
    return torch.where(m > 0, 10 // g, torch.ones_like(g)).double()


def order_shares(usd, px, max_usd):
    """live.order_shares: its two loops as sums, then set right with the loops' own tests (a sum can be a step off)."""
    step, pxs = share_step(px), px.clamp(min=1e-12)
    sh = torch.maximum(torch.full_like(px, 5.0), torch.ceil(usd.clamp(min=1.0) / pxs - 1e-9))
    sh = torch.ceil(sh / step) * step
    for _ in range(3):
        sh = torch.where(sh * px < 1.0 - 1e-9, sh + step, sh)
    down = torch.minimum(torch.ceil((sh * px - max_usd - 1e-9) / (step * pxs)).clamp(min=0.0),
                         torch.minimum(torch.floor((sh - 5.0) / step), torch.floor((sh * px - (1.0 - 1e-9)) / (step * pxs))).clamp(min=0.0))
    lo = sh - down * step
    may = lambda x: (x * px > max_usd + 1e-9) & (x - step >= 5.0) & ((x - step) * px >= 1.0 - 1e-9)     # the loop steps down from x
    for _ in range(2):
        lo = torch.where((lo < sh) & ~may(lo + step), lo + step, lo)                                     # a step too many
    for _ in range(2):
        lo = torch.where(may(lo), lo - step, lo)                                                         # a step too few
    return torch.where(px > 0, lo, torch.zeros_like(lo))


def engine_price(ask, cap_cents):
    raw = ask + cap_cents.clamp(min=0.0) / 100.0
    t = torch.where(raw < 0.04, torch.full_like(raw, 0.001), torch.full_like(raw, 0.01))
    return rnd(torch.clamp(torch.floor(raw / t + 1e-9) * t, 0.001, 0.99), 3)


def booked_fee(shares, usd, rate):
    p = (usd / shares.clamp(min=1e-300)).clamp(0.0, 1.0)
    return torch.where(shares > 0, rnd(shares * rate.clamp(min=0.0) * p * (1.0 - p), 5), torch.zeros_like(shares))


class WalletWalk:
    def __init__(self, walk):
        self.wk, self.sw, self.dev = walk, walk.sw, walk.dev
        sw, dev, S = walk.sw, walk.dev, walk.sw.S
        cfg = sw.cfg
        lat, exc = cfg["latency"], cfg["exchange"]
        self.luck = L1.Luck(cfg, sw.seed, sw.tf)
        self.order_s = float(cfg["think"]["order_us"]) / 1e6
        self.front_s, self.hold_s = float(lat["front_ms"]) / 1000.0, float(lat["taker_hold_ms"]) / 1000.0
        self.low_px, self.again_s = float(lat["wait_low_price"]), float(lat["wait_again_s"])
        self.at_send = str(exc.get("match_book", "match")).lower() == "send"
        self.sized, self.share = bool(exc.get("sizes", True)), float(exc.get("take_share", 1.0))
        self.impact = self.sized and bool(exc.get("impact", True))
        self.door = bool(exc.get("door_checks", True))
        self.min_sh, self.min_usd = float(exc.get("min_shares", 5.0)), float(exc.get("min_usd", 1.0))
        self.rest_fills, self.expire = bool(exc.get("rest_fills", True)), bool(exc.get("expire_cancel", True))
        self.cross = bool(exc.get("cross_fills", True))
        self.read_half = float(lat.get("rest_ms", 40.0)) / 2000.0
        self.phase_u = random.Random(f"{int(sw.seed)}:polls").random()
        p = walk.p
        z = lambda fill=0.0: torch.full((S,), float(fill), dtype=torch.float64, device=dev)
        zh = lambda fill=0.0: torch.full((S, L1.HIST), float(fill), dtype=torch.float64, device=dev)
        self.start = torch.where(p["peak_x"] > 0, p["start_usd"], p["wallet_usd"])
        self.won = p["wallet_on"] > 0
        self.poll = p["live_poll_s"]
        per = torch.ceil(p["live_read_s"] / self.poll.clamp(min=1e-12) - 1e-9).clamp(min=1.0)
        self.read_every = torch.where(self.poll > 0, per * self.poll, torch.zeros_like(self.poll))
        self.phase = self.phase_u * self.read_every
        walk.g.update({"Lc": self.start.clone(), "L_open": z(), "L_taken": z(), "L_put": z(), "L_top": self.start.clone(), "L_mdd": z(),
                       "L_fees": z(), "Lnw_split": z(float("nan")), "H_tw": zh(-INF), "H_d": zh(), "H_tb": zh(-INF), "H_b": zh(),
                       "LP_t": z(INF), "LP_win": torch.zeros(S, dtype=torch.bool, device=dev), "LP_ru": z(), "LP_rd": z(), "LP_lu": z(),
                       "LP_ld": z(), "LP_cr": z(), "LP_cl": z()})
        for k in STATS:
            walk.stats[k] = z()
        self.attempts = int(max(1, np.max(np.floor(sw.grid["copy_attempts"])))) if S else 1
        self.orders = []                               # every order of the settings in sw.collect, as the simulator's orders.csv has them

    # ------------------------------------------------------------------ a day's books and luck
    def day(self, f):
        dev, dt = self.dev, self.sw.dt
        W = len(f["starts"])
        xoff, qoff = np.asarray(f["xoff"], dtype=np.int64), np.asarray(f["qoff"], dtype=np.int64)
        g = lambda k, d=dt: torch.as_tensor(np.asarray(f[k]), dtype=d, device=dev)
        xwin = np.repeat(np.arange(W, dtype=np.float64), np.diff(xoff))
        d = {"xoff": xoff, "qoff": qoff, "xt": g("xt", torch.float64),
             "xkey": torch.as_tensor(xwin * KEY + np.asarray(f["xt"], dtype=np.float64), dtype=torch.float64, device=dev)}
        for k in ("x_apu", "x_asu", "x_apd", "x_asd", "x_bpu", "x_bsu", "x_bpd", "x_bsd", "qp", "qs"):
            d[k] = g(k)
        d["qt"] = g("qt", torch.float64)
        d["qd"] = torch.as_tensor(np.asarray(f["qd"]).astype(np.int64), device=dev)
        d["qu"] = torch.as_tensor(np.asarray(f["qu"]).astype(bool), device=dev)
        tabs = [self.luck.table(str(sl)) for sl in f["slugs"]]
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64, device=dev)
        d["out"], d["back"], d["wait"] = t([x[0] for x in tabs]), t([x[1] for x in tabs]), t([x[2] for x in tabs])
        d["pay_s"] = np.array([self.luck.pay_s(str(sl)) for sl in f["slugs"]], dtype=np.float64)
        d["close_s"] = np.array([self.luck.resolve_s(str(sl)) for sl in f["slugs"]], dtype=np.float64)
        mkt, bot = np.asarray(f["win_mkt"]).astype(np.int64), np.asarray(f["win_bot"]).astype(np.int64)
        d["up_mkt"] = np.where(mkt >= 0, mkt, bot) == 1
        d["rate"] = L1.fee_rate(self.sw.cfg, float(f["starts"][0])) if W else 0.0
        d["ka"], d["kb"] = int(np.asarray(f["x_apu"]).shape[1]) if np.asarray(f["x_apu"]).ndim == 2 else 1, int(np.asarray(f["x_bpu"]).shape[1]) if np.asarray(f["x_bpu"]).ndim == 2 else 1
        self.d = d

    # ------------------------------------------------------------------ a window
    def window(self, s, q, w, t0, train_until):
        """The window starts: what was due between windows is paid (a hole in the data), the window's own things are
        empty, and the wallet's worth is noted where the held-back part begins."""
        n, dev = len(s["Lc"]), self.dev
        fz = lambda fill=0.0: torch.full((n,), float(fill), dtype=torch.float64, device=dev)
        due = torch.isfinite(s["LP_t"]) & (s["LP_t"] <= t0)
        if bool(due.any()):
            tr = torch.ones(n, dtype=torch.bool, device=dev) if train_until is None else (s["LP_t"] < train_until)
            if train_until is not None and bool((due & ~tr).any()):          # the held-back part began before this pay
                nw = self.worth(s)
                s["Lnw_split"] = torch.where(due & ~tr & torch.isnan(s["Lnw_split"]), nw, s["Lnw_split"])
            self.pay(s, q, due, s["LP_t"].clone(), tr)
        s["Lk"], s["Llast"], s["flight"] = fz(), fz(-INF), fz(-INF)
        s["OL_sh"] = torch.zeros(n, SLOTS, dtype=torch.float64, device=dev)
        s["OL_cost"] = torch.zeros(n, SLOTS, dtype=torch.float64, device=dev)
        s["X_u"], s["X_d"], s["X_c"] = fz(), fz(), fz()
        s["K_px"] = torch.full((n, L1.TOOK), float("nan"), dtype=torch.float64, device=dev)
        s["K_q"], s["K_ref"] = torch.zeros(n, L1.TOOK, dtype=torch.float64, device=dev), torch.zeros(n, L1.TOOK, dtype=torch.float64, device=dev)
        s["K_up"] = torch.zeros(n, L1.TOOK, dtype=torch.bool, device=dev)
        s["K_bid"] = torch.zeros(n, L1.TOOK, dtype=torch.bool, device=dev)
        s["K_i"] = torch.zeros(n, dtype=torch.long, device=dev)
        s["_w"], s["_wt0"] = w, t0

    def mark(self, s):
        """The held-back part begins here: what the wallet is worth before anything of it."""
        s["Lnw_split"] = torch.where(torch.isnan(s["Lnw_split"]), self.worth(s), s["Lnw_split"])

    def end_window(self, s, q, w, t0, L):
        n = len(s["Lc"])
        old = torch.isfinite(s["LP_t"])
        if bool(old.any()):                            # the window before was not paid inside this one: it is now
            self.pay(s, q, old, torch.minimum(s["LP_t"], torch.full_like(s["LP_t"], t0 + L)), s["_train"])
        ls, up = s["O_ls"], s["O_up"]
        zero = torch.zeros_like(s["OL_sh"])
        tot = lambda m, a: torch.where(m, a, zero)
        ru, rd = s["X_u"].clone(), s["X_d"].clone()
        lu, ld, cr, cl = torch.zeros_like(ru), torch.zeros_like(ru), s["X_c"].clone(), torch.zeros_like(ru)
        for k in range(SLOTS):                         # the regular bet first, then the long shots as they came
            sh, c, l_, u_ = s["OL_sh"][:, k], s["OL_cost"][:, k], ls[:, k], up[:, k]
            has = sh > 0
            ru, rd = ru + torch.where(has & ~l_ & u_, sh, zero[:, 0]), rd + torch.where(has & ~l_ & ~u_, sh, zero[:, 0])
            lu, ld = lu + torch.where(has & l_ & u_, sh, zero[:, 0]), ld + torch.where(has & l_ & ~u_, sh, zero[:, 0])
            cr, cl = cr + torch.where(has & ~l_, c, zero[:, 0]), cl + torch.where(has & l_, c, zero[:, 0])
        del tot
        has = (ru > 0) | (rd > 0) | (lu > 0) | (ld > 0) | (cr != 0) | (cl != 0)
        s["LP_ru"], s["LP_rd"], s["LP_lu"], s["LP_ld"], s["LP_cr"], s["LP_cl"] = ru, rd, lu, ld, cr, cl
        s["LP_t"] = torch.where(has, torch.full((n,), t0 + L + float(self.d["pay_s"][w]), dtype=torch.float64, device=self.dev),
                                torch.full((n,), INF, dtype=torch.float64, device=self.dev))
        s["LP_win"] = torch.full((n,), bool(self.d["up_mkt"][w]), dtype=torch.bool, device=self.dev)

    # ------------------------------------------------------------------ what the bot knows of its balance
    def known(self, s, q, T, least=0.0):
        poll, every, phase = q["_poll"], q["_every"], q["_phase"]
        ps = poll.clamp(min=1e-12)
        P = torch.where(poll > 0, phase + torch.floor((T - phase) / ps) * poll, T)
        R = torch.where(poll > 0, phase + torch.floor((T - phase) / every.clamp(min=1e-12)) * every + self.read_half, T)
        base = s["Lc"].clone()
        for h in range(L1.HIST):
            base = base - torch.where(s["H_tw"][:, h] > R, s["H_d"][:, h], torch.zeros_like(base))
        seen = base.clone()
        for h in range(L1.HIST):
            tb = s["H_tb"][:, h]
            seen = seen - torch.where((tb > P) & (tb <= T), s["H_b"][:, h], torch.zeros_like(base))
        return torch.where(seen > least, seen, base)

    def change(self, s, sel, T, usd, booked_at=None, booked=None):
        if not bool(sel.any()):
            return
        s["Lc"] = torch.where(sel, s["Lc"] + usd, s["Lc"])
        m = sel.unsqueeze(1)
        new = (T, usd, torch.full_like(T, -INF) if booked_at is None else booked_at, torch.zeros_like(T) if booked is None else booked)
        for k, v in zip(("H_tw", "H_d", "H_tb", "H_b"), new):
            s[k] = torch.where(m, torch.cat([s[k][:, 1:], v.unsqueeze(1)], dim=1), s[k])

    def worth(self, s):
        return s["Lc"] + s["L_open"] + s["L_taken"] - s["L_put"]

    def cycles(self, s, q, sel, T):
        eq, start = s["Lc"] + s["L_open"], q["_wstart"]
        cyc = sel & (q["peak_x"] > 0)
        top = cyc & (eq >= start * q["peak_x"])
        take = torch.where(top, torch.minimum(eq - start, s["Lc"]), torch.zeros_like(eq))
        took = top & (take > 0)
        low = cyc & ~top & (eq < start * q["floor_x"])
        put = torch.where(low, start - eq, torch.zeros_like(eq))
        self.change(s, took, T, -take)
        s["L_taken"] = torch.where(took, s["L_taken"] + take, s["L_taken"])
        self.change(s, low, T, put)
        s["L_put"] = s["L_put"] + put
        self.wk._stat("w_wd", s, took)
        self.wk._stat("w_blown", s, low)
        nw = self.worth(s)
        s["L_top"] = torch.where(sel, torch.maximum(s["L_top"], nw), s["L_top"])
        s["L_mdd"] = torch.where(sel, torch.maximum(s["L_mdd"], 1.0 - nw / s["L_top"]), s["L_mdd"])

    def result(self, s, sel, usd, is_ls, train):
        """A sale or a pay: counted with its kind, and with the part of the span it falls in."""
        st = self.wk._stat
        if torch.is_tensor(is_ls):
            st("w_ls_pl", s, sel & is_ls, usd)
            st("w_reg_pl", s, sel & ~is_ls, usd)
        else:
            st("w_ls_pl" if is_ls else "w_reg_pl", s, sel, usd)
        if torch.is_tensor(train):
            st("w_pl_tr", s, sel & train, usd)
            st("w_pl_te", s, sel & ~train, usd)
        else:
            st("w_pl_tr" if train else "w_pl_te", s, sel, usd)

    # ------------------------------------------------------------------ the books
    def _row(self, w, t):
        d = self.d
        lo, hi = int(d["xoff"][w]), int(d["xoff"][w + 1]) - 1
        if hi < lo:
            return None
        k = torch.searchsorted(d["xkey"], w * KEY + t.clamp(max=KEY - 1.0), right=True) - 1
        return k.clamp(min=lo, max=hi)

    def _levels(self, w, t, up, side):
        """[n, levels] prices and sizes of a side of the exchange's book at each setting's own time (NaN / 0: none)."""
        d, k = self.d, self._row(w, t)
        width = d["ka"] if side == "a" else d["kb"]
        if k is None:
            n = len(t)
            return (torch.full((n, width), float("nan"), dtype=torch.float64, device=self.dev), torch.zeros(n, width, dtype=torch.float64, device=self.dev))
        u = up.unsqueeze(1)
        pr = torch.where(u, d[f"x_{side}pu"][k], d[f"x_{side}pd"][k]).double()
        sz = torch.where(u, d[f"x_{side}su"][k], d[f"x_{side}sd"][k]).double()
        pr, sz = pr.reshape(len(t), -1), sz.reshape(len(t), -1)
        return rnd(pr, 4), rnd(sz, 4)

    def ask_seen(self, D, w, t, up, fallback):
        lo, hi = int(D["blo"][0, w]), int(D["bhi"][0, w])
        if hi < lo:
            return fallback
        k = (torch.searchsorted(D["bkey"], w * KEY + t.clamp(max=KEY - 1.0), right=True) - 1).clamp(min=lo, max=hi)
        a = rnd(torch.where(up, D["b_au"][k], D["b_ad"][k]).double(), 4)
        return torch.where(torch.isfinite(a) & (a > 0), a, fallback)

    def _avail(self, s, m, up, bid, p, a):
        """live.Wallet._avail for one price a setting: what is left there of the recorded size. bid: the book's bids."""
        if not self.impact:
            return a
        hit = torch.isfinite(s["K_px"]) & (s["K_up"] == up.unsqueeze(1)) & (s["K_bid"] == bid) & (s["K_px"] == p.unsqueeze(1)) & m.unsqueeze(1)
        has = hit.any(dim=1)
        if not bool(has.any()):
            return a
        took, ref = torch.where(hit, s["K_q"], torch.zeros_like(s["K_q"])).sum(dim=1), torch.where(hit, s["K_ref"], torch.zeros_like(s["K_q"])).sum(dim=1)
        back = has & (a > ref + EPS)                   # someone quoted there again: what was taken is forgotten
        s["K_px"] = torch.where(hit & back.unsqueeze(1), torch.full_like(s["K_px"], float("nan")), s["K_px"])
        return torch.where(has & ~back, (a - took).clamp(min=0.0), a)

    def _taken(self, s, m, up, bid, p, qty, size):
        """live.Wallet._taken for one price a setting."""
        if not self.impact or not bool(m.any()):
            return
        hit = torch.isfinite(s["K_px"]) & (s["K_up"] == up.unsqueeze(1)) & (s["K_bid"] == bid) & (s["K_px"] == p.unsqueeze(1)) & m.unsqueeze(1)
        has = hit.any(dim=1)
        s["K_q"] = torch.where(hit, s["K_q"] + qty.unsqueeze(1), s["K_q"])
        s["K_ref"] = torch.where(hit, torch.minimum(s["K_ref"], size.unsqueeze(1)), s["K_ref"])
        new = m & ~has
        if bool(new.any()):
            at = new.unsqueeze(1) & (torch.arange(L1.TOOK, device=self.dev).unsqueeze(0) == s["K_i"].unsqueeze(1))
            s["K_px"] = torch.where(at, p.unsqueeze(1), s["K_px"])
            s["K_q"] = torch.where(at, qty.unsqueeze(1), s["K_q"])
            s["K_ref"] = torch.where(at, size.unsqueeze(1), s["K_ref"])
            s["K_up"] = torch.where(at, up.unsqueeze(1), s["K_up"])
            s["K_bid"] = torch.where(at, torch.full_like(s["K_bid"], bool(bid)), s["K_bid"])
            s["K_i"] = torch.where(new, (s["K_i"] + 1) % L1.TOOK, s["K_i"])

    # ------------------------------------------------------------------ one order at Polymarket
    def _trip(self, s, w, sel, t):
        d = self.d
        s["Lk"] = torch.where(sel, s["Lk"] + 1.0, s["Lk"])
        self.wk._stat("w_orders", s, sel)
        self.wk._stat("w_k_out", s, sel & (s["Lk"] > L1.KMAX))
        ki = (s["Lk"].long() - 1).clamp(min=0, max=L1.KMAX - 1)
        t_send = t + self.order_s
        return t_send, t_send + d["out"][w][ki] + self.front_s, d["back"][w][ki], d["wait"][w][ki]

    def _held(self, s, m, t_send, t_arr, price, waits):
        again = (t_send - s["Llast"]) <= self.again_s
        s["Llast"] = torch.where(m, t_send, s["Llast"])
        wi = 2 * (price <= self.low_px + PEPS).long() + again.long()
        return t_arr + self.hold_s + waits.gather(1, wi.unsqueeze(1)).squeeze(1)

    def fak(self, s, q, w, sel, t, up, limit, usd, booked_rate):
        """live.Wallet.fak for the settings in sel -> filled [n], refused [n], shares, dollars, fee, when answered."""
        t0, rate = s["_wt0"], self.d["rate"]
        z = torch.zeros_like(usd)
        t_send, t_arr, back, waits = self._trip(s, w, sel, t)
        refused = sel & self.door & ((usd + EPS < self.min_usd) | (usd + usd * rate * (1.0 - limit) > s["Lc"] + 1e-6)) if self.door else torch.zeros_like(sel)
        go = sel & ~refused
        pr, _ = self._levels(w, t_send if self.at_send else t_arr, up, "a")
        can = go & torch.isfinite(pr[:, 0]) & (pr[:, 0] <= limit + PEPS)
        t_match = self._held(s, can, t_send, t_arr, limit, waits)
        t_ans = torch.where(can, t_match + back, t_arr + back)
        got, spent, fee = z.clone(), z.clone(), z.clone()
        if bool(can.any()):
            pr, sz = self._levels(w, t_send if self.at_send else t_match, up, "a")
            budget, alive, plan = usd.clone(), can.clone(), []
            for i in range(pr.shape[1]):
                p = pr[:, i]
                alive = alive & torch.isfinite(p) & (p <= limit + PEPS)
                if not bool(alive.any()):
                    break
                a = sz[:, i] * self.share if self.sized else torch.full_like(p, 1e18)
                if self.sized:
                    a = self._avail(s, alive, up, False, p, a)
                qty = torch.floor(torch.minimum(a, budget / p) * 100.0 + 1e-7) / 100.0
                take = alive & (a > EPS) & (qty > 0)
                qty, pz = torch.where(take, qty, z), torch.where(take, p, z)          # (a price that is not there is NaN: kept out of the sums)
                got, spent, fee = got + qty, spent + qty * pz, fee + qty * rate * pz * (1.0 - pz)
                budget = budget - qty * pz
                plan.append((take, p, qty, sz[:, i]))
                alive = alive & ~(take & (budget < 0.005))
            if self.sized:                              # every price kept was inside its limit and it wanted more
                last = pr[:, -1]
                self.wk._stat("w_lvl_out", s, can & torch.isfinite(last) & (last <= limit + PEPS) & (usd - spent >= 0.005))
            for take, p, qty, size in plan:            # remembered once the whole order is through, as live.py does
                self._taken(s, take, up, False, p, qty, size)
        filled = can & (got > 0)
        self.change(s, filled, t0 + t_match, -(spent + fee), t0 + t_match + back, spent + booked_fee(got, spent, booked_rate))
        s["L_fees"] = s["L_fees"] + torch.where(filled, fee, z)
        s["L_open"] = s["L_open"] + torch.where(filled, spent + fee, z)
        self._note(s, w, sel, "BUY", up, limit, usd, None, t_send, t_arr, torch.where(can, t_match, torch.full_like(t_match, float("nan"))),
                   t_ans, got, spent, fee, torch.where(refused, 2, torch.where(filled, 1, 0)), None)
        return filled, refused, torch.where(filled, got, z), torch.where(filled, spent, z), torch.where(filled, fee, z), t_ans

    def _note(self, s, w, sel, side, up, price, usd, shares, t_send, t_arr, t_match, t_ans, filled, spent, fee, status, rest):
        """An order of a setting the sweep collects (its best ones): kept for orders_top.csv."""
        col = s.get("_col")
        if col is None or not bool((sel & col).any()):
            return
        words = {0: "no_match", 1: "matched", 2: "refused", 3: "resting"}
        for j in torch.nonzero(sel & col).squeeze(1).tolist():
            f = lambda x: None if x is None else float(x[j])
            self.orders.append({"setting": int(s["_ids"][j]), "slug": str(self.wk.d["slugs"][w]), "start": float(s["_wt0"]), "k": int(s["Lk"][j]),
                                "side": side, "outcome": "Up" if bool(up[j]) else "Down", "price": f(price), "usd": f(usd), "shares": f(shares),
                                "sent_s": f(t_send), "arrived_s": f(t_arr), "matched_s": f(t_match), "answered_s": f(t_ans), "filled_shares": f(filled),
                                "spent_usd": f(spent), "fee_usd": f(fee), "status": words[int(status[j])],
                                "rest_filled_shares": 0.0 if rest is None else float(rest[j])})

    # ------------------------------------------------------------------ the bot's live copy of a bet
    def entry(self, s, q, D, w, go, eng, is_ls, t, up, price, liq_usd, mm):
        """live.Wallet.entry for the settings whose bet has just been entered on paper (go). mm: each one's slot."""
        won = q["_won"]
        reg = go & ~is_ls & won & (q["live_regular"] > 0)
        snp = go & is_ls & ~eng & won & (q["ls_live"] > 0) & (q["live_sniper"] > 0)
        en = go & eng & won & (q["ls_live"] > 0) & (q["live_engine"] > 0)
        did = reg | snp | en
        if not bool(did.any()):
            return
        z = torch.zeros_like(price)
        sh, usd, fee, t_done = z.clone(), z.clone(), z.clone(), torch.full_like(price, -INF)
        for m, fn in ((reg, self._copy), (snp, self._snipe), (en, self._engine)):
            if bool(m.any()):
                a, b, c, e = fn(s, q, D, w, m, t, up, price, liq_usd)
                sh, usd, fee, t_done = torch.where(m, a, sh), torch.where(m, b, usd), torch.where(m, c, fee), torch.where(m, e, t_done)
        cost = usd + fee
        at = mm & did.unsqueeze(1)
        s["OL_sh"] = torch.where(at, sh.unsqueeze(1), s["OL_sh"])
        s["OL_cost"] = torch.where(at, cost.unsqueeze(1), s["OL_cost"])
        self._count(s, did, sh, cost, is_ls)
        ls = snp | en
        s["flight"] = torch.where(ls, torch.maximum(s["flight"], t_done), s["flight"])

    def _count(self, s, did, sh, cost, is_ls):
        st = self.wk._stat
        got = did & (sh > 0)
        st("w_reg_n", s, got & ~is_ls)
        st("w_ls_n", s, got & is_ls)
        st("w_reg_st", s, got & ~is_ls, cost)
        st("w_ls_st", s, got & is_ls, cost)
        st("w_reg_miss", s, did & ~got & ~is_ls)
        st("w_ls_miss", s, did & ~got & is_ls)

    def _copy(self, s, q, D, w, sel, t, up, px, liq_usd):
        t0, L = s["_wt0"], self.wk.d["L"]
        z = torch.zeros_like(px)
        target = bot_stake(self.known(s, q, t0 + t), q["stake_pct"])
        cap = cap_for(q["cap_cents"], q["live_slip"])
        sh, usd, fee = z.clone(), z.clone(), z.clone()
        failed = torch.full_like(px, float("nan"))
        tl, act = t.clone(), sel.clone()
        for a in range(1, self.attempts + 1):
            run = act & (a <= q["copy_attempts"]) & (tl < L)
            act = run
            if not bool(run.any()):
                break
            ask = px if a == 1 else self.ask_seen(D, w, tl, up, px)
            limit = copy_limit(ask, cap, torch.minimum(q["sweep_max_cents"], (a - 1) * q["sweep_cents"]))
            low = torch.isfinite(failed) & (limit <= failed)
            if bool((low & run).any()):
                top, stepped = copy_limit(ask, cap, q["sweep_max_cents"]), torch.clamp(rnd(failed + 0.01, 2), max=0.99)
                limit = torch.where(low, torch.where(top > failed, torch.minimum(top, stepped), stepped), limit)
            want = order_usd(torch.where(usd > 0, (target - usd).clamp(min=0.0), target), limit, self.known(s, q, t0 + tl), q["bot_fee_rate"])
            go = run & (want > 0)
            act = act & go                              # nothing to send for: the copy stops
            if not bool(go.any()):
                break
            filled, refused, a_sh, a_usd, a_fee, t_ans = self.fak(s, q, w, go, tl, up, rnd(limit, 3), want, q["bot_fee_rate"])
            tl = torch.where(go, t_ans, tl)
            sh, usd, fee = sh + a_sh, usd + a_usd, fee + a_fee
            done = filled & (((target - usd).clamp(min=0.0) < torch.clamp(limit * 5.0, min=1.0)) | (usd >= target * 0.99))
            failed = torch.where(filled, torch.full_like(failed, float("nan")), torch.where(go & ~refused, limit, failed))
            act = act & ~done & ~refused
            tl = torch.where(act, tl + q["copy_retry_ms"] / 1000.0, tl)
        return sh, usd, fee, tl

    def _snipe(self, s, q, D, w, sel, t, up, px, liq_usd):
        t0, L = s["_wt0"], self.wk.d["L"]
        z = torch.zeros_like(px)
        aggressive = q["ls_mode"] > 0
        cap_check = torch.where(aggressive, q["ls_max_price"], torch.full_like(px, 0.04))
        cap = torch.where(aggressive, q["ls_max_price"], torch.full_like(px, 0.99))
        sh, usd, fee = z.clone(), z.clone(), z.clone()
        tl, act = t.clone(), sel.clone()
        for a in range(1, self.attempts + 1):
            run = act & (a <= q["copy_attempts"]) & (tl < L)
            act = run
            if not bool(run.any()):
                break
            ask = px if a == 1 else self.ask_seen(D, w, tl, up, px)
            bal = self.known(s, q, t0 + tl, 1.0 - 1e-12)
            amount = torch.where(q["ls_stake_pct"] > 0, raw_stake(bal, q["ls_stake_pct"]), bot_stake(bal, q["stake_pct"]))
            low = rnd(torch.clamp(torch.ceil(5.0 * ask * 100.0) / 100.0, min=1.0), 2)
            go = run & ~(ask > cap_check + 1e-9) & ~(bal < low)
            act = act & go
            if not bool(go.any()):
                break
            amount = torch.maximum(amount, low)
            amount = torch.where(torch.isfinite(liq_usd) & (liq_usd >= low) & (amount > liq_usd), rnd(liq_usd, 2), amount)
            price = torch.minimum(cap, rnd(ask + q["live_slip"] + min(0.08, (a - 1) * 0.015), 4))
            shares = order_shares(amount.clamp(min=1.0), price, bal)
            price = torch.where(price < 0.04, tick_up(price, 3), tick_up(price, 2))  # the tick the order is signed with: half UP
            filled, refused, a_sh, a_usd, a_fee, t_ans = self.fak(s, q, w, go, tl, up, price, rnd(shares * price, 6), torch.zeros_like(px))
            tl = torch.where(go, t_ans, tl)
            sh, usd, fee = sh + a_sh, usd + a_usd, fee + a_fee
            act = act & ~filled & ~refused
            tl = torch.where(act, tl + q["copy_retry_ms"] / 1000.0, tl)
        return sh, usd, fee, tl

    def _engine(self, s, q, D, w, sel, t, up, px, liq_usd):
        t0 = s["_wt0"]
        price = engine_price(px, q["le_cap_cents"])
        bal = self.known(s, q, t0 + t)
        stake = raw_stake(bal, torch.where(q["le_stake_pct"] > 0, q["le_stake_pct"], q["stake_pct"]))
        shares = order_shares(stake, price, bal)
        usd = rnd(shares * price, 2)
        go = sel & ~((usd <= 0) | (bal < usd))
        z = torch.zeros_like(px)
        if not bool(go.any()):
            return z, z.clone(), z.clone(), t.clone()
        filled, refused, a_sh, a_usd, a_fee, t_ans = self.fak(s, q, w, go, t, up, price, rnd(shares * price, 6), torch.zeros_like(px))
        return a_sh, a_usd, a_fee, torch.where(go, t_ans, t)

    def maker(self, s, q, go, t, px, slot_mask):
        """live.Wallet.maker for the settings whose maker bid has just been filled on paper."""
        m = go & q["_won"] & (q["ls_live"] > 0) & (q["live_maker"] > 0)
        if not bool(m.any()):
            return
        T = s["_wt0"] + t
        bal = self.known(s, q, T).clamp(min=0.0)
        usd = torch.where(q["mk_stake_pct"] > 0, q["mk_stake_pct"] / 100.0 * bal, raw_stake(bal, q["stake_pct"]))
        shares = torch.where(usd > 0, self.wk._mk_shares(usd, px, bal), torch.zeros_like(usd))
        ok = m & (shares > 0) & ~(shares * px > bal + 1e-9)
        cost = shares * px
        self.change(s, ok, T, -cost, T, cost)
        s["L_open"] = torch.where(ok, s["L_open"] + cost, s["L_open"])
        at = slot_mask & ok.unsqueeze(1)
        s["OL_sh"] = torch.where(at, shares.unsqueeze(1), s["OL_sh"])
        s["OL_cost"] = torch.where(at, cost.unsqueeze(1), s["OL_cost"])
        self._count(s, m, torch.where(ok, shares, torch.zeros_like(shares)), cost, torch.ones_like(m))

    # ------------------------------------------------------------------ flips and early exits: the live sell
    def stuck(self, s, q):
        """live.Wallet.blocks: the settings whose regular bet's live sell would be refused."""
        sh = s["OL_sh"][:, 0]
        if not self.door:
            return torch.zeros_like(q["_won"])
        return q["_won"] & (sh > 0) & (q["live_sells"] > 0) & (q["live_blocks_flip"] > 0) & (rnd(sh, 2) + EPS < self.min_sh)

    def sell(self, s, q, w, sel, t, px, L):
        """live.Wallet.sell for the settings in sel (their regular bet, slot 0) -> when each one's paper side goes on."""
        t0, rate, wk = s["_wt0"], self.d["rate"], self.wk
        t_on = t.clone()
        sh0, cost = s["OL_sh"][:, 0].clone(), s["OL_cost"][:, 0].clone()
        on = sel & q["_won"] & (sh0 > 0)
        if not bool(on.any()):
            return t_on
        z = torch.zeros_like(px)
        up = s["O_up"][:, 0].clone()

        def loose(m, shares, c):
            s["X_u"] = s["X_u"] + torch.where(m & up, shares, z)
            s["X_d"] = s["X_d"] + torch.where(m & ~up, shares, z)
            s["X_c"] = s["X_c"] + torch.where(m, c, z)
        keep = on & (q["live_sells"] <= 0)             # the copy is kept to the result
        loose(keep, sh0, cost)
        go = on & ~keep
        sh, price = rnd(sh0, 2), rnd(px.double(), 4)
        if bool(go.any()):
            t_send, t_arr, back, waits = self._trip(s, w, go, t)
            refused = go & (sh + EPS < self.min_sh) if self.door else torch.zeros_like(go)
            wk._stat("w_blocked", s, refused)
            loose(refused, sh0, cost)
            t_on = torch.where(refused, t_arr + back, t_on)
            go = go & ~refused
            wk._stat("w_sells", s, go)
            bp, _ = self._levels(w, t_send if self.at_send else t_arr, up, "b")
            can = go & torch.isfinite(bp[:, 0]) & (bp[:, 0] >= price - PEPS)
            t_done = torch.where(can, self._held(s, can, t_send, t_arr, price, waits), t_arr)
            sold, got, fee = z.clone(), z.clone(), z.clone()
            kb = self.d["kb"]
            plan_p = torch.full((len(px), kb), float("nan"), dtype=torch.float64, device=self.dev)
            plan_s = torch.zeros(len(px), kb, dtype=torch.float64, device=self.dev)
            if bool(can.any()):
                bp, bs = self._levels(w, t_send if self.at_send else t_done, up, "b")
                want, alive, plan = sh.clone(), can.clone(), []
                for i in range(kb):
                    p = bp[:, i]
                    alive = alive & torch.isfinite(p) & (p >= price - PEPS)
                    if not bool(alive.any()):
                        break
                    a = bs[:, i] * self.share if self.sized else torch.full_like(p, 1e18)
                    if self.sized:
                        a = self._avail(s, alive, up, True, p, a)
                    qty = torch.minimum(a, want)
                    take = alive & (a > EPS) & (qty > 0)
                    qty, pz = torch.where(take, qty, z), torch.where(take, p, z)
                    sold, got, fee = sold + qty, got + qty * pz, fee + qty * rate * pz * (1.0 - pz)
                    want = want - qty
                    plan.append((take, p, qty, bs[:, i]))
                    plan_p[:, i] = torch.where(take, p, plan_p[:, i])
                    plan_s[:, i] = torch.where(take, bs[:, i], plan_s[:, i])
                    alive = alive & ~(take & (want <= EPS))
                if self.sized:
                    last = bp[:, -1]
                    wk._stat("w_lvl_out", s, can & torch.isfinite(last) & (last >= price - PEPS) & (sh - sold > EPS))
                for take, p, qty, size in plan:
                    self._taken(s, take, up, True, p, qty, size)
            left = sh - sold
            whole = left <= 0.005
            more_all = z.clone()
            part = torch.where(whole, cost, cost * (sold / sh.clamp(min=1e-300)))
            self.change(s, go & (sold > 0), t0 + t_done, got - fee)
            s["L_fees"] = s["L_fees"] + torch.where(go, fee, z)
            s["L_open"] = s["L_open"] - torch.where(go, part, z)
            self.result(s, go & ((sold > 0) | whole), got - fee - part, False, s["_train"])
            rest = go & ~whole
            if bool(rest.any()):
                wk._stat("w_rested", s, rest)
                ap, az = self._levels(w, t_done, up, "a")
                hit = torch.isfinite(ap) & ((ap - price.unsqueeze(1)).abs() < 5e-7)
                first = hit & (hit.long().cumsum(dim=1) == 1)
                queue = torch.where(first, az, torch.zeros_like(az)).sum(dim=1)
                until = torch.full_like(px, INF, dtype=torch.float64)
                if self.expire:
                    until = torch.clamp(torch.floor(torch.clamp(t0 + t + 300.0, min=t0 + L)) - 60.0 - t0, max=L + float(self.d["close_s"][w]))
                more, when = self._rest_life(s, w, rest, up, price, left, t_done, until, queue, plan_p, plan_s)
                keepc = cost - part
                part2 = torch.where(left - more > 0.005, keepc * (more / left.clamp(min=1e-300)), keepc)
                m2 = rest & (more > 0)
                more_all = torch.where(m2, more, more_all)
                for j in range(L1.STEPS):              # its dollars come as it is filled: booked in equal parts
                    self.change(s, m2, t0 + when[:, j], more * price / L1.STEPS)
                s["L_open"] = s["L_open"] - torch.where(m2, part2, z)
                self.result(s, m2, more * price - part2, False, s["_train"])
                wk._stat("w_restf", s, m2)
                keepc = keepc - torch.where(m2, part2, z)
                loose(rest & (left - more > 0.005), left - more, keepc)
            self.cycles(s, q, go, t0 + t_done)
            t_on = torch.where(go, t_done + back, t_on)
            self._note(s, w, go | refused, "SELL", up, price, None, sh, t_send, t_arr, torch.where(can, t_done, torch.full_like(t_done, float("nan"))),
                       torch.where(go, t_done + back, t_arr + back), sold, got, fee,
                       torch.where(refused, 2, torch.where(whole, 1, 3)), more_all)
        gone = on.unsqueeze(1) & (torch.arange(SLOTS, device=self.dev).unsqueeze(0) == 0)
        s["OL_sh"] = torch.where(gone, torch.zeros_like(s["OL_sh"]), s["OL_sh"])
        s["OL_cost"] = torch.where(gone, torch.zeros_like(s["OL_cost"]), s["OL_cost"])
        return t_on

    def _rest_life(self, s, w, rest, up, price, left, t_from, until, queue, plan_p, plan_s):
        """live.Wallet._rest_life for the settings in rest -> (shares filled [n], when each of its STEPS parts was half in [n, STEPS])."""
        n, dev, d, K = len(left), self.dev, self.d, L1.STEPS
        more = torch.zeros(n, dtype=torch.float64, device=dev)
        when = t_from.unsqueeze(1).repeat(1, K)
        if not self.rest_fills:
            return more, when
        rows_all = torch.nonzero(rest).squeeze(1)
        qlo, qhi, xlo, xhi = int(d["qoff"][w]), int(d["qoff"][w + 1]), int(d["xoff"][w]), int(d["xoff"][w + 1])
        m_, x_ = qhi - qlo, xhi - xlo
        if m_ + x_ == 0 or not len(rows_all):
            return more, when
        tt, xt = d["qt"][qlo:qhi], d["xt"][xlo:xhi]
        ix = torch.searchsorted(xt, tt, right=False) - 1                      # the book's last change before each trade
        jx = torch.searchsorted(tt, xt, right=True) - 1                       # the last trade at or before each change of the book
        step = max(1, int(self.sw._room() // ((m_ + x_) * 120)))
        for c0 in range(0, len(rows_all), step):
            r = rows_all[c0:c0 + step]
            u, pr, lf, tf_, un, qu0 = up[r], price[r], left[r], t_from[r], until[r], queue[r]
            k = len(r)
            a = torch.zeros(k, m_, dtype=torch.float64, device=dev)
            if m_:
                px, sz = rnd(d["qp"][qlo:qhi].double(), 4), d["qs"][qlo:qhi].double()
                m = ((d["qu"][qlo:qhi].unsqueeze(0) == u.unsqueeze(1)) & (tt.unsqueeze(0) > tf_.unsqueeze(1)) & (tt.unsqueeze(0) <= un.unsqueeze(1))
                     & (d["qd"][qlo:qhi] >= 0).unsqueeze(0) & (sz > 0).unsqueeze(0))
                above = torch.where(m & (px.unsqueeze(0) > pr.unsqueeze(1) + 5e-7), sz.unsqueeze(0), a).cumsum(dim=1)
                at = torch.where(m & ((px.unsqueeze(0) - pr.unsqueeze(1)).abs() <= 5e-7), sz.unsqueeze(0), a).cumsum(dim=1)
                a = above + (at - qu0.unsqueeze(1)).clamp(min=0.0)
                del m, above, at
            dd = torch.zeros(k, x_, dtype=torch.float64, device=dev)
            if self.cross and x_:
                b0 = rnd(torch.where(u.unsqueeze(1), d["x_bpu"][xlo:xhi, 0].unsqueeze(0), d["x_bpd"][xlo:xhi, 0].unsqueeze(0)).double(), 4)
                s0 = rnd(torch.where(u.unsqueeze(1), d["x_bsu"][xlo:xhi, 0].unsqueeze(0), d["x_bsd"][xlo:xhi, 0].unsqueeze(0)).double(), 4) * self.share
                ok = (xt.unsqueeze(0) > tf_.unsqueeze(1)) & (xt.unsqueeze(0) <= un.unsqueeze(1)) & (b0 >= pr.unsqueeze(1) - PEPS) & (s0 > 0)
                tick = torch.where((pr < 0.04 - 1e-9) | (pr > 0.96 + 1e-9), torch.full_like(pr, 0.001), torch.full_like(pr, 0.01))
                grp = torch.round((b0 - pr.unsqueeze(1)) / tick.unsqueeze(1)).clamp(0, L1.GROUPS - 1)
                pg = torch.round((plan_p[r] - pr.unsqueeze(1)) / tick.unsqueeze(1)).clamp(0, L1.GROUPS - 1)      # NaN where nothing was taken
                came = torch.zeros(k, x_, dtype=torch.float64, device=dev)
                ninf = torch.full((k, 1), -INF, dtype=torch.float64, device=dev)
                for g in range(L1.GROUPS):
                    mine = ok & (grp == g)
                    if not bool(mine.any()):
                        continue
                    first = torch.where(pg == g, plan_s[r], torch.zeros_like(plan_s[r])).max(dim=1).values
                    seen = torch.where(mine, s0, torch.full_like(s0, -INF)).cummax(dim=1).values
                    before = torch.maximum(torch.cat([ninf, seen[:, :-1]], dim=1), first.unsqueeze(1))
                    came = came + torch.where(mine & (s0 > before + EPS), s0, torch.zeros_like(s0))
                dd = came.cumsum(dim=1)
                del b0, s0, ok, grp, came
            zero = torch.zeros(k, dtype=torch.float64, device=dev)
            total = (a[:, -1] if m_ else zero) + (dd[:, -1] if x_ else zero)
            filled = torch.minimum(lf, total)
            filled = torch.where(lf - filled <= 0.005, lf, filled)
            # the two together, each on its own clock
            s_tr = a + (torch.where((ix >= 0).unsqueeze(0), dd[:, ix.clamp(min=0)], torch.zeros_like(a)) if x_ else 0.0) if m_ else a
            s_x = dd + (torch.where((jx >= 0).unsqueeze(0), a[:, jx.clamp(min=0)], torch.zeros_like(dd)) if m_ else 0.0) if x_ else dd
            wk = torch.full((k, K), INF, dtype=torch.float64, device=dev)
            for j in range(1, K + 1):
                need = (filled * (j - 0.5) / K - 1e-9).unsqueeze(1)
                for clock, reach in ((tt, s_tr), (xt, s_x)):
                    if not reach.shape[1]:
                        continue
                    hit = reach >= need
                    wk[:, j - 1] = torch.minimum(wk[:, j - 1], torch.where(hit.any(dim=1), clock[hit.long().argmax(dim=1)], torch.full_like(lf, INF)))
            got = total > 0
            more[r] = torch.where(got, filled, zero)
            when[r] = torch.where(got.unsqueeze(1), wk, when[r])
        return more, when

    # ------------------------------------------------------------------ the result
    def pay(self, s, q, sel, T, train):
        """live.Wallet.pay for the settings in sel, at their own times T."""
        z = torch.zeros_like(T)
        for ru, rd, c, is_ls in (("LP_ru", "LP_rd", "LP_cr", False), ("LP_lu", "LP_ld", "LP_cl", True)):
            won = torch.where(s["LP_win"], s[ru], s[rd])
            self.change(s, sel & (won > 0), T, won)
            s["L_open"] = s["L_open"] - torch.where(sel, s[c], z)
            self.result(s, sel, won - s[c], is_ls, train)
        for k in ("LP_ru", "LP_rd", "LP_lu", "LP_ld", "LP_cr", "LP_cl"):
            s[k] = torch.where(sel, z, s[k])
        s["LP_t"] = torch.where(sel, torch.full_like(T, INF), s["LP_t"])
        self.cycles(s, q, sel, T)

    def finish(self, s, q):
        left = torch.isfinite(s["LP_t"])
        if bool(left.any()):
            self.pay(s, q, left, s["LP_t"].clone(), self.sw.train_until is None)

    def results(self, g, st, p):
        nw = g["Lc"] + g["L_open"] + g["L_taken"] - g["L_put"]
        split = torch.where(torch.isnan(g["Lnw_split"]), nw, g["Lnw_split"])
        out = {"wallet_balance": g["Lc"] + g["L_open"], "wallet_growth": nw / self.start, "wallet_train_growth": split / self.start,
               "wallet_test_growth": nw / split, "wallet_worst_drop": g["L_mdd"], "wallet_taken": g["L_taken"], "wallet_put": g["L_put"],
               "wallet_fees": g["L_fees"]}
        for a, b in (("w_orders", "wallet_orders"), ("w_reg_n", "wallet_regular_bets"), ("w_reg_miss", "wallet_regular_missed"),
                     ("w_reg_st", "wallet_regular_staked"), ("w_reg_pl", "wallet_regular_result"), ("w_ls_n", "wallet_longshot_bets"),
                     ("w_ls_miss", "wallet_longshot_missed"), ("w_ls_st", "wallet_longshot_staked"), ("w_ls_pl", "wallet_longshot_result"),
                     ("w_sells", "wallet_sells"), ("w_rested", "wallet_sells_rested"), ("w_restf", "wallet_rest_fills"),
                     ("w_blocked", "wallet_sells_refused"), ("w_wd", "wallet_withdrawals"), ("w_blown", "wallet_blown"),
                     ("w_pl_tr", "wallet_train_result"), ("w_pl_te", "wallet_test_result"), ("w_k_out", "wallet_luck_out"),
                     ("w_lvl_out", "wallet_levels_out")):
            out[b] = st[a]
        return out
