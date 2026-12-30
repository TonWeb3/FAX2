"""The whole bot's paper book for many settings at once: the sweep's walk.

whole.py follows one setting's book through a window moment by moment. This file does the same for thousands of
settings together, and must end with the same bets and the same dollars: gpu_check.py holds it to whole.py.

How. The regular bet's first moment comes from the sweep's fast search (gpu.py), as before. Everything else lives in
a few small sets of cells: the passes (one a second), the look window's moments (the last minute), the final seconds.
For those, each rule is one comparison of every setting against every cell. A window is then walked event by event,
all settings at once: at each turn every setting's next event is found (its next regular bet, flip, exit, long shot,
maker fill, or the result of the window before), the earliest is taken, the books are moved, and the turn repeats
until no setting has an event left. A bet the halt or the day stop refuses is tried again when that could change.

State is one number per setting (cash, the halt's and the day stop's memory, the open bets), kept from window to
window and day to day. Read whole.py first: the names here are its names.

The live side (1.5): with a wallet on, the walk carries gpu_live.py's WalletWalk (self.lw). A bet's order is sent
where the bet is opened (_execute), a sale's where the bet is sold (_sell), and two events are the wallet's own: lpay
(a window's winnings arrive) and flt (a long shot's order is answered, so its slot is free again)."""
import math

import os

import numpy as np

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")    # as in gpu.py: before PyTorch loads

try:
    import torch
except ImportError:                                    # pragma: no cover
    torch = None

import fast_features as F
import fast_rules as P
import fast_gpu_book as W1

INF = float("inf")
EPS = 1e-9
MAX_TURNS = 1000
SLOTS = 6                                              # open bets a window can hold: the regular one and up to five long shots


def r4(t):
    """A price as the plain port holds it: an 8-byte number of 4 decimals. A sweep on 4-byte numbers reads 0.30 as
    0.30000001; wherever a price meets dollars, or a limit kept as an 8-byte number, it goes through here first."""
    return torch.round(t.double() * 1e4) / 1e4


class Walk:
    def __init__(self, sw):
        self.sw, self.dev = sw, sw.dev
        S, dev = sw.S, sw.dev
        self.p = {k: torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=dev) for k, v in sw.grid.items()}
        z = lambda fill=0.0: torch.full((S,), float(fill), dtype=torch.float64, device=dev)
        b = lambda: torch.zeros(S, dtype=torch.bool, device=dev)
        zs = lambda fill=0.0: torch.full((S, SLOTS), float(fill), dtype=torch.float64, device=dev)
        self.g = {"cash": self.p["start_usd"].clone(), "hd_day": z(float("nan")), "hd_daily": z(), "hd_peak": z(float("nan")), "hd_losses": z(),
                  "hd_cool": z(), "hd_dd": b(), "ds_start": z(float("nan")), "ds_high": z(float("nan")), "ds_next": z(float("nan")),
                  "ds_until": z(float("nan")), "ds_results": z(), "ds_stopped": b(),
                  "P_amt": zs(), "P_sh": zs(), "P_up": torch.zeros(S, SLOTS, dtype=torch.bool, device=dev), "P_t": zs(INF),
                  "P_ls": torch.zeros(S, SLOTS, dtype=torch.bool, device=dev), "P_win": b(), "P_end": z(float("nan")),
                  "taken": z(), "put": z(), "nw_top": self.p["start_usd"].clone(), "mdd": z(), "nw_split": z(float("nan"))}
        self.stats = {k: z() for k in ("reg_n", "reg_w", "reg_st", "reg_pl", "ls_n", "ls_w", "ls_st", "ls_pl", "flips", "flip_pl", "exits",
                                       "exit_pl", "ds_stops", "halt_trips", "withdrawals", "blown", "turns_out", "slots_out",
                                       "n_tr", "n_te", "pl_tr", "pl_te")}
        self.rows = []                                 # closed bets of the settings in sw.collect
        self.slug_of = {}                              # a window's start -> its market's name (a bet is paid a window, or a day, later)
        self.day0 = None
        self.lw = None                                 # the wallet: the whole bot's live side (gpu_live.py), when any setting keeps one
        if getattr(sw, "wallet", False) and S and float(np.max(sw.grid["wallet_on"])) > 0:
            from fast_gpu_live import WalletWalk
            self.lw = WalletWalk(self)

    # ------------------------------------------------------------------ a day's cells, once for every lot of settings
    def day(self, f, shared=None):
        """Lay a day's cells out for the walk. `shared`: arrays the sweep already holds on the device (the same names),
        used as they are instead of being copied a second time."""
        sw, dev, dt = self.sw, self.dev, self.sw.dt
        shared = shared or {}
        L = float(sw.tf * 60)
        off, loff = np.asarray(f["off"], dtype=np.int64), np.asarray(f["loff"], dtype=np.int64)
        tsec = np.asarray(f["tsec"], dtype=np.float64)
        p = sw.grid
        look = float(np.max(np.where(p["ls_anytime"] > 0, 9000.0, p["ls_look_s"]))) if len(p["ls_look_s"]) else 60.0
        look = max(look, W1.CTX_GONE_S + 1.5)
        W = len(off) - 1
        k0 = np.array([off[w] + int(np.searchsorted(tsec[off[w]:off[w + 1]], L - look, side="left")) for w in range(W)], dtype=np.int64)
        g = lambda k, d=dt: torch.as_tensor(np.asarray(f[k]), dtype=d, device=dev)
        self.d = {"off": off, "loff": loff, "k0": k0, "L": L, "W": W,
                  "tl": g("l_tsec", torch.float64), "te": shared["te"] if "te" in shared else g("tsec", torch.float64),
                  "starts": np.asarray(f["starts"], dtype=np.float64), "wake": np.asarray(f["wake"], dtype=np.float64),
                  "strike": np.asarray(f["strike"], dtype=np.float64), "ready": np.asarray(f["ready"], dtype=np.float64),
                  "win": np.asarray(f["win_bot"], dtype=np.int64), "slugs": f["slugs"],
                  "day": {k: np.asarray(f[k], dtype=np.float64) for k in ("sat", "sfb", "book_at") if k in f},      # (2.2) plain.book_moment's numbers
                  "guard": float(f["meta"].get("opts", {}).get("end_guard_s", W1.FINAL_S)) if isinstance(f.get("meta"), dict) else W1.FINAL_S}
        if not hasattr(self, "book_at"):
            self.book_at = {}                          # window end -> when the bot books that window (the layout's book_at)
            self.unwalked = {}                         # (2.4) the windows not walked: start -> (sat, sfb, every pass)
        P.unwalked(f, self.unwalked)                   # ... the window before each is booked at one of ITS passes (plain.unwalked)
        if "book_at" in f:
            for wj in range(W):
                self.book_at[float(f["starts"][wj]) + L] = float(f["book_at"][wj])
        self.names = [k for k in F.PER_CELL if k != "tsec"]                    # every laid-out input: one you add comes along
        for k in self.names:
            self.d[k] = shared[k] if k in shared else g(k)
        # (2.4) what each setting's book-wake window is held against, per moment (gpu.wake_left)
        from fast_gpu import wake_left
        te_ = self.d["te"]
        self.d["wleft"] = wake_left(torch.as_tensor(np.asarray(f["src"]), device=dev) if "src" in f else None,
                                    (L - te_).to(dt), bool((f["meta"].get("opts") or {}).get("wake_book")) if isinstance(f.get("meta"), dict) else False)
        self.names = self.names + ["wleft"]
        for k in F.PER_LOOP:
            if k != "l_tsec":
                self.d[k] = g(k)
        tl = np.asarray(f["l_tsec"], dtype=np.float64)
        gone = np.full(W, L)
        for w in range(W):
            x = tl[loff[w]:loff[w + 1]]
            x = x[(L - x) <= W1.CTX_GONE_S]
            if len(x):
                gone[w] = x[0]
        self.d["gone"] = gone
        self.d["most"] = int(max(1, np.max(np.diff(loff)) if W else 1, np.max(off[1:] - k0) if W else 1))    # the widest table of cells
        self.d["most_e"] = int(max(1, np.max(np.diff(off)) if W else 1))                                     # the most moments a window has
        for w in range(W):
            self.slug_of[float(self.d["starts"][w])] = str(f["slugs"][w])
        if self.day0 is None and W:
            self.day0 = float(self.d["starts"][0])
        if self.lw is not None:
            self.lw.day(f)
        return gone

    # ------------------------------------------------------------------ the cells' numbers for one lot (as gpu.py's A)
    def _A(self, C, sx, mo, L):
        sig = C["sig"] * sx
        left = (L - C["tsec"]).to(C["x"].dtype)
        p_up = 0.5 * torch.erfc(-(C["x"] / (sig * left.clamp(min=0.5).sqrt())) / math.sqrt(2.0))
        ev_u, ev_d = p_up - C["ask_u"], (1.0 - p_up) - C["ask_d"]
        ok = torch.isfinite(C["x"]) & (C["sig"] > 0) & torch.isfinite(C["ask_u"]) & torch.isfinite(C["ask_d"]) & torch.isfinite(C["imp"])
        if mo > 0:
            uo, do = C["ask_u"] <= mo, C["ask_d"] <= mo
            up = (uo & ~do) | (~(do & ~uo) & (ev_u >= ev_d))
            ok = ok & (uo | do)
        else:
            up = ev_u >= ev_d
        A = {"up": up, "p_up": p_up, "p": torch.where(up, p_up, 1.0 - p_up), "ev": torch.where(up, ev_u, ev_d),
             "price": torch.where(up, C["ask_u"], C["ask_d"]), "left": left, "tsec": C["tsec"].to(C["x"].dtype),
             "imp": torch.where(up, C["imp"], -C["imp"]), "spot": C["spot"], "vm": C["spot"] * sig * math.sqrt(8.0),
             "streak": torch.where(up, C["hag"], C["har"]), "rsi": C["rsi"], "ok": ok}
        A["liq_usd"] = torch.where(up, C["liq_u"], C["liq_d"]) * A["price"]
        if "wleft" in C:
            A["wleft"] = C["wleft"]
        from fast_gpu import more_numbers
        more_numbers(A, lambda k: C[k], up)
        return A

    def _enter(self, A, sl, thin=False):
        """[settings, cells]: the regular decision says ENTER (every rule but the thin book unless thin)."""
        from fast_gpu import TESTS, passes
        n = len(sl)
        ok = A["ok"].unsqueeze(0).expand(n, -1).clone()
        for name, _, _ in TESTS:
            if name == "min_liq_usd" and not thin:
                continue
            if name == "_wake_s" and "wleft" in A:     # (2.4) each setting's own book-wake window
                ok &= passes(name, A, self.sw.P[name][sl].view(n, 1))
            if name.startswith("_"):
                continue
            ok &= passes(name, A, self.sw.P[name][sl].view(n, 1))
        return ok

    @staticmethod
    def _first(mask, times, lo):
        """mask [n, m], times [m] rising, lo [n] -> (index [n], time [n], INF where there is none at or after lo)."""
        n, m = mask.shape
        if m == 0:
            z = torch.zeros(n, dtype=torch.long, device=mask.device)
            return z, torch.full((n,), INF, dtype=torch.float64, device=mask.device)
        j0 = torch.searchsorted(times, lo.clamp(min=-1e18))
        mm = mask & (torch.arange(m, device=mask.device).unsqueeze(0) >= j0.unsqueeze(1))
        idx = mm.to(torch.uint8).argmax(dim=1)
        return idx, torch.where(mm.any(dim=1), times[idx], torch.full((n,), INF, dtype=torch.float64, device=mask.device))

    # ------------------------------------------------------------------ the halt and the day stop, for a mask of settings
    def _halt_check(self, s, q, sel, T, open_usd):
        """whole.Halt.check for the settings in sel -> refused [n]."""
        on = q["halt_on"] > 0
        day = torch.floor(T / 86400.0)
        m = sel & on
        roll = m & (day != s["hd_day"])
        s["hd_day"] = torch.where(roll, day, s["hd_day"])
        s["hd_daily"] = torch.where(roll, torch.zeros_like(T), s["hd_daily"])
        cash = s["cash"]
        up = m & (cash > 0) & (torch.isnan(s["hd_peak"]) | (cash > s["hd_peak"]))
        s["hd_peak"] = torch.where(up, cash, s["hd_peak"])
        r = m & (q["halt_daily_loss_usd"] > 0) & (s["hd_daily"] <= -q["halt_daily_loss_usd"])
        r2 = m & ~r & s["hd_dd"]
        ddp = ((s["hd_peak"] - cash) / s["hd_peak"] * 100.0).clamp(min=0.0)
        trip = m & ~r & ~r2 & (q["halt_drawdown_pct"] > 0) & (s["hd_peak"] > 0) & (ddp >= q["halt_drawdown_pct"].clamp(max=100.0))
        s["hd_dd"] = s["hd_dd"] | trip
        self._stat("halt_trips", s, trip)
        r = r | r2 | trip
        r = r | (m & ~r & (s["hd_cool"] > T))
        return r | (m & ~r & (q["halt_max_open_usd"] > 0) & (open_usd >= q["halt_max_open_usd"]))

    def _halt_record(self, s, q, sel, pnl, T):
        day = torch.floor(T / 86400.0)
        roll = sel & (day != s["hd_day"])
        s["hd_day"] = torch.where(roll, day, s["hd_day"])
        s["hd_daily"] = torch.where(roll, torch.zeros_like(T), s["hd_daily"])
        s["hd_daily"] = torch.where(sel, s["hd_daily"] + pnl, s["hd_daily"])
        cash = s["cash"]
        up = sel & (cash > 0) & (torch.isnan(s["hd_peak"]) | (cash > s["hd_peak"]))
        s["hd_peak"] = torch.where(up, cash, s["hd_peak"])
        s["hd_losses"] = torch.where(sel & (pnl < 0), s["hd_losses"] + 1.0, torch.where(sel & (pnl > 0), torch.zeros_like(pnl), s["hd_losses"]))
        m = sel & (q["halt_on"] > 0)
        t1 = m & (q["halt_daily_loss_usd"] > 0) & (s["hd_daily"] <= -q["halt_daily_loss_usd"])
        in2 = m & ~t1 & (q["halt_drawdown_pct"] > 0) & (s["hd_peak"] > 0)
        ddp = ((s["hd_peak"] - cash) / s["hd_peak"] * 100.0).clamp(min=0.0)
        t2 = in2 & (ddp >= q["halt_drawdown_pct"].clamp(max=100.0))
        s["hd_dd"] = s["hd_dd"] | t2
        t3 = m & ~t1 & ~in2 & (q["halt_streak"] >= 1) & (s["hd_losses"] >= torch.floor(q["halt_streak"]))
        s["hd_cool"] = torch.where(t3, T + torch.floor(q["halt_cooldown_min"]).clamp(min=1.0) * 60.0, s["hd_cool"])
        self._stat("halt_trips", s, t1 | t2 | t3)

    def _ds_turn(self, s, q, sel, T, eq, take):
        """whole.DayStop._turn for the settings in sel that are due (then the start is taken from eq when take)."""
        nan = torch.full_like(T, float("nan"))
        shift = (q["ds_day_start_h"] - q["ds_utc_offset_h"]) * 3600.0
        due_day = sel & (torch.isnan(s["ds_next"]) | (T >= s["ds_next"]))
        due_hr = sel & ~due_day & ~torch.isnan(s["ds_until"]) & (T >= s["ds_until"])
        s["ds_next"] = torch.where(due_day, (torch.floor((T - shift) / 86400.0) + 1.0) * 86400.0 + shift, s["ds_next"])
        both = due_day | due_hr
        s["ds_stopped"] = torch.where(due_day, s["ds_stopped"] & (torch.round(q["ds_carry"]) == 2), s["ds_stopped"] & ~due_hr)
        for k in ("ds_start", "ds_high", "ds_until"):
            s[k] = torch.where(both, nan, s[k])
        s["ds_results"] = torch.where(both, torch.zeros_like(T), s["ds_results"])
        if take:
            self._ds_take(s, both, eq)

    @staticmethod
    def _ds_take(s, sel, eq):
        m = sel & torch.isnan(s["ds_start"]) & (eq - s["ds_results"] > 0)
        s["ds_start"] = torch.where(m, eq - s["ds_results"], s["ds_start"])
        s["ds_high"] = torch.where(m, torch.maximum(s["ds_start"], eq), s["ds_high"])

    def _ds_result(self, s, q, sel, pnl, T, eq):
        self._ds_turn(s, q, sel, T, eq, False)
        s["ds_results"] = torch.where(sel, s["ds_results"] + pnl, s["ds_results"])
        self._ds_take(s, sel, eq)
        has = sel & ~torch.isnan(s["ds_start"])
        s["ds_high"] = torch.where(has, torch.maximum(s["ds_high"], s["ds_start"] + s["ds_results"]), s["ds_high"])
        # _judge
        on = sel & (q["day_stop_on"] > 0) & (s["ds_start"] > 0)
        lvl = q["ds_level_pct"]
        down = torch.where(q["ds_measure"] > 0, s["ds_start"] + s["ds_results"] <= s["ds_high"] * (1.0 - lvl / 100.0),
                           s["ds_results"] <= -lvl / 100.0 * s["ds_start"]) & (lvl > 0)
        up = (q["ds_up_pct"] > 0) & (s["ds_results"] >= q["ds_up_pct"] / 100.0 * s["ds_start"])
        stop = on & (down | up) & (q["ds_act"] > 0) & ~s["ds_stopped"]
        s["ds_stopped"] = s["ds_stopped"] | stop
        s["ds_until"] = torch.where(stop, torch.where(torch.round(q["ds_carry"]) == 1, T + q["ds_carry_hours"] * 3600.0,
                                                      torch.full_like(T, float("nan"))), s["ds_until"])
        self._stat("ds_stops", s, stop)

    def _ds_held(self, s, q, sel, T, eq):
        held = sel & (q["day_stop_on"] > 0) & (q["ds_act"] > 0) & s["ds_stopped"]
        self._ds_turn(s, q, held, T, eq, True)
        return sel & (q["day_stop_on"] > 0) & (q["ds_act"] > 0) & s["ds_stopped"]

    def _stat(self, name, s, mask, amount=None):
        s["_st"][name] = s["_st"][name] + (mask.double() if amount is None else torch.where(mask, amount, torch.zeros_like(amount)))

    # ------------------------------------------------------------------ the money
    @staticmethod
    def _open(s):
        return s["O_amt"].sum(dim=1) + s["P_amt"].sum(dim=1)

    def _closed(self, s, q, sel, pnl, T, is_ls, how, amount, w, slug=None, extra=None):
        """whole.Book._closed: the day stop hears, then the halt; the counts."""
        self._ds_result(s, q, sel, pnl, T, s["cash"] + self._open(s))
        self._halt_record(s, q, sel, pnl, T)
        reg, ls = sel & ~is_ls, sel & is_ls
        for nm, m in (("reg", reg), ("ls", ls)):
            self._stat(nm + "_n", s, m)
            self._stat(nm + "_w", s, m & (pnl > 0))
            self._stat(nm + "_st", s, m, amount)
            self._stat(nm + "_pl", s, m, pnl)
        if how == "flip":
            self._stat("flips", s, sel)
            self._stat("flip_pl", s, sel, pnl)
        elif how == "exit":
            self._stat("exits", s, sel)
            self._stat("exit_pl", s, sel, pnl)
        tr = s["_train"]
        self._stat("n_tr" if tr else "n_te", s, sel)
        self._stat("pl_tr" if tr else "pl_te", s, sel, pnl)
        if extra is not None and s["_col"] is not None and bool((sel & s["_col"]).any()):
            for j in torch.nonzero(sel & s["_col"]).squeeze(1).tolist():
                self.rows.append(dict(extra(j), setting=int(s["_ids"][j]), exit=how if how != "exit" else extra(j).get("exit", "exit"),
                                      exit_t=float(T[j]), pnl=float(pnl[j])))

    def _cycles(self, s, q, sel):
        eq, start = s["cash"] + self._open(s), q["start_usd"]
        cyc = sel & (q["peak_x"] > 0)
        top = cyc & (eq >= start * q["peak_x"])
        take = torch.where(top, torch.minimum(eq - start, s["cash"]).clamp(min=0.0), torch.zeros_like(eq))
        low = cyc & ~top & (eq < start * q["floor_x"])
        put = torch.where(low, start - eq, torch.zeros_like(eq))
        s["cash"] = s["cash"] - take + put
        s["taken"], s["put"] = s["taken"] + take, s["put"] + put
        self._stat("withdrawals", s, top & (take > 0))
        self._stat("blown", s, low)
        nw = s["cash"] + self._open(s) + s["taken"] - s["put"]
        s["nw_top"] = torch.where(sel, torch.maximum(s["nw_top"], nw), s["nw_top"])
        s["mdd"] = torch.where(sel, torch.maximum(s["mdd"], 1.0 - nw / s["nw_top"]), s["mdd"])

    def _settle(self, s, q, sel, T, w_slug=None):
        """whole.Book._settle: the window before is decided; its bets are paid in the order they were opened."""
        order = torch.argsort(s["P_t"], dim=1, stable=True)     # two bets opened at one instant: the lower slot first, on any device
        ar = torch.arange(len(sel), device=self.dev)
        for k in range(SLOTS):
            j = order[:, k]
            m = sel & torch.isfinite(s["P_t"][ar, j])
            if not bool(m.any()):
                break
            amt, sh, up, ls, t_in = s["P_amt"][ar, j], s["P_sh"][ar, j], s["P_up"][ar, j], s["P_ls"][ar, j], s["P_t"][ar, j]
            won = m & (up == s["P_win"])
            s["cash"] = torch.where(won, s["cash"] + sh, s["cash"])
            pnl = torch.where(won, sh - amt, -amt)
            mm = m.unsqueeze(1) & (torch.arange(SLOTS, device=self.dev).unsqueeze(0) == j.unsqueeze(1))
            s["P_amt"] = torch.where(mm, torch.zeros_like(s["P_amt"]), s["P_amt"])
            s["P_t"] = torch.where(mm, torch.full_like(s["P_t"], INF), s["P_t"])
            px, why, slug, ent = s["P_px"][ar, j], s["P_why"][ar, j], s["_pslug"], s["P_start"]
            self._closed(s, q, m, pnl, T, ls, "settled", amt, None,
                         extra=lambda r, px=px, why=why, up=up, amt=amt, sh=sh, t_in=t_in, ls=ls: {
                             "slug": self.slug_of.get(float(ent[r]), slug), "start": float(ent[r]), "kind": "longshot" if bool(ls[r]) else "regular", "why": int(why[r]),
                             "up": bool(up[r]), "entry_t": float(t_in[r]), "price": float(px[r]), "amount": float(amt[r]), "shares": float(sh[r])})
        self._cycles(s, q, sel)

    def _stake(self, s, q, pct):
        bal = s["cash"].clamp(min=0.0)
        pct = torch.where(pct > 0, pct, q["stake_pct"])
        return torch.where(bal >= 1.0, torch.minimum(pct / 100.0 * bal, bal).clamp(min=1.0), torch.zeros_like(bal))

    def _execute(self, s, q, sel, T, t, up, price, liq_usd, is_ls, why, L, t_live=None):
        """whole.Book._execute for the settings in sel -> (entered [n], refused by a gate [n]). t_live: when each one's
        live copy leaves, if not at the bet's own moment (after a flip: when the sell was answered)."""
        open_usd = self._open(s)
        gate = self._halt_check(s, q, sel, T, open_usd)
        go = sel & ~gate
        left = L - t
        cheap = go & ~is_ls & s["_engine"] & (price > 0) & (price <= q["le_max_price"] + 1e-9)
        drop = cheap & ((left <= q["le_min_s"]) | ((q["ls_anytime"] <= 0) & (q["ls_look_s"] > 0) & (left > q["ls_look_s"])))
        go = go & ~drop
        eng = cheap & go
        is_ls = is_ls | eng
        flip_entry = why == 3
        held = self._ds_held(s, q, go, T, s["cash"] + open_usd)
        hold = held & torch.where(is_ls, q["ds_longshots"] > 0, (q["ds_entries"] > 0) & (~flip_entry | (torch.round(q["ds_flips"]) != 2)))
        gate = gate | hold
        go = go & ~hold
        only, req, one = q["ls_only_without"] > 0, q["ls_require_regular"] > 0, q["ls_one_at_a_time"] > 0
        ls_ok = ~(only & s["any_reg"]) & ~(~only & req & ~s["any_reg"]) & torch.where(one, (s["n_ls"] == 0) & ~s["ls_entered"],
                                                                                    s["n_lsx"] < torch.floor(q["ls_max_per_window"]))
        go = go & torch.where(is_ls, ls_ok, ~s["reg_on"]) & (price > 0)
        amount = torch.where(is_ls, self._stake(s, q, torch.where(eng, q["le_stake_pct"], q["ls_stake_pct"])), q["stake_pct"] / 100.0 * s["cash"])
        has_liq = torch.isfinite(liq_usd)
        thin = go & has_liq & (liq_usd < torch.where(is_ls, q["ls_min_liq_usd"], q["min_liq_usd"]))
        go = go & ~thin & (amount > 0)
        amount = torch.where(has_liq, torch.minimum(amount, liq_usd), amount)
        amount = torch.where((s["cash"] > 0) & (s["cash"] < amount), s["cash"], amount)
        poor = go & ((s["cash"] < amount) | (amount <= 0))
        gate = gate | poor
        go = go & ~poor
        slot = torch.where(is_ls, 1 + s["n_ls"].long(), torch.zeros_like(s["n_ls"].long()))
        over = go & (slot >= SLOTS)
        self._stat("slots_out", s, over)
        go = go & ~over
        s["cash"] = torch.where(go, s["cash"] - amount, s["cash"])
        mm = go.unsqueeze(1) & (torch.arange(SLOTS, device=self.dev).unsqueeze(0) == slot.clamp(max=SLOTS - 1).unsqueeze(1))
        sh = amount / price.clamp(min=1e-12)
        for k, val in (("O_amt", amount), ("O_sh", sh), ("O_t", T), ("O_px", price), ("O_why", torch.where(eng, torch.full_like(why, 5), why).double())):
            s[k] = torch.where(mm, val.unsqueeze(1).expand(-1, SLOTS), s[k])
        s["O_up"] = torch.where(mm, up.unsqueeze(1).expand(-1, SLOTS), s["O_up"])
        s["O_ls"] = torch.where(mm, is_ls.unsqueeze(1).expand(-1, SLOTS), s["O_ls"])
        reg, ls = go & ~is_ls, go & is_ls
        s["reg_on"] = s["reg_on"] | reg
        s["reg_up"] = torch.where(reg, up, s["reg_up"])
        s["reg_udl"] = torch.where(reg, why == 4, s["reg_udl"])
        s["any_reg"] = s["any_reg"] | reg
        s["has_u"], s["has_d"] = s["has_u"] | (reg & up), s["has_d"] | (reg & ~up)
        s["t_reg"] = torch.where(reg, t, s["t_reg"])
        s["n_ls"] = s["n_ls"] + ls.double()
        s["n_lsx"] = s["n_lsx"] + ls.double()
        s["ls_entered"] = s["ls_entered"] | (ls & one)
        if self.lw is not None and bool(go.any()):     # the live copy (whole.Book._execute -> live.Wallet.entry)
            self.lw.entry(s, q, s["_D"], s["_w"], go, eng, is_ls, t if t_live is None else t_live, up, price, liq_usd, mm)
        return go, gate

    def _sell(self, s, q, sel, T, px, how):
        """-> when each one's paper side goes on (window seconds): at once, or with a wallet when its live sell is answered."""
        t_on = T - s["_t0"]
        if self.lw is not None:
            t_on = self.lw.sell(s, q, s["_w"], sel, t_on, px, self.d["L"])
        sh, amt = s["O_sh"][:, 0], s["O_amt"][:, 0]
        s["cash"] = torch.where(sel, s["cash"] + sh * px, s["cash"])
        pnl = sh * px - amt
        t_in, epx, upv, why, slug, st0 = s["O_t"][:, 0].clone(), s["O_px"][:, 0].clone(), s["O_up"][:, 0].clone(), s["O_why"][:, 0].clone(), s["_slug"], s["_t0"]
        amt0, sh0 = amt.clone(), sh.clone()
        z = torch.zeros_like(amt)
        s["O_amt"][:, 0] = torch.where(sel, z, amt)
        s["O_t"][:, 0] = torch.where(sel, torch.full_like(z, INF), s["O_t"][:, 0])
        s["reg_on"] = s["reg_on"] & ~sel
        self._closed(s, q, sel, pnl, T, torch.zeros_like(sel), "flip" if how == "flip" else "exit", amt0, None,
                     extra=lambda r: {"slug": slug, "start": st0, "kind": "regular", "why": int(why[r]), "up": bool(upv[r]), "entry_t": float(t_in[r]),
                                      "price": float(epx[r]), "amount": float(amt0[r]), "shares": float(sh0[r]), "exit_price": float(px[r]),
                                      "exit": how})
        self._cycles(s, q, sel)
        return t_on

    # ------------------------------------------------------------------ one lot of settings through a day
    def chunk(self, ids, sl, has, kf, A, sx, mo, D):
        d, dev, sw = self.d, self.dev, self.sw
        dt, L, W = sw.dt, d["L"], d["W"]
        n = len(ids)
        q = {k: v[sl] for k, v in self.p.items()}
        s = {k: v[sl].clone() for k, v in self.g.items()}
        s["_st"] = {k: torch.zeros(n, dtype=torch.float64, device=dev) for k in self.stats}
        s["_ids"] = ids
        s["_col"] = None if sw.collect is None else torch.as_tensor(np.isin(ids, sw.collect), device=dev)
        s["_pslug"] = getattr(self, "_last_slug", {}).get("slug", "")
        for k, fill in (("P_px", 0.0), ("P_why", 0.0)):
            s[k] = self.g2(k, fill)[sl].clone()
        s["P_start"] = self.g2("P_start", float("nan"), one=True)[sl].clone()
        s["_engine"] = engine = (q["ls_mode"] > 0) & (q["ls_engine"] > 0)
        lw = self.lw
        s["_D"] = D
        if lw is not None:
            q.update(_won=lw.won[sl], _poll=lw.poll[sl], _every=lw.read_every[sl], _phase=lw.phase[sl], _wstart=lw.start[sl])
        ud = q["underdog_on"] > 0
        aggressive = q["ls_mode"] > 0
        own_slot = q["ls_only_without"] <= 0
        sniper_on, maker_on = q["ls_sniper"] > 0, (q["ls_maker"] > 0) & (q["mk_price"] > 0)
        look = torch.where(q["ls_anytime"] > 0, torch.full_like(q["ls_look_s"], 9000.0), q["ls_look_s"])
        tR_all = D["tsec"][kf]                         # [n, W] the fast search's regular bet
        upR_all, pxR_all = A["up"][kf], r4(A["price"][kf])
        liqR_all = torch.where(upR_all, self.d["liq_u"][kf], self.d["liq_d"][kf]).double() * pxR_all
        has = has & (q["event_entries"] > 0).unsqueeze(1) & ~ud.unsqueeze(1)
        fz = lambda fill=0.0: torch.full((n,), float(fill), dtype=torch.float64, device=dev)
        bz = lambda: torch.zeros(n, dtype=torch.bool, device=dev)
        ar = torch.arange(n, device=dev)
        any_flip, any_ud = bool((q["flip_on"] > 0).any()), bool(ud.any())
        any_ls = bool((sniper_on | maker_on).any())
        any_fin = bool((engine & (q["le_min_s"] < W1.FINAL_S)).any())
        any_cheap = bool((engine & (q["min_entry_price"] <= q["le_max_price"] + 1e-9)).any()) or (any_ud and bool(engine.any()))
        any_dd = bool(((q["halt_on"] > 0) & (q["halt_drawdown_pct"] > 0)).any())
        any_maker = bool(maker_on.any())
        need_p = any_maker or bool((~aggressive & sniper_on).any()) or bool(((q["ls_min_chance"] > 0) | (q["ls_min_multiple"] > 0)
                                                                              | (q["ls_ask_max"] >= 0.5)).any())
        for w in range(W):
            t0 = float(d["starts"][w])
            lo_e, hi_e, lo_l, hi_l, k0 = int(d["off"][w]), int(d["off"][w + 1]), int(d["loff"][w]), int(d["loff"][w + 1]), int(d["k0"][w])
            T0 = fz(t0)
            # this window's own open bets start empty (the last window's went into P_... when it ended)
            for k, v in (("O_amt", 0.0), ("O_sh", 0.0), ("O_t", INF), ("O_px", 0.0), ("O_why", 0.0)):
                s[k] = torch.full((n, SLOTS), v, dtype=torch.float64, device=dev)
            s["O_up"], s["O_ls"] = torch.zeros(n, SLOTS, dtype=torch.bool, device=dev), torch.zeros(n, SLOTS, dtype=torch.bool, device=dev)
            for k in ("reg_on", "reg_up", "reg_udl", "any_reg", "has_u", "has_d", "ls_entered", "locked"):
                s[k] = bz()
            s["n_ls"], s["n_lsx"], s["mk_fills"], s["t_reg"] = fz(), fz(), fz(), fz(-INF)
            # a hole in the data (windows or days missing): the last window walked was decided long ago, and is paid as of then
            gap = torch.isfinite(s["P_t"]).any(dim=1) & (s["P_end"] < t0 - 1e-6)
            if bool(gap.any()):
                p_end = float(s["P_end"][gap][0])
                at = self.book_at.get(p_end, INF)      # (2.2) the window after it has no strike and was not walked: the bot's own moment
                paid_at = at if at < t0 else p_end + W1.SETTLE_S
                s["_train"] = sw.train_until is None or paid_at < sw.train_until
                if not s["_train"]:                    # the held-back part began in the hole: what the book was worth before these are paid
                    nw = s["cash"] + self._open(s) + s["taken"] - s["put"]
                    s["nw_split"] = torch.where(torch.isnan(s["nw_split"]), nw, s["nw_split"])
                paid = s["P_end"] + (paid_at - p_end)
                # (2.4) ... and with each setting's own wait (settle_wait_s), at one of that window's own passes
                if p_end in self.unwalked:
                    mine = P.book_moment_unwalked(self.unwalked, p_end, q["settle_wait_s"].detach().cpu().numpy())
                    mine = torch.as_tensor(np.asarray(mine, dtype=np.float64), dtype=torch.float64, device=dev)
                    paid = torch.where(torch.isfinite(mine) & (mine < t0), mine, paid)
                self._settle(s, q, gap, paid)
            if hi_e <= lo_e or int(d["win"][w]) < 0 or not np.isfinite(d["strike"][w]):
                continue
            s["_train"] = bool(D["train_list"][w])
            if not s["_train"]:
                nw = s["cash"] + self._open(s) + s["taken"] - s["put"]
                s["nw_split"] = torch.where(torch.isnan(s["nw_split"]), nw, s["nw_split"])
            s["_slug"], s["_t0"], s["_w"] = str(d["slugs"][w]), t0, w
            if lw is not None:                         # the wallet's window: what was due between windows is paid first
                lw.window(s, q, w, t0, sw.train_until)
                if not s["_train"]:
                    lw.mark(s)
            win_up = int(d["win"][w]) == 1
            strike, wake, gone, guard = float(d["strike"][w]), float(d["wake"][w]), float(d["gone"][w]), d["guard"]
            # --- the passes
            tl = d["tl"][lo_l:hi_l]
            CL = {k[2:]: d[k][lo_l:hi_l] for k in d if isinstance(k, str) and k.startswith("l_")}
            CL["tsec"] = tl
            AL = self._A(CL, sx, mo, L)
            AL["ok"] = AL["ok"] & (tl >= wake - 1e-9)
            enterL = self._enter(AL, sl)
            upL = AL["up"].unsqueeze(0).expand(n, -1)
            if any_ud:
                eu, uu = self._underdog(CL, AL, q, L, strike, wake)
                enterL, upL = torch.where(ud.unsqueeze(1), eu, enterL), torch.where(ud.unsqueeze(1), uu, upL)
            askL = lambda u, j: r4(torch.where(u, CL["ask_u"][j], CL["ask_d"][j]))
            bidL = lambda u, j: r4(torch.where(u, CL["bid_u"][j], CL["bid_d"][j]))

            def outL(u, j):                            # the best bid, or the price the bot has for the side when there is none
                b_ = bidL(u, j)
                return torch.where(torch.isfinite(b_) & (b_ > 0), b_, askL(u, j))
            leftL = (L - tl)
            flipL = None
            if any_flip:
                pL = torch.where(upL, AL["p_up"].unsqueeze(0), 1.0 - AL["p_up"].unsqueeze(0))
                flipL = (enterL & (pL >= q["flip_conviction"].unsqueeze(1).to(pL.dtype))
                         & ((leftL / 60.0).unsqueeze(0) >= torch.minimum(q["flip_min_left_min"], torch.full_like(q["flip_min_left_min"], sw.tf * 0.6)).unsqueeze(1))
                         & (q["flip_on"] > 0).unsqueeze(1))
                del pL
            # --- the look window's moments
            tK = d["te"][k0:hi_e]
            mK = hi_e - k0
            CK = {k: d[k][k0:hi_e] for k in self.names}
            CK["tsec"] = tK
            leftK = L - tK
            readyK = tK >= float(d["ready"][w]) - 1e-9
            inlook = ((leftK.unsqueeze(0) >= q["ls_cutoff_s"].unsqueeze(1)) & (leftK.unsqueeze(0) <= look.unsqueeze(1)) & readyK.unsqueeze(0)) if mK else None
            snpU = snpD = prefU = sfE = sfU = finE = finU = chE = mkU = mkD = pxU = pxD = None
            if mK and (any_ls or any_fin or any_cheap):
                AK = self._A(CK, sx, mo, L)
            if mK and any_ls:
                p_ls = self._ls_chance(CK, q, sx, strike, L) if need_p else None          # [n, mK] or None
                au, ad = CK["ask_u"].unsqueeze(0), CK["ask_d"].unsqueeze(0)
                qd = lambda k: q[k].unsqueeze(1).to(dt)

                def band(ask, p):
                    ok = (ask > 0) & (ask >= qd("ls_ask_min")) & (ask <= qd("ls_ask_max")) & (ask <= qd("ls_max_price"))
                    if p is not None:
                        ok = ok & ~((qd("ls_min_chance") > 0) & (p < qd("ls_min_chance"))) & ~((qd("ls_min_multiple") > 0) & (p / ask < qd("ls_min_multiple")))
                    return ok
                snpU = band(au, p_ls) & inlook
                snpD = band(ad, None if p_ls is None else 1.0 - p_ls) & inlook
                prefU = torch.ones(n, mK, dtype=torch.bool, device=dev) if p_ls is None else ~((1.0 - p_ls) / ad > p_ls / au)
                if bool((~aggressive & sniper_on).any()):                               # safe: the full decision on the long shots' chance
                    sfE, sfU = self._decide_ev(p_ls, CK, q, sx, 0.0, q["ls_sniper_max_price"], None, None, None)
                    sfE = sfE & inlook
                if any_maker:
                    okp = lambda p, a: (p >= qd("mk_min_prob")) & ~(torch.isfinite(a) & (a > qd("mk_max_ask") + 1e-9))
                    pxU, pxD = self._bid_px(q["mk_price"], CK["ask_u"]), self._bid_px(q["mk_price"], CK["ask_d"])
                    # (2.4) the maker's own window: the last look_s seconds, enter_anytime or not (bot/ls_maker.py wanted)
                    in_mk = inlook & (leftK.unsqueeze(0) <= (q["ls_look_s"] + 1e-9).unsqueeze(1))
                    mkU, mkD = okp(p_ls, au) & in_mk & (pxU > 0), okp(1.0 - p_ls, ad) & in_mk & (pxD > 0)
            if mK and any_fin:
                jc = int(torch.searchsorted(tl, torch.tensor(gone, dtype=torch.float64, device=dev)).item()) - 1
                fin_t = (tK >= min(gone, L - W1.FINAL_S))
                if jc >= 0 and bool(fin_t.any()):
                    sig_k = CL["sig"][jc] * sx
                    p_fin = 0.5 * torch.erfc(-(CK["x"] / (sig_k * leftK.to(dt).clamp(min=0.5).sqrt())) / math.sqrt(2.0))
                    frozen = {"rsi": CL["rsi"][jc].expand(mK), "hag": CL["hag"][jc].expand(mK), "har": CL["har"][jc].expand(mK)}
                    finE, finU = self._decide_ev(p_fin.unsqueeze(0).expand(n, -1), CK, q, None, 0.0, q["max_odds_cents"] / 100.0, sig_k, frozen, None)
                    pf = torch.where(finU, CK["ask_u"].unsqueeze(0), CK["ask_d"].unsqueeze(0))
                    finE = (finE & fin_t.unsqueeze(0) & (leftK.unsqueeze(0) > q["le_min_s"].unsqueeze(1)) & (pf > 0)
                            & (pf <= (q["le_max_price"] + 1e-9).unsqueeze(1).to(dt)) & torch.isfinite(CK["x"]).unsqueeze(0)
                            & (engine & (q["le_min_s"] < W1.FINAL_S)).unsqueeze(1)
                            & (CK["wleft"].unsqueeze(0) <= (self.sw.P["_wake_s"][sl] + 1e-9).unsqueeze(1).to(CK["wleft"].dtype)))
            if mK and any_cheap:                       # a cheap ENTER of the regular decision inside the look window: an engine long shot
                eK = self._enter(dict(AK, ok=AK["ok"] & readyK), sl)
                upK = AK["up"].unsqueeze(0).expand(n, -1)
                if any_ud:
                    eu, uu = self._underdog(CK, AK, q, L, strike, float(d["ready"][w]))
                    eK, upK = torch.where(ud.unsqueeze(1), eu, eK), torch.where(ud.unsqueeze(1), uu, upK)
                pk = torch.where(upK, CK["ask_u"].unsqueeze(0), CK["ask_d"].unsqueeze(0))
                chE = (eK & (pk > 0) & (pk <= (q["le_max_price"] + 1e-9).unsqueeze(1).to(dt)) & (leftK.unsqueeze(0) > q["le_min_s"].unsqueeze(1))
                       & ((q["ls_anytime"] > 0).unsqueeze(1) | (leftK.unsqueeze(0) <= q["ls_look_s"].unsqueeze(1)))
                       & (tK < gone).unsqueeze(0) & (leftK > guard).unsqueeze(0) & engine.unsqueeze(1) & (q["event_entries"] > 0).unsqueeze(1))
                chU = upK
            # --- the regular bet's moments for the settings the fast search does not cover (the underdog engine), and for a search again
            tE = d["te"][lo_e:hi_e]
            CE = None
            udE = udU = None
            if any_ud:
                CE = {k: d[k][lo_e:hi_e] for k in self.names}
                CE["tsec"] = tE
                AE = self._A(CE, sx, mo, L)
                rows = torch.nonzero(ud).squeeze(1)
                qs = {k: v[rows] for k, v in q.items()}
                udE, udU = self._underdog(CE, AE, qs, L, strike, float(d["ready"][w]))
                udE = udE & ((L - tE) > guard).unsqueeze(0) & (tE < gone).unsqueeze(0) & (qs["event_entries"] > 0).unsqueeze(1)
                # (2.4) each setting's own book-wake window (gpu.wake_window)
                udE = udE & (CE["wleft"].unsqueeze(0) <= (self.sw.P["_wake_s"][sl[rows]] + 1e-9).unsqueeze(1).to(CE["wleft"].dtype))
                pe = torch.where(udU, CE["ask_u"].unsqueeze(0), CE["ask_d"].unsqueeze(0))
                udE = udE & ~(engine[rows].unsqueeze(1) & (pe > 0) & (pe <= (qs["le_max_price"] + 1e-9).unsqueeze(1).to(dt)))   # cheap ones are the engine's
                ud_row = torch.full((n,), -1, dtype=torch.long, device=dev)
                ud_row[rows] = torch.arange(len(rows), device=dev)
            hasR, tR, upR, pxR, liqR = has[:, w], tR_all[:, w], upR_all[:, w], pxR_all[:, w], liqR_all[:, w]
            # --- the walk: every setting's next event, the earliest first
            own = {k: fz(-INF) for k in ("regE", "che", "fin", "mkf", "snp", "tpsl", "flip", "loop")}
            gate = {k: fz(-INF) for k in own}
            pend = torch.isfinite(s["P_t"]).any(dim=1)
            # the pass that books the window before, per setting (plain.book_moment: the pass its averages woke, or the pass
            # the fallback's wait ends at). No such pass in this window: at SETTLE_S, as a layout without those numbers
            t_set = torch.as_tensor(P.book_moment(d["day"], w, q["settle_wait_s"].detach().cpu().numpy(), tl.detach().cpu().numpy()),
                                    dtype=torch.float64, device=dev) if d["day"] else fz(wake if np.isfinite(wake) else W1.SETTLE_S)
            t_set = torch.where(torch.isfinite(t_set), t_set, fz(wake if np.isfinite(wake) else W1.SETTLE_S))
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            tcur = fz(-INF)                            # each setting's clock: no event before its last one
            ORDER = ("lpay", "flt", "regE", "che", "fin", "mkf", "snp", "tpsl", "flip", "loop", "settle")
            research = {}                              # setting row -> its regular decision at every moment (made when the fast search's answer is not enough)
            for turn in range(MAX_TURNS):
                lo = {k: torch.maximum(torch.maximum(own[k], gate[k]), tcur) for k in own}
                cand = []                              # (time [n], what) in the order of the bot's own turn at one instant
                busy_ls = torch.where(q["ls_one_at_a_time"] > 0, (s["n_ls"] > 0) | s["ls_entered"], s["n_lsx"] >= torch.floor(q["ls_max_per_window"]))
                stuck = bz()
                if lw is not None:
                    # the wallet's own two events: the window before is paid (its result is in and the shares are redeemed);
                    # a long shot's live copy is over, so the window's long-shot slot is free again
                    due = s["LP_t"] - t0
                    cand.append((torch.where(alive & (due < L), torch.maximum(due, tcur), fz(INF)), "lpay"))
                    flying = tcur < s["flight"]
                    cand.append((torch.where(alive & flying & ~busy_ls, s["flight"], fz(INF)), "flt"))
                    busy_ls = busy_ls | flying
                    stuck = lw.stuck(s, q)
                else:
                    cand.append((fz(INF), "lpay"))
                    cand.append((fz(INF), "flt"))
                blocked = torch.where(engine, torch.where(own_slot, s["reg_on"] & busy_ls, s["reg_on"] | (s["O_why"] == 5).any(dim=1)), s["reg_on"]) | s["locked"]
                # 1. the regular bet on the event path
                okR = alive & ~s["reg_on"] & ~blocked
                tA = torch.where(okR & hasR & (tR >= lo["regE"]), tR, fz(INF))
                again = okR & hasR & (tR < lo["regE"]) & ~ud               # the first moment is behind us: look for the next
                iA = torch.zeros(n, dtype=torch.long, device=dev)
                if bool(again.any()):
                    if CE is None or "x" not in CE:
                        CE = {k: d[k][lo_e:hi_e] for k in self.names}
                        CE["tsec"] = tE
                    if "AE" not in research:
                        research["AE"] = self._A(CE, sx, mo, L)
                        research["AE"]["ok"] = research["AE"]["ok"] & (tE >= float(d["ready"][w])) & ((L - tE) > guard) & (tE < gone)
                    rows_all = torch.nonzero(again).squeeze(1)
                    pr2 = research["AE"]["price"].unsqueeze(0)
                    step2 = max(1, int(sw._room() // (max(1, hi_e - lo_e) * 16)))       # every moment of the window against these settings: in lots that fit
                    for c2 in range(0, len(rows_all), step2):
                        rows2 = rows_all[c2:c2 + step2]
                        e2 = self._enter(research["AE"], sl[rows2], thin=True)
                        e2 = e2 & (q["event_entries"][rows2] > 0).unsqueeze(1)
                        e2 = e2 & ~(engine[rows2].unsqueeze(1) & (pr2 > 0) & (pr2 <= (q["le_max_price"][rows2] + 1e-9).unsqueeze(1).to(dt)))
                        i2, t2 = self._first(e2, tE, lo["regE"][rows2])
                        tA[rows2], iA[rows2] = t2, i2
                        del e2
                if any_ud:
                    rows3 = torch.nonzero(okR & ud).squeeze(1)
                    if len(rows3):
                        i3, t3 = self._first(udE[ud_row[rows3]], tE, lo["regE"][rows3])
                        tA[rows3], iA[rows3] = t3, i3
                cand.append((tA, "regE"))
                # 2. a cheap ENTER in the look window (the engine's), 3. the final seconds' check
                ls_gate = ~((q["ls_only_without"] > 0) & s["any_reg"]) & ~((q["ls_only_without"] <= 0) & (q["ls_require_regular"] > 0) & ~s["any_reg"])
                iC = iF = iM = iS = iP = iFl = iLp = torch.zeros(n, dtype=torch.long, device=dev)
                tC = tF = tM = tS = tP = tFl = tLp = fz(INF)
                okEng = alive & engine & ~blocked & ~busy_ls & ls_gate
                if chE is not None and bool(okEng.any()):
                    iC, tC = self._first(chE & okEng.unsqueeze(1), tK, lo["che"])
                if finE is not None and bool(okEng.any()):
                    iF, tF = self._first(finE & okEng.unsqueeze(1), tK, lo["fin"])
                cand.append((tC, "che"))
                cand.append((tF, "fin"))
                # 4. the maker's fill, 5. the sniper
                may_u = torch.where((q["ls_only_without"] > 0) | (torch.round(q["ls_follow"]) == 2), torch.ones_like(alive),
                                    torch.where(s["any_reg"], s["has_u"], q["ls_require_regular"] <= 0))
                may_d = torch.where((q["ls_only_without"] > 0) | (torch.round(q["ls_follow"]) == 2), torch.ones_like(alive),
                                    torch.where(s["any_reg"], s["has_d"], q["ls_require_regular"] <= 0))
                either = (torch.round(q["ls_follow"]) == 1) & ~(q["ls_only_without"] > 0)
                one = q["ls_one_at_a_time"] > 0
                okLS = alive & ls_gate & ~(one & ((s["n_lsx"] > 0) | s["ls_entered"]))
                mU = mD = None
                if mK and any_ls and bool(okLS.any()):
                    if bool(either.any()):             # "either": the bet's side or the side the regular model gives
                        pr = AK["p_up"].unsqueeze(0) if "AK" in dir() else None
                        mU = torch.where(either.unsqueeze(1), s["has_u"].unsqueeze(1) | (pr > 0.5), may_u.unsqueeze(1).expand(-1, mK))
                        mD = torch.where(either.unsqueeze(1), s["has_d"].unsqueeze(1) | (pr < 0.5), may_d.unsqueeze(1).expand(-1, mK))
                        none = either & ~s["any_reg"] & (q["ls_require_regular"] <= 0)             # no bet and none needed: the model's side, or any when it has none
                        mU = torch.where(none.unsqueeze(1), (pr >= 0.5), mU)
                        mD = torch.where(none.unsqueeze(1), (pr <= 0.5), mD)
                    else:
                        mU, mD = may_u.unsqueeze(1), may_d.unsqueeze(1)
                    if any_maker:
                        okM = okLS & maker_on & (s["mk_fills"] < 1)
                        if bool(okM.any()) and mK > 1:
                            placedU = mkU[:, :-1] & mU[:, :-1] if mU.shape[1] > 1 else mkU[:, :-1] & mU
                            placedD = (mkD[:, :-1] & (mD[:, :-1] if mD.shape[1] > 1 else mD)) & ~placedU
                            after = (tK[:-1].unsqueeze(0) >= s["t_reg"].unsqueeze(1))                 # the bid went up with the book as it is now
                            aU, aD = r4(CK["ask_u"][1:]), r4(CK["ask_d"][1:])                        # the bid's price is an 8-byte number: so is the ask it meets
                            hitU = placedU & after & (aU > 0).unsqueeze(0) & (aU.unsqueeze(0) <= pxU[:, :-1] + 1e-9)
                            hitD = placedD & after & (aD > 0).unsqueeze(0) & (aD.unsqueeze(0) <= pxD[:, :-1] + 1e-9)
                            fill = torch.zeros(n, mK, dtype=torch.bool, device=dev)
                            fill[:, 1:] = (hitU | hitD) & okM.unsqueeze(1)
                            iM, tM = self._first(fill, tK, lo["mkf"])
                            mk_side_u = torch.zeros(n, mK, dtype=torch.bool, device=dev)
                            mk_side_u[:, 1:] = hitU
                    okS = okLS & sniper_on & ~(one & (s["n_ls"] > 0)) & ~busy_ls
                    if bool(okS.any()):
                        cu, cd = snpU & mU, snpD & mD
                        upS = cu & (~cd | prefU)
                        att = cu | cd
                        if sfE is not None:
                            safe = (~aggressive).unsqueeze(1)
                            att = torch.where(safe, sfE & torch.where(sfU, mU.expand(-1, mK) if mU.shape[1] == 1 else mU, mD.expand(-1, mK) if mD.shape[1] == 1 else mD), att)
                            upS = torch.where(safe, sfU, upS)
                        askS = torch.where(upS, CK["ask_u"].unsqueeze(0), CK["ask_d"].unsqueeze(0))
                        att = att & (askS > 0) & (askS <= (q["ls_sniper_max_price"] + 1e-9).unsqueeze(1).to(dt))
                        liqS = torch.where(upS, CK["lq_u"].unsqueeze(0), CK["lq_d"].unsqueeze(0)) * askS
                        att = att & ~(liqS < q["ls_min_liq_usd"].unsqueeze(1).to(dt)) & okS.unsqueeze(1)
                        iS, tS = self._first(att, tK, lo["snp"])
                cand.append((tM, "mkf"))
                cand.append((tS, "snp"))
                # 6-8. the pass: early exits, flips, its own bet
                if any_ud:
                    okT = alive & ud & (q["tp_sl_on"] > 0) & s["reg_on"] & s["reg_udl"] & ~stuck
                    if bool(okT.any()):
                        b_ = torch.where(s["reg_up"].unsqueeze(1), CL["bid_u"].unsqueeze(0), CL["bid_d"].unsqueeze(0))
                        a_ = torch.where(s["reg_up"].unsqueeze(1), CL["ask_u"].unsqueeze(0), CL["ask_d"].unsqueeze(0))
                        px_t = r4(torch.where(torch.isfinite(b_) & (b_ > 0), b_, a_))
                        ent, sh, amt = s["O_px"][:, 0].unsqueeze(1), s["O_sh"][:, 0].unsqueeze(1), s["O_amt"][:, 0].unsqueeze(1)
                        tp = (q["tp_cents"] > 0).unsqueeze(1) & (px_t * 100.0 >= q["tp_cents"].unsqueeze(1)) & (px_t > ent)
                        sl_ = (q["sl_pct"] > 0).unsqueeze(1) & ((sh * px_t - amt) / amt.clamp(min=1e-12) * 100.0 <= -q["sl_pct"].unsqueeze(1))
                        iP, tP = self._first((tp | sl_) & (px_t > 0) & okT.unsqueeze(1), tl, lo["tpsl"])
                cand.append((tP, "tpsl"))
                if flipL is not None:
                    okF = alive & s["reg_on"] & ~s["locked"] & ~stuck
                    if bool(okF.any()):
                        iFl, tFl = self._first(flipL & (upL != s["reg_up"].unsqueeze(1)) & okF.unsqueeze(1), tl, lo["flip"])
                cand.append((tFl, "flip"))
                # the pass's own bet: when the slot is free; or a cheap one for the engine; or only to let the halt's drawdown rule look
                okL = alive & (q["loop_entries"] > 0) & ~s["locked"]
                free = okL & ~s["reg_on"]
                ddp = ((s["hd_peak"] - s["cash"]) / s["hd_peak"] * 100.0).clamp(min=0.0)
                trip = okL & (q["halt_on"] > 0) & (q["halt_drawdown_pct"] > 0) & ~s["hd_dd"] & (ddp >= q["halt_drawdown_pct"]) if any_dd else bz()
                cheapL = okL & engine & s["reg_on"] & ~busy_ls & ls_gate
                want = free | trip | cheapL
                if bool(want.any()):
                    m = enterL & want.unsqueeze(1)
                    pL_ = torch.where(upL, CL["ask_u"].unsqueeze(0), CL["ask_d"].unsqueeze(0))
                    is_cheap = (pL_ > 0) & (pL_ <= (q["le_max_price"] + 1e-9).unsqueeze(1).to(dt)) & engine.unsqueeze(1)
                    m = m & ((free | trip).unsqueeze(1) | is_cheap)
                    # a cheap ENTER outside the engine's look window is dropped, and so is not a bet for a free slot either
                    inl = (leftL.unsqueeze(0) > q["le_min_s"].unsqueeze(1)) & ((q["ls_anytime"] > 0).unsqueeze(1) | (leftL.unsqueeze(0) <= q["ls_look_s"].unsqueeze(1)))
                    m = m & (trip.unsqueeze(1) | ~is_cheap | (inl & (~busy_ls & ls_gate).unsqueeze(1)))
                    iLp, tLp = self._first(m, tl, lo["loop"])
                cand.append((tLp, "loop"))
                # 9. the window before is decided, at the pass its first settlement price woke (after that pass's own doings)
                tSet = torch.where(alive & pend, t_set, fz(INF))
                cand.append((tSet, "settle"))
                times = torch.stack([c[0] for c in cand])
                t_next, typ = times.min(dim=0)
                act = alive & torch.isfinite(t_next)
                if not bool(act.any()):
                    break
                alive = act
                Tn = T0 + t_next
                changed = bz()
                names = [c[1] for c in cand]
                sel_of = lambda name: act & (typ == names.index(name))
                # --- do them
                sel = sel_of("lpay")
                if bool(sel.any()):
                    lw.pay(s, q, sel, s["LP_t"].clone(), s["_train"])
                # ("flt" does nothing itself: the turn after it sees the slot free)
                sel = sel_of("regE")
                if bool(sel.any()):
                    use_fast = sel & hasR & (tR >= lo["regE"]) & ~ud
                    upv, pxv, lqv = upR.clone(), pxR.clone(), liqR.clone()
                    other = sel & ~use_fast
                    if bool(other.any()):
                        rows = torch.nonzero(other).squeeze(1)
                        ii = iA[rows]
                        if any_ud and bool(ud[rows].any()):
                            uu_ = udU[ud_row[rows].clamp(min=0), ii]
                        src = research.get("AE")
                        u_reg = src["up"][ii] if src is not None else torch.zeros(len(rows), dtype=torch.bool, device=dev)
                        u_fin = torch.where(ud[rows], uu_, u_reg) if any_ud and bool(ud[rows].any()) else u_reg
                        a_ = r4(torch.where(u_fin, CE["ask_u"][ii], CE["ask_d"][ii]))
                        l_ = torch.where(u_fin, CE["liq_u"][ii], CE["liq_d"][ii]).double() * a_
                        upv[rows], pxv[rows], lqv[rows] = u_fin, a_, l_
                    why = torch.where(ud, torch.full((n,), 1, dtype=torch.long, device=dev), torch.ones(n, dtype=torch.long, device=dev))
                    ent, gt = self._execute(s, q, sel, Tn, t_next, upv, pxv, lqv, bz(), why, L)
                    self._after(own, gate, s, q, sel, ent, gt, "regE", t_next, Tn, t0, changed)
                for name, ii, upm, liqk in (("che", iC, None, "liq"), ("fin", iF, None, "lq")):
                    sel = sel_of(name)
                    if bool(sel.any()):
                        um = (chU if name == "che" else finU)[ar, ii]
                        a_ = r4(torch.where(um, CK["ask_u"][ii], CK["ask_d"][ii]))
                        l_ = torch.where(um, CK[liqk + "_u"][ii], CK[liqk + "_d"][ii]).double() * a_
                        ent, gt = self._execute(s, q, sel, Tn, t_next, um, a_, l_, bz(), torch.ones(n, dtype=torch.long, device=dev), L)
                        self._after(own, gate, s, q, sel, ent, gt, name, t_next, Tn, t0, changed)
                sel = sel_of("mkf")
                if bool(sel.any()):
                    um = mk_side_u[ar, iM]
                    px = torch.where(um, pxU[ar, (iM - 1).clamp(min=0)], pxD[ar, (iM - 1).clamp(min=0)]).double()
                    held = self._ds_held(s, q, sel, Tn, s["cash"] + self._open(s)) & (torch.round(q["ds_maker"]) == 2)
                    go = sel & ~held
                    usd = torch.where(q["mk_stake_pct"] > 0, q["mk_stake_pct"] / 100.0 * s["cash"].clamp(min=0.0), self._stake(s, q, torch.zeros_like(px)))
                    sh = self._mk_shares(usd, px, s["cash"])
                    go = go & (usd > 0) & (sh > 0) & (sh * px <= s["cash"] + 1e-9)
                    slot = (1 + s["n_ls"].long()).clamp(max=SLOTS - 1)
                    go = go & (1 + s["n_ls"].long() < SLOTS)
                    mm = go.unsqueeze(1) & (torch.arange(SLOTS, device=dev).unsqueeze(0) == slot.unsqueeze(1))
                    s["cash"] = torch.where(go, s["cash"] - sh * px, s["cash"])
                    for k, val in (("O_amt", sh * px), ("O_sh", sh), ("O_t", Tn), ("O_px", px), ("O_why", torch.full_like(px, 6.0))):
                        s[k] = torch.where(mm, val.unsqueeze(1).expand(-1, SLOTS), s[k])
                    s["O_up"] = torch.where(mm, um.unsqueeze(1).expand(-1, SLOTS), s["O_up"])
                    s["O_ls"] = s["O_ls"] | mm
                    s["n_ls"] = s["n_ls"] + go.double()
                    s["mk_fills"] = s["mk_fills"] + go.double()
                    if lw is not None:
                        lw.maker(s, q, go, t_next, px, mm)
                    self._after(own, gate, s, q, sel, go, bz(), "mkf", t_next, Tn, t0, changed)
                sel = sel_of("snp")
                if bool(sel.any()):
                    um = upS[ar, iS]
                    a_ = r4(torch.where(um, CK["ask_u"][iS], CK["ask_d"][iS]))
                    l_ = torch.where(um, CK["lq_u"][iS], CK["lq_d"][iS]).double() * a_
                    ent, gt = self._execute(s, q, sel, Tn, t_next, um, a_, l_, torch.ones(n, dtype=torch.bool, device=dev),
                                            torch.full((n,), 2, dtype=torch.long, device=dev), L)
                    s["ls_entered"] = s["ls_entered"] | ent
                    self._after(own, gate, s, q, sel, ent, gt, "snp", t_next, Tn, t0, changed)
                sel = sel_of("tpsl")
                if bool(sel.any()):
                    self._sell(s, q, sel, Tn, px_t[ar, iP], "exit_tp_sl")
                    s["locked"] = s["locked"] | sel
                    for k in ("tpsl", "flip", "loop"):
                        own[k] = torch.where(sel, t_next + EPS, own[k])
                    changed |= sel
                sel = sel_of("flip")
                if bool(sel.any()):
                    held = self._ds_held(s, q, sel, Tn, s["cash"] + self._open(s)) & (torch.round(q["ds_flips"]) == 0)
                    pxo = outL(s["reg_up"], iFl)
                    go = sel & ~held & torch.isfinite(pxo) & (pxo > 0)
                    newu = upL[ar, iFl]
                    if bool(go.any()):
                        t_on = self._sell(s, q, go, Tn, pxo, "flip")
                        a_ = askL(newu, iFl)
                        l_ = torch.where(newu, CL["liq_u"][iFl], CL["liq_d"][iFl]).double() * a_
                        self._execute(s, q, go, Tn, t_next, newu, a_, l_, bz(), torch.full((n,), 3, dtype=torch.long, device=dev), L, t_live=t_on)
                        changed |= go
                    own["flip"] = torch.where(sel, t_next + EPS, own["flip"])
                    own["loop"] = torch.where(go, t_next + EPS, own["loop"])
                    gate["flip"] = torch.where(sel & held, self._retry(s, Tn, t0), gate["flip"])
                sel = sel_of("loop")
                if bool(sel.any()):
                    um = upL[ar, iLp]
                    a_ = askL(um, iLp)
                    l_ = torch.where(um, CL["liq_u"][iLp], CL["liq_d"][iLp]).double() * a_
                    why = torch.where(ud, torch.full((n,), 4, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
                    was_dd = s["hd_dd"].clone()
                    ent, gt = self._execute(s, q, sel, Tn, t_next, um, a_, l_, bz(), why, L)
                    changed |= sel & (s["hd_dd"] != was_dd)
                    self._after(own, gate, s, q, sel, ent, gt, "loop", t_next, Tn, t0, changed)
                sel = sel_of("settle")
                if bool(sel.any()):
                    self._settle(s, q, sel, Tn)
                    pend = pend & ~sel
                    changed |= sel
                for k in gate:                         # something moved: a bet that was refused may be tried again from here
                    gate[k] = torch.where(changed, torch.minimum(gate[k], t_next), gate[k])
                tcur = torch.where(act, t_next, tcur)
                for ci, cname in enumerate(ORDER):     # at one instant the bot takes its turns in this order: what is behind has had its turn
                    m_ = act & (typ >= ci)
                    if cname in own:
                        own[cname] = torch.where(m_, torch.maximum(own[cname], t_next + EPS), own[cname])
            else:
                self._stat("turns_out", s, alive)
            # the window is over: its bets wait for the result
            left_p = torch.isfinite(s["P_t"]).any(dim=1)
            if bool(left_p.any()):
                self._settle(s, q, left_p, T0 + t_set)
            if lw is not None:
                lw.end_window(s, q, w, t0, L)
            for a_, b_ in (("P_amt", "O_amt"), ("P_sh", "O_sh"), ("P_up", "O_up"), ("P_t", "O_t"), ("P_ls", "O_ls"), ("P_px", "O_px"), ("P_why", "O_why")):
                s[a_] = s[b_]
            s["P_win"] = torch.full((n,), win_up, dtype=torch.bool, device=dev)
            s["P_end"] = fz(t0 + L)
            s["P_start"] = fz(t0)
            s["_pslug"] = s["_slug"]
            self._last_slug = {"slug": s["_slug"]}
        for k in self.g:
            self.g[k][sl] = s[k]
        for k in ("P_px", "P_why"):
            self.g2(k, 0.0)[sl] = s[k]
        self.g2("P_start", float("nan"), one=True)[sl] = s["P_start"]
        for k in self.stats:
            self.stats[k][sl] += s["_st"][k]

    def g2(self, name, fill, one=False):
        if name not in self.__dict__.setdefault("_g2", {}):
            S = self.sw.S
            self._g2[name] = torch.full((S,) if one else (S, SLOTS), float(fill), dtype=torch.float64, device=self.dev)
        return self._g2[name]

    def _retry(self, s, Tn, t0):
        """When a bet the halt or the day stop refused could go through: the pause's end, the next UTC day, the day stop's turn."""
        inf = torch.full_like(Tn, INF)
        c = torch.where(s["hd_cool"] > Tn, s["hd_cool"], inf)
        c = torch.minimum(c, (torch.floor(Tn / 86400.0) + 1.0) * 86400.0)
        for k in ("ds_next", "ds_until"):              # the day stop's own next moments, when they are still ahead
            c = torch.minimum(c, torch.where(torch.isnan(s[k]) | (s[k] <= Tn), inf, s[k]))
        return c - t0

    def _after(self, own, gate, s, q, sel, entered, gated, name, t_next, Tn, t0, changed):
        own[name] = torch.where(sel, t_next + EPS, own[name])
        gate[name] = torch.where(sel & gated & ~entered, self._retry(s, Tn, t0), gate[name])
        changed |= entered

    # ------------------------------------------------------------------ the other decisions, [settings, cells]
    def _ls_chance(self, C, q, sx, strike, L):
        """whole.ls_chance for every setting (they can differ in ls_chance_stream and ls_sd_floor)."""
        dt = C["x"].dtype
        n_ = (L - C["tsec"]).clamp(min=0.0).to(dt)
        spot, s5 = C["spot"], C["sig"] * sx * math.sqrt(300.0)
        n5 = n_.clamp(min=0.5) / 300.0
        z = (torch.log(strike / spot) + 0.5 * s5 * s5 * n5) / (s5 * n5.sqrt())
        p_bin = (0.5 * torch.erfc(z / math.sqrt(2.0))).clamp(0.0, 1.0)
        flat = torch.where(spot > strike, torch.ones_like(spot), torch.where(spot < strike, torch.zeros_like(spot), torch.full_like(spot, 0.5)))
        p_bin = torch.where(s5 > 0, p_bin, flat)
        p_bin = torch.where((spot > 0) & (strike > 0), p_bin, torch.full_like(spot, 0.5))
        og, oo, oc = C["og"], C["oo"], C["oc"]
        live = strike + og
        vol = torch.where((s5 > 0) & (live > 0), s5 * live / math.sqrt(300.0), torch.full_like(og, 6.0))
        elapsed = 60.0 - n_
        obs = torch.where(torch.isfinite(oo) & (oc >= 0.5 * elapsed), oo, og)
        gap = torch.where(n_ <= 60.0, (obs * elapsed + og * n_) / 60.0, og)
        sd0 = torch.where(n_ <= 60.0, vol * (n_ ** 3 / 3.0).sqrt() / 60.0, vol * (n_ - 40.0).clamp(min=0.0).sqrt())
        sd = torch.maximum(sd0.unsqueeze(0), q["ls_sd_floor"].unsqueeze(1).to(dt)).clamp(min=1e-9)
        p_str = 0.5 * torch.erfc(-(gap.unsqueeze(0) / sd) / math.sqrt(2.0))
        use = torch.isfinite(og).unsqueeze(0) & (q["ls_chance_stream"] > 0).unsqueeze(1)
        return torch.where(use, p_str, p_bin.unsqueeze(0))

    def _decide_ev(self, p_up, C, q, sx, min_entry, max_odds, sig_fixed, frozen, late):
        """whole.decide_ev: [settings, cells] -> enter, up. p_up is [n, m]; max_odds one number per setting."""
        dt = C["x"].dtype
        qd = lambda k: q[k].unsqueeze(1).to(dt)
        au, ad = C["ask_u"].unsqueeze(0), C["ask_d"].unsqueeze(0)
        ev_u, ev_d = p_up - au, (1.0 - p_up) - ad
        mo = max_odds.unsqueeze(1).to(dt)
        uo, do = au <= mo, ad <= mo
        up = torch.where(mo > 0, (uo & ~do) | (~(do & ~uo) & (ev_u >= ev_d)), ev_u >= ev_d)
        ok = torch.where(mo > 0, uo | do, torch.ones_like(up)) & torch.isfinite(p_up) & torch.isfinite(au) & torch.isfinite(ad)
        p, ev, price = torch.where(up, p_up, 1.0 - p_up), torch.where(up, ev_u, ev_d), torch.where(up, au, ad)
        rsi = (frozen["rsi"] if frozen else C["rsi"]).unsqueeze(0)
        hag, har = (frozen["hag"] if frozen else C["hag"]).unsqueeze(0), (frozen["har"] if frozen else C["har"]).unsqueeze(0)
        ok = ok & (torch.where(up, hag, har) < qd("exhaustion_bars"))
        ok = ok & ~(up & (rsi > qd("rsi_hi"))) & ~(~up & (rsi < qd("rsi_lo")))
        ok = ok & (price >= min_entry)
        ok = ok & (p >= qd("min_prob")) & (ev >= qd("ev_threshold"))
        sig = (C["sig"] * sx) if sig_fixed is None else sig_fixed
        spot, imp = C["spot"].unsqueeze(0), C["imp"].unsqueeze(0)
        need = torch.maximum(spot * qd("impulse_min_bps"), (C["spot"] * sig * math.sqrt(8.0)).unsqueeze(0) * qd("impulse_vol_mult"))
        ok = ok & torch.isfinite(imp) & (torch.where(up, imp, -imp) >= need)
        return ok, up

    def _underdog(self, C, A, q, L, strike, ready):
        """whole.underdog: [settings, cells] -> enter, up."""
        dt = C["x"].dtype
        qd = lambda k: q[k].unsqueeze(1).to(dt)
        au, ad, spot, mom = C["ask_u"].unsqueeze(0), C["ask_d"].unsqueeze(0), C["spot"], C["mom"].unsqueeze(0)
        p_up = A["p_up"].unsqueeze(0)
        left = (L - C["tsec"]).to(dt)
        cu, cd = au <= qd("ud_max_price"), ad <= qd("ud_max_price")
        ev_u, ev_d = p_up - au, (1.0 - p_up) - ad
        up = torch.where(cu & cd, ev_u >= ev_d, cu)
        p, ev = torch.where(up, p_up, 1.0 - p_up), torch.where(up, ev_u, ev_d)
        z = ((spot - strike).abs() / (spot * C["s1m"] * (left / 60.0).clamp(min=1.0 / 60.0).sqrt())).unsqueeze(0)
        ok = (cu | cd) & torch.isfinite(p_up) & ~(z > qd("ud_max_sigma")) & (p >= qd("ud_min_prob")) & (ev >= qd("ud_min_ev"))
        ok = ok & ((qd("ud_momentum") <= 0) | ~torch.isfinite(mom) | torch.where(up, mom > 0, mom < 0))
        return ok & (C["tsec"] >= ready - 1e-9).unsqueeze(0), up

    @staticmethod
    def _bid_px(cap, ask):
        """whole.maker_bid_price: [settings, cells] (0 where there is no bid)."""
        capd = cap.unsqueeze(1).double()
        a = r4(ask).unsqueeze(0)
        has = torch.isfinite(a) & (a > 0)
        tick = torch.where((a < 0.04) | (a > 0.96), torch.full_like(a, 0.001), torch.full_like(a, 0.01))
        px = torch.where(has & (a <= capd + 1e-9), a - tick, capd.expand(-1, a.shape[1]))
        px = torch.where(has & (a < 0.04), px, torch.floor(px * 100.0 + 1e-6) / 100.0)
        px = torch.floor(px * 1000.0 + 1e-6) / 1000.0
        return torch.where(px >= 0.001 - 1e-9, torch.round(px * 1000.0) / 1000.0, torch.zeros_like(px))

    @staticmethod
    def _mk_shares(usd, px, max_usd):
        """whole.maker_shares for one bid per setting."""
        m = torch.round(px * 1000.0).long()
        r = m % 10
        g = torch.where(r == 0, 10, torch.where(r == 5, 5, torch.where(r % 2 == 0, 2, 1)))
        step = torch.where(m > 0, (10 // g), torch.ones_like(g)).double()
        pxs = px.clamp(min=1e-12)
        sh = torch.maximum(torch.full_like(px, 5.0), torch.ceil(usd.clamp(min=0.0) / pxs - 1e-9))
        sh = torch.ceil(sh / step) * step
        can = torch.floor((sh - 5.0) / step).clamp(min=0.0)                      # steps it may come down and still be 5 shares
        over = torch.ceil(((sh * px - max_usd - 1e-9) / (step * pxs)).clamp(min=0.0))
        return sh - torch.minimum(can, over) * step

    # ------------------------------------------------------------------ the end
    def finish(self):
        """The last window's bets are paid too."""
        S = self.sw.S
        q = self.p
        s = {k: v for k, v in self.g.items()}
        s["_st"] = {k: torch.zeros(S, dtype=torch.float64, device=self.dev) for k in self.stats}
        s["_ids"], s["_train"] = np.arange(S), self.sw.train_until is None        # paid after the last window: the held-back part, when there is one
        s["_col"] = None if self.sw.collect is None else torch.as_tensor(np.isin(np.arange(S), self.sw.collect), device=self.dev)
        s["_pslug"] = getattr(self, "_last_slug", {}).get("slug", "")
        for k in ("P_px", "P_why"):
            s[k] = self.g2(k, 0.0)
        s["P_start"] = self.g2("P_start", float("nan"), one=True)
        for k in ("O_amt",):
            s[k] = torch.zeros(S, SLOTS, dtype=torch.float64, device=self.dev)
        left = torch.isfinite(s["P_t"]).any(dim=1)
        if bool(left.any()):
            self._settle(s, q, left, torch.where(torch.isnan(s["P_end"]), torch.zeros_like(s["P_end"]), s["P_end"]) + W1.SETTLE_S)
        if self.lw is not None:                        # and the wallet's last shares
            lw = self.lw
            self.lw.finish(s, dict(q, _won=lw.won, _poll=lw.poll, _every=lw.read_every, _phase=lw.phase, _wstart=lw.start))
        for k in self.g:
            self.g[k] = s[k]
        for k in self.stats:
            self.stats[k] += s["_st"][k]
        return self

    def results(self):
        g, st, p = self.g, self.stats, self.p
        nw = g["cash"] + g["P_amt"].sum(dim=1) + g["taken"] - g["put"]
        split = torch.where(torch.isnan(g["nw_split"]), nw, g["nw_split"])
        out = {"book_balance": g["cash"] + g["P_amt"].sum(dim=1), "book_growth": nw / p["start_usd"], "book_train_growth": split / p["start_usd"],
               "book_test_growth": nw / split, "book_worst_drop": g["mdd"], "book_taken": g["taken"], "book_put": g["put"]}
        for a, b in (("reg_n", "regular_bets"), ("reg_w", "regular_won"), ("reg_st", "regular_staked"), ("reg_pl", "regular_result"),
                     ("ls_n", "longshot_bets"), ("ls_w", "longshot_won"), ("ls_st", "longshot_staked"), ("ls_pl", "longshot_result"),
                     ("flips", "flips"), ("flip_pl", "flips_result"), ("exits", "exits"), ("exit_pl", "exits_result"), ("ds_stops", "day_stops"),
                     ("halt_trips", "halt_trips"), ("withdrawals", "book_withdrawals"), ("blown", "book_blown"), ("turns_out", "walk_turns_out"),
                     ("slots_out", "walk_slots_out"), ("n_tr", "book_train_bets"), ("n_te", "book_test_bets"), ("pl_tr", "book_train_result"),
                     ("pl_te", "book_test_result")):
            out[b] = st[a]
        if self.lw is not None:
            out.update(self.lw.results(g, st, p))
        return {k: v.cpu().numpy() for k, v in out.items()}
