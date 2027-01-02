"""The sweep: the bot's regular-bet decision worked out for thousands of settings at once, on a GPU when there is one.

The full simulator runs the bot's own code, one version per processor core, message by message. This does something
else: it takes the decision's inputs laid out as arrays (features.py: one cell per moment the bot looks at its entry)
and applies the decision's own arithmetic (bot/engines.py decide_ev, main.py evaluate_entry) to every setting at every
cell. The first cell of a window where all of a setting's conditions hold is that setting's bet there.

How it gets through millions of cells times thousands of settings:
  1. settings that share the two things the side of a bet depends on (sigma_x, max odds) go together, so the chance,
     the side and the price of every cell are worked out once for all of them;
  2. cells that fail for even the most lenient setting of the lot are dropped. What is left ("candidates") is usually
     a few percent, and no setting's answer changes;
  3. only the conditions whose value differs between the settings are then tested setting by setting.
The answer is the one brute force would give: every setting against every cell.

It is PyTorch throughout, so the same lines run on a processor (slowly; this is how it is checked) and on a GPU
(device "cuda"). It is a port, not the bot: use it to find candidates among thousands, and let the full simulator
referee the few that come out on top (gpu_referee.py).

What a setting is: one value for each name in PARAMS. Most are the bot's own settings or its own constants, so the
full simulator can run them as they are; the ones marked "idea" are rules the bot does not have yet."""
import math

import os

import numpy as np

# PyTorch's processor threads wait asleep, not spinning, unless you set this yourself. When other work has the cores (the
# referee's runs, another sweep), a spinning pool slows a sweep on processors many times over: measured here, 75 s against
# 8 s for the same 2,000 settings. On an idle machine it makes no measurable difference. It has to be set before PyTorch loads.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

try:
    import torch
except ImportError:                                    # pragma: no cover
    torch = None

from fast_rules import PARAMS, PARTS, RULES, WHOLE, defaults, make_grid, parse_axis, parts_grid, rules_grid, to_bot  # noqa: F401  (what a setting is: rules.py)

INF = float("inf")

IMPULSE_S = 8.0
RETRY_GAP_S = 0.025
KEY = 4096.0                                           # longer than any window, seconds: (window, time) as one number

# The decision's conditions, one by one: (setting, the cell's numbers it reads, which end of a range lets most through).
TESTS = (
    ("min_prob", ("p",), min),
    ("ev_threshold", ("ev",), min),
    ("min_entry_price", ("price",), min),
    ("max_entry_price", ("price",), max),
    ("late_cutoff_s", ("left",), min),
    ("earliest_s", ("tsec",), min),
    ("impulse_min_bps", ("imp", "spot"), min),
    ("impulse_vol_mult", ("imp", "vm"), min),
    ("exhaustion_bars", ("streak",), max),
    ("rsi_hi", ("up", "rsi"), max),
    ("rsi_lo", ("up", "rsi"), min),
    ("min_liq_usd", ("liq_usd",), min),
    ("side_only", ("up",), None),
    ("_engine_cut", ("price",), min),                  # the whole bot: with engine long shots on, an entry this cheap is the engine's (-1: off)
    # (2.4) main.py _on_book_update: a moment nothing but books' messages make wakes the entry check only inside the setting's
    # long-shot look window (the last look_s seconds, the whole window with enter_anytime) while one of its long shots is on
    ("_wake_s", ("wleft",), max),
)


def wake_window(g):
    """(2.4) Each setting's book-wake window in seconds before a window's end (main.py _on_book_update): its long-shot look
    window while one of its three long shots is on (9000: the whole window, with enter_anytime), -1 with all three off.
    g: the grid (name -> one value per setting), or one setting's own dict."""
    any_ls = (np.asarray(g["ls_sniper"]) > 0) | ((np.asarray(g["ls_maker"]) > 0) & (np.asarray(g["mk_price"]) > 0)) \
        | ((np.asarray(g["ls_mode"]) > 0) & (np.asarray(g["ls_engine"]) > 0))
    return np.where(any_ls, np.where(np.asarray(g["ls_anytime"]) > 0, 9000.0, np.asarray(g["ls_look_s"], dtype=np.float64)), -1.0)


def wake_left(src, left, wake_book):
    """(2.4) Per moment: the seconds left when nothing but books' messages make it (the layout's `src` without its 16), else
    far below any window: what a setting's wake window is held against (passes "_wake_s"). wake_book (the layout's: every
    book message wakes) or no `src`: far below everywhere."""
    if src is None or wake_book:
        return torch.full_like(left, -1e18)
    return torch.where((src.to(torch.int64) & 16) != 0, torch.full_like(left, -1e18), left)


def passes(name, A, v):
    """Does a cell pass this one condition at the value v? A holds the cell's numbers for the side the bot would take:
    p its chance, ev its edge, price its ask, imp Binance's move its way, streak the Heikin-Ashi streak against it.
    v is one number, or one per setting. This function IS the decision: to change a rule, change its line here."""
    if name == "min_prob":
        return A["p"] >= v
    if name == "ev_threshold":
        return A["ev"] >= v
    if name == "min_entry_price":
        return A["price"] >= v
    if name == "max_entry_price":
        return A["price"] <= v
    if name == "late_cutoff_s":
        return A["left"] > v
    if name == "earliest_s":
        return A["tsec"] >= v
    if name == "impulse_min_bps":
        return A["imp"] >= A["spot"] * v
    if name == "impulse_vol_mult":
        return A["imp"] >= A["vm"] * v
    if name == "exhaustion_bars":
        return A["streak"] < v
    if name == "rsi_hi":
        return ~(A["up"] & (A["rsi"] > v))
    if name == "rsi_lo":
        return ~(~A["up"] & (A["rsi"] < v))
    if name == "min_liq_usd":
        return ~(A["liq_usd"] < v)
    if name == "side_only":
        return (v == 0) | (A["up"] == (v > 0))
    if name == "_engine_cut":
        return A["price"] > v
    if name == "_wake_s":
        return A["wleft"] <= v + 1e-9
    raise KeyError(name)


def more_numbers(A, C, up):
    """The place for a number a rule of your own reads. A: the cells' numbers by name, as passes() gets them. C(name): a
    laid-out input (a name of features.PER_CELL) for the same cells. up: the side the bot would take at each cell.
    It is called for the day's cells in the fast search and for the walk's own cells (the passes, the last minute), so a
    rule that gets its number here holds in the whole book as well. Example (GPU_DO_IT_YOURSELVES.md, section C):
        A["ask_sum"] = C("ask_u") + C("ask_d")"""
    return A


def wait_seconds(lat, tf, u, again):
    """The measured wait for quantile u (0..1), from the simulator's own tables ([latency] wait_ms)."""
    tabs = lat.get("wait_ms") or {}
    names = ([f"{tf}m_mid_again", "mid_again"] if again else []) + [f"{tf}m_mid", "mid"]
    tab = next((tabs[n] for n in names if tabs.get(n) and len(tabs[n]) >= 2), None)
    if str(lat.get("wait_model", "table")).lower() == "none":
        return np.zeros_like(u)
    if tab is None or str(lat.get("wait_model", "table")).lower() != "table":
        from statistics import NormalDist
        z = np.array([NormalDist().inv_cdf(min(max(float(x), 1e-6), 1 - 1e-6)) for x in np.ravel(u)]).reshape(np.shape(u))
        return float(lat.get("wait_median_ms", 600.0)) * np.exp(float(lat.get("wait_sigma", 0.8)) * z) / 1000.0 * float(lat.get("wait_x", 1.0))
    tab = np.asarray(tab, dtype=np.float64)
    return np.interp(u * (len(tab) - 1), np.arange(len(tab)), tab) / 1000.0 * float(lat.get("wait_x", 1.0))


def _buckets(cnt, ratio=2.0, most=8):
    """The windows that have candidates, in groups whose widest row is at most `ratio` times its narrowest (so that a
    busy window does not make every other one carry its width in padding)."""
    order = np.argsort(-cnt, kind="stable")
    order = order[cnt[order] > 0]
    out, i = [], 0
    while i < len(order):
        top, j = cnt[order[i]], i + 1
        while j < len(order) and (len(out) >= most - 1 or cnt[order[j]] * ratio >= top):
            j += 1
        out.append(np.sort(order[i:j]))
        i = j
    return out


class Sweep:
    """Holds the settings and each one's running money; run_day() adds a day. All settings move together."""

    def __init__(self, grid, tf, cfg, device="auto", seed=1, mem_gb=None, train_until=None, collect=None, exact=False, whole=False,
                 wallet=True):
        if torch is None:
            raise RuntimeError("the sweep needs PyTorch: pip install -r requirements-gpu.txt")
        self.dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        self.tf, self.cfg, self.seed = int(tf), cfg, int(seed)
        self.dt = torch.float64 if exact else torch.float32                   # exact: 8-byte numbers, for checking against the bot
        grid = {k: np.asarray(v, dtype=np.float64) for k, v in grid.items()}
        grid["side_only"] = np.sign(grid["side_only"])
        grid["max_odds_cents"] = np.maximum(grid["max_odds_cents"], 0.0)
        self.S = len(grid["min_prob"])
        for k, (v0, _, _) in PARAMS.items():           # a grid from before a setting existed gets it as the bot has it
            grid.setdefault(k, np.full(self.S, float(defaults(tf)[k])))
        self.whole = bool(whole)                        # the whole bot's book (gpu_whole.py), not the regular bet alone
        self.wallet = self.whole and bool(wallet)       # ... with its live side: the wallet (gpu_live.py)
        grid["_engine_cut"] = np.where((grid["ls_mode"] > 0) & (grid["ls_engine"] > 0), grid["le_max_price"], -1.0) if self.whole else np.full(self.S, -1.0)
        grid["_wake_s"] = wake_window(grid)
        self.grid = grid
        self.P = {k: torch.as_tensor(v, dtype=self.dt, device=self.dev) for k, v in grid.items()}
        # settings that share sigma_x and max odds share every cell's chance, side and price: they go together
        self.order = np.lexsort((np.arange(self.S), grid["max_odds_cents"], grid["sigma_x"]))
        two = np.stack([grid["sigma_x"][self.order], grid["max_odds_cents"][self.order]], axis=1)
        cut = np.flatnonzero(np.r_[True, (two[1:] != two[:-1]).any(axis=1), True])
        self.groups = list(zip(cut[:-1].tolist(), cut[1:].tolist()))
        self.mem_auto = mem_gb is None and self.dev.type == "cuda"   # on a GPU: from what is free once a day's arrays are on it
        self.mem = float(1.5 if mem_gb is None else mem_gb) * 2 ** 30
        self.train_until = train_until                  # UNIX seconds: windows starting before it are "train"
        self.collect = None if collect is None else np.asarray(collect, dtype=np.int64)
        self.bets = []                                  # rows for the settings in `collect`
        z = lambda: torch.zeros(self.S, dtype=torch.float64, device=self.dev)
        self.acc = {}
        for who in ("paper", "live"):
            self.acc[who] = {"bal": z() + 1.0, "peak": z() + 1.0, "mdd": z(), "bets": z(), "wins": z(), "staked": z(), "result": z(),
                             "sum_r": z(), "taken": z(), "put": z(), "blown": z(), "cyc": z(), "net_tr": z(), "net_te": z(),
                             "n_tr": z(), "r_tr": z(), "g_tr": z(), "n_te": z(), "r_te": z(), "g_te": z()}
        self.walk = None
        if self.whole:
            from fast_gpu_whole import Walk
            self.walk = Walk(self)
        self.n_windows = self.n_days = 0
        self.t_first = self.t_last = None
        self.elements = 0                               # setting x cell pairs answered
        self.cells = 0                                  # setting x cell pairs that had to be tested one by one
        self.moments = 0

    # ------------------------------------------------------------------ one day
    def run_day(self, f):
        with torch.no_grad():
            return self._run_day(f)

    def _run_day(self, f):
        dev, tf, dt = self.dev, self.tf, self.dt
        off = np.asarray(f["off"], dtype=np.int64)
        W, N = len(off) - 1, int(off[-1])
        starts = np.asarray(f["starts"], dtype=np.float64)
        self.n_windows += W
        self.n_days += 1
        self.moments += N
        if W:
            self.t_first = starts[0] if self.t_first is None else self.t_first
            self.t_last = starts[-1] + tf * 60
        if not W or not N:
            return W
        g = lambda k: torch.as_tensor(np.asarray(f[k]), dtype=dt, device=dev)
        x, sig, spot, imp = g("x"), g("sig"), g("spot"), g("imp")
        ask_u, ask_d, liq_u, liq_d, rsi, hag, har = g("ask_u"), g("ask_d"), g("liq_u"), g("liq_d"), g("rsi"), g("hag"), g("har")
        tsec64 = torch.as_tensor(np.asarray(f["tsec"]), dtype=torch.float64, device=dev)
        win = torch.repeat_interleave(torch.arange(W, device=dev), torch.as_tensor(np.diff(off), device=dev))   # each cell's window
        left64 = float(tf * 60) - tsec64                                      # seconds left, as the bot's gate sees them
        ready = torch.as_tensor(np.asarray(f["ready"]), dtype=torch.float64, device=dev)[win]
        guard = float(f["meta"].get("opts", {}).get("end_guard_s", 5.0))
        valid = (torch.isfinite(x) & (sig > 0) & torch.isfinite(ask_u) & torch.isfinite(ask_d) & torch.isfinite(imp)
                 & (tsec64 >= ready) & (left64 > guard))
        if f.get("_adx_min") is not None and "adx" in f:
            adx_v = g("adx")
            valid = valid & ~(adx_v < float(f["_adx_min"]))
        drv = g("drv") if (f.get("_use_drift") and "drv" in f) else None
        held = {"x": x, "sig": sig, "spot": spot, "imp": imp, "ask_u": ask_u, "ask_d": ask_d, "liq_u": liq_u, "liq_d": liq_d,
                "rsi": rsi, "hag": hag, "har": har}
        if self.whole:                                  # the regular check ends where the pass stops publishing its context
            gone = self.walk.day(f, dict(held, te=tsec64))                       # the walk reads these same arrays: no second copy
            valid = valid & (tsec64 < torch.as_tensor(gone, dtype=torch.float64, device=dev)[win])

        def C(k):                                       # any laid-out input by name, for every cell of the day (put on the device once)
            if k not in held:
                held[k] = self.walk.d[k] if (self.whole and torch.is_tensor(self.walk.d.get(k))) else g(k)
            return held[k]
        left, tsec = left64.to(dt), tsec64.to(dt)
        wleft = wake_left(torch.as_tensor(np.asarray(f["src"]), device=dev) if "src" in f else None, left,
                          bool((f["meta"].get("opts") or {}).get("wake_book")) if isinstance(f.get("meta"), dict) else False)
        root_tau = left.clamp(min=0.5).sqrt()
        D = self._day(f, W, N, tsec64)
        for a, b in self.groups:
            ids = self.order[a:b]
            sx, mo = float(self.grid["sigma_x"][ids[0]]), float(self.grid["max_odds_cents"][ids[0]]) / 100.0
            # --- every cell's chance, side and price for this lot of settings (bot/indicators.py fair_prob_up, decide_ev)
            s_eff = sig * sx
            if drv is not None:
                tau = left.clamp(min=0.5)
                mu = torch.where(drv != 0.0, (drv - 0.5 * s_eff * s_eff) * tau, torch.zeros_like(tau))
                p_up = 0.5 * torch.erfc(-((x + mu) / (s_eff * root_tau)) / math.sqrt(2.0))
            else:
                p_up = 0.5 * torch.erfc(-(x / (s_eff * root_tau)) / math.sqrt(2.0))
            ev_u, ev_d = p_up - ask_u, (1.0 - p_up) - ask_d
            base = valid
            if mo > 0:                                                        # max odds: only a side priced at or under it
                up_ok, dn_ok = ask_u <= mo, ask_d <= mo
                up = (up_ok & ~dn_ok) | (~(dn_ok & ~up_ok) & (ev_u >= ev_d))
                base = valid & (up_ok | dn_ok)
            else:
                up = ev_u >= ev_d                                             # the better edge; a tie goes to UP
            A = {"up": up, "p": torch.where(up, p_up, 1.0 - p_up), "ev": torch.where(up, ev_u, ev_d), "price": torch.where(up, ask_u, ask_d),
                 "left": left, "tsec": tsec, "imp": torch.where(up, imp, -imp), "spot": spot, "vm": spot * s_eff * math.sqrt(IMPULSE_S),
                 "streak": torch.where(up, hag, har), "rsi": rsi}
            A["liq_usd"] = torch.where(up, liq_u, liq_d) * A["price"]
            A["wleft"] = wleft
            more_numbers(A, C, up)
            del p_up, ev_u, ev_d
            # --- drop the cells that fail for even the most lenient of these settings
            loose, varying = base, []
            for name, _, widest in TESTS:
                vals = self.grid[name][ids]
                lo, hi = float(vals.min()), float(vals.max())
                if lo == hi:
                    loose = loose & passes(name, A, lo)
                else:
                    varying.append(name)
                    if widest is not None:
                        loose = loose & passes(name, A, widest(lo, hi))
            self.elements += len(ids) * N
            cand = torch.nonzero(loose).squeeze(1)                            # the cells left, in order of window then time
            if not cand.numel():
                if self.whole:                                                # no regular bet anywhere: the rest of the bot still runs
                    step = min(4096, self._walk_room(ids, self._room()))
                    for c0 in range(0, len(ids), step):
                        ids_c = ids[c0:c0 + step]
                        zh = torch.zeros(len(ids_c), W, dtype=torch.bool, device=dev)
                        self.walk.chunk(ids_c, torch.as_tensor(ids_c, device=dev), zh, torch.zeros(len(ids_c), W, dtype=torch.long, device=dev), A, sx, mo, D)
                continue
            wc = win[cand]
            cnt = torch.bincount(wc, minlength=W)
            pos = torch.arange(cand.numel(), device=dev) - (torch.cumsum(cnt, 0) - cnt)[wc]
            need = sorted({k for name, reads, _ in TESTS if name in varying for k in reads})
            packs = []                                                        # (windows, their candidates as a table, ...)
            for wb in _buckets(cnt.cpu().numpy()):
                wb_t = torch.as_tensor(wb, device=dev)
                row = torch.full((W,), -1, dtype=torch.long, device=dev)
                row[wb_t] = torch.arange(len(wb), device=dev)
                r = row[wc]
                sel = r >= 0
                cix = torch.full((len(wb), int(cnt[wb_t].max())), N, dtype=torch.long, device=dev)   # N: no cell (padding)
                cix[r[sel], pos[sel]] = cand[sel]
                cc = cix.clamp(max=N - 1)
                packs.append((wb_t, cix, cix < N, {k: A[k][cc] for k in need}))
            # --- the settings, as many at a time as memory lets: the first candidate where all of a setting's conditions hold
            widest_pack = max(pk[1].numel() for pk in packs)
            per = 3 + (x.element_size() if ("impulse_min_bps" in varying or "impulse_vol_mult" in varying) else 0)
            mem = self._room()
            chunk = max(1, min(int(mem // (widest_pack * per)), int(mem // (W * 600))))
            if self.whole:
                chunk = max(1, min(chunk, self._walk_room(ids, mem)))
            for c0 in range(0, len(ids), chunk):
                ids_c = ids[c0:c0 + chunk]
                sl = torch.as_tensor(ids_c, device=dev)
                has = torch.zeros(len(ids_c), W, dtype=torch.bool, device=dev)
                kf = torch.zeros(len(ids_c), W, dtype=torch.long, device=dev)
                for wb_t, cix, real, Ac in packs:
                    cond = None
                    for name in varying:
                        c = passes(name, Ac, self.P[name][sl].view(-1, 1, 1))
                        cond = c if cond is None else cond.logical_and_(c)
                    cond = real.unsqueeze(0).expand(len(ids_c), -1, -1) if cond is None else cond.logical_and_(real)
                    k = cond.to(torch.uint8).argmax(dim=2)                    # the first one (argmax returns the first of equals)
                    has[:, wb_t] = cond.any(dim=2)
                    kf[:, wb_t] = cix[torch.arange(len(wb_t), device=dev).view(1, -1), k]
                    self.cells += len(ids_c) * cix.numel()
                    del cond
                kf.clamp_(max=N - 1)
                self._money(D, ids_c, sl, has, kf, A["up"][kf], A["price"][kf], A["p"][kf])
                if self.whole:
                    self.walk.chunk(ids_c, sl, has, kf, A, sx, mo, D)
        return W

    def _walk_room(self, ids, mem):
        """How many settings the walk can take at once: each is held against a window's passes and its look-window moments
        (the widest such table), and one with the underdog engine on against every moment of a window, since that engine
        cannot use the fast search."""
        d = self.walk.d
        per = d["most"] * 96
        if float(np.max(self.grid["underdog_on"][ids])) > 0:
            per += d["most_e"] * 24
        return max(1, int(mem // per))

    def _room(self):
        """Bytes a chunk of settings may take: --mem-gb, or on a GPU 60% of what is free at this point."""
        if not self.mem_auto:
            return self.mem
        try:
            free = torch.cuda.mem_get_info(self.dev)[0] + torch.cuda.memory_reserved(self.dev) - torch.cuda.memory_allocated(self.dev)
            return max(2 ** 28, 0.6 * free)
        except Exception:
            return self.mem

    def _day(self, f, W, N, tsec64):
        """What the money part needs of a day: results, the book's asks over time, the live copy's delays."""
        dev, tf = self.dev, self.tf
        lat, exc = self.cfg["latency"], self.cfg["exchange"]
        starts = np.asarray(f["starts"], dtype=np.float64)
        boff = np.asarray(f["boff"], dtype=np.int64)
        D = {"W": W, "N": N, "M": int(boff[-1]), "tsec": tsec64, "starts": starts, "slugs": f["slugs"]}
        bwin = np.repeat(np.arange(W, dtype=np.float64), np.diff(boff))
        D["bkey"] = torch.as_tensor(bwin * KEY + np.asarray(f["bt"], dtype=np.float64), dtype=torch.float64, device=dev)
        D["b_au"] = torch.as_tensor(np.asarray(f["b_au"]), dtype=self.dt, device=dev)
        D["b_ad"] = torch.as_tensor(np.asarray(f["b_ad"]), dtype=self.dt, device=dev)
        D["blo"] = torch.as_tensor(boff[:-1], device=dev).view(1, W)
        D["bhi"] = torch.as_tensor(boff[1:] - 1, device=dev).view(1, W)
        win_bot = torch.as_tensor(np.asarray(f["win_bot"]), device=dev).view(1, W)
        win_mkt = torch.as_tensor(np.asarray(f["win_mkt"]), device=dev).view(1, W)
        D["known"] = win_bot >= 0
        D["up_bot"] = win_bot == 1                                            # the bot's own rule: paper is booked on it
        D["up_mkt"] = torch.where(win_mkt >= 0, win_mkt, win_bot) == 1        # the market's result: a live wallet is paid on it
        D["wkey"] = (torch.arange(W, device=dev, dtype=torch.float64) * KEY).view(1, W)
        tries = 1 + int(self.cfg.get("retries", 4))
        rng = np.random.default_rng([self.seed, int(starts[0])])              # the same luck for every setting
        u = rng.random((W, tries))
        trip = (float(self.cfg["think"]["order_us"]) / 1e6
                + (float(lat["net_out_ms"]) + float(lat["front_ms"]) + float(lat["taker_hold_ms"])) / 1000.0)
        D["delay"] = torch.as_tensor(np.stack([trip + wait_seconds(lat, tf, u[:, a], again=a > 0) for a in range(tries)], axis=1),
                                     dtype=torch.float64, device=dev)         # [W, tries] seconds from send to match
        D["back"] = float(lat["net_back_ms"]) / 1000.0 + RETRY_GAP_S
        D["at_send"] = str(exc.get("match_book", "match")) == "send"          # the moving_book part off: the price is the one it was sent at
        rate = 0.0
        for when, rr in sorted((_ts(a_), float(b_)) for a_, b_ in exc.get("fee_schedule", [])):
            if float(starts[0]) >= when:
                rate = rr
        D["fee_rate"] = rate
        tr = np.ones(W, dtype=bool) if self.train_until is None else (starts < self.train_until)
        D["train"] = torch.as_tensor(tr.astype(np.float64), device=dev).view(1, W)
        D["train_list"] = tr.tolist()
        return D

    # ------------------------------------------------------------------ fills and money
    def _money(self, D, ids, sl, has, kf, up, price, prob):
        dev, W = self.dev, D["W"]
        n, end = len(ids), float(self.tf * 60)
        has = has & D["known"]
        won_p = has & (up == D["up_bot"])
        r_p = torch.where(won_p, 1.0 / price.clamp(min=1e-6) - 1.0, torch.full_like(price, -1.0))
        # --- the live copy, quickly: matched after the trip, the hold and a measured wait, at the best ask of that moment

        def ask_at(t):                                                        # [n, W] seconds into each window -> the side's ask then
            k = torch.searchsorted(D["bkey"], D["wkey"] + t.clamp(max=KEY - 1.0), right=True) - 1
            k = torch.minimum(torch.maximum(k, D["blo"]), D["bhi"]).clamp(min=0, max=max(0, D["M"] - 1))
            return torch.where(up, D["b_au"][k], D["b_ad"][k])

        cap_c, slip = self.P["cap_cents"][sl], self.P["live_slip"][sl]
        cap_c = torch.where((cap_c > 0) | (slip <= 0), cap_c, torch.round(slip * 10000.0) / 100.0)     # the bot: a cap of 0 falls back to live.max_slippage
        cap = (cap_c / 100.0).view(n, 1)
        t_send = torch.where(has, D["tsec"][kf], torch.zeros((), dtype=torch.float64, device=dev))
        lim = price + cap
        active, filled = has.clone(), torch.zeros_like(has)
        px_l = torch.zeros_like(price)
        n_try = torch.zeros(n, W, dtype=torch.int32, device=dev)
        for a in range(D["delay"].shape[1]):
            t_match = t_send + D["delay"][:, a].view(1, W)
            in_time = t_match < end
            am = ask_at(t_send if D["at_send"] else t_match)
            n_try += active
            hit = active & in_time & (am <= lim + 1e-6)
            px_l = torch.where(hit, am, px_l)
            filled |= hit
            active &= ~hit & in_time
            t_send = t_match + D["back"]                                      # the refusal comes back; the copy prices again and resends
            lim = ask_at(t_send) + cap
            active &= t_send < end
        fee = D["fee_rate"] * (1.0 - px_l)                                    # per dollar staked: shares x rate x p x (1 - p)
        won_l = filled & (up == D["up_mkt"])
        r_l = torch.where(won_l, 1.0 / px_l.clamp(min=1e-6) - 1.0, torch.full_like(px_l, -1.0)) - fee
        # --- the balances: every bet stakes stake_pct of what the account holds then
        stake = (self.P["stake_pct"][sl] / 100.0).double().view(n, 1)
        peak_x, floor_x = self.P["peak_x"][sl].double(), self.P["floor_x"][sl].double()
        cycles = peak_x > 0
        tr = D["train"]
        for who, bet, r in (("paper", has, r_p), ("live", filled, r_l)):
            A = self.acc[who]
            b, r = bet.double(), r.double()
            step = (stake * r * b).clamp(min=-0.999999)                       # the balance is multiplied by 1 + step each window
            lg = torch.log1p(step)
            for key, v in (("bets", b), ("wins", b * (r > 0)), ("sum_r", b * r), ("n_tr", b * tr), ("r_tr", b * r * tr), ("g_tr", lg * tr),
                           ("n_te", b * (1.0 - tr)), ("r_te", b * r * (1.0 - tr)), ("g_te", lg * (1.0 - tr))):
                A[key][sl] += v.sum(dim=1)
            if not bool(cycles.any()):                                        # no withdrawals: the whole day at once
                cum = torch.cumsum(lg, dim=1)
                bal0 = A["bal"][sl].view(n, 1)
                path = bal0 * torch.exp(cum)                                  # the balance after each window
                st = stake * bal0 * torch.exp(cum - lg) * b                   # each bet's stake
                A["staked"][sl] += st.sum(dim=1)
                A["result"][sl] += (st * r).sum(dim=1)
                top = torch.maximum(A["peak"][sl].view(n, 1), torch.cummax(path, dim=1).values)
                A["mdd"][sl] = torch.maximum(A["mdd"][sl], (1.0 - path / top).max(dim=1).values)
                A["bal"][sl], A["peak"][sl] = path[:, -1], top[:, -1]
                continue
            bal, top, mdd = A["bal"][sl], A["peak"][sl], A["mdd"][sl]         # withdraw-at-a-peak cycles: window after window
            add = {k: torch.zeros(n, dtype=torch.float64, device=dev) for k in ("staked", "result", "taken", "put", "blown", "cyc", "net_tr", "net_te")}
            one = torch.ones(n, dtype=torch.float64, device=dev)
            for w in range(W):
                st = stake[:, 0] * bal * b[:, w]
                add["staked"] += st
                add["result"] += st * r[:, w]
                bal = bal * (1.0 + step[:, w])
                hit_top = cycles & (bal >= peak_x)                            # withdraw down to the start
                hit_low = cycles & (bal < floor_x)                            # blown: refill to the start
                out_w, in_w = torch.where(hit_top, bal - 1.0, 0.0 * one), torch.where(hit_low, 1.0 - bal, 0.0 * one)
                add["taken"] += out_w
                add["put"] += in_w
                add["net_tr" if D["train_list"][w] else "net_te"] += out_w - in_w
                add["cyc"] += hit_top
                add["blown"] += hit_low
                again = hit_top | hit_low
                bal = torch.where(again, one, bal)
                top = torch.where(again, one, torch.maximum(top, bal))
                mdd = torch.maximum(mdd, 1.0 - bal / top)
            A["bal"][sl], A["peak"][sl], A["mdd"][sl] = bal, top, mdd
            for k, v in add.items():
                A[k][sl] += v
        if self.collect is not None and np.isin(ids, self.collect).any():
            rows = np.flatnonzero(np.isin(ids, self.collect))
            rt = torch.as_tensor(rows, device=dev)
            cols = [v[rt].cpu().numpy() for v in (has, up, price, prob, filled, px_l, n_try, r_p, r_l, D["tsec"][kf])]
            for j, s in enumerate(ids[rows]):
                for w in np.flatnonzero(cols[0][j]):
                    self.bets.append({"setting": int(s), "slug": str(D["slugs"][w]), "start": float(D["starts"][w]),
                                      "side": "UP" if cols[1][j, w] else "DOWN", "price": round(float(cols[2][j, w]), 4),
                                      "chance": round(float(cols[3][j, w]), 4), "entry_s": round(float(cols[9][j, w]), 3),
                                      "paper_r": round(float(cols[7][j, w]), 7), "live_filled": bool(cols[4][j, w]),
                                      "live_price": round(float(cols[5][j, w]), 4) if cols[4][j, w] else "",
                                      "live_tries": int(cols[6][j, w]), "live_r": round(float(cols[8][j, w]), 7) if cols[4][j, w] else ""})

    # ------------------------------------------------------------------ what came out
    def results(self):
        """{column: array of S}: each setting's values, then its results on paper and live."""
        out = {k: np.asarray(v) for k, v in self.grid.items() if not k.startswith("_")}
        days = max(1e-9, ((self.t_last or 0) - (self.t_first or 0)) / 86400.0)
        if self.walk is not None:
            if not getattr(self, "_walk_done", False):
                self.walk.finish()
                self._walk_done = True
            out.update(self.walk.results())
        for who in ("paper", "live"):
            A = {k: v.cpu().numpy() for k, v in self.acc[who].items()}
            n = np.maximum(A["bets"], 1e-12)
            out[f"{who}_bets"], out[f"{who}_won"] = A["bets"], A["wins"]
            out[f"{who}_avg_r"] = np.where(A["bets"] > 0, A["sum_r"] / n, 0.0)
            out[f"{who}_per_dollar"] = np.where(A["staked"] > 0, A["result"] / np.maximum(A["staked"], 1e-12), 0.0)
            out[f"{who}_growth"] = np.exp(A["g_tr"] + A["g_te"])
            out[f"{who}_worst_drop"] = A["mdd"]
            out[f"{who}_train_bets"], out[f"{who}_test_bets"] = A["n_tr"], A["n_te"]
            out[f"{who}_train_avg_r"] = np.where(A["n_tr"] > 0, A["r_tr"] / np.maximum(A["n_tr"], 1e-12), 0.0)
            out[f"{who}_test_avg_r"] = np.where(A["n_te"] > 0, A["r_te"] / np.maximum(A["n_te"], 1e-12), 0.0)
            out[f"{who}_train_growth"], out[f"{who}_test_growth"] = np.exp(A["g_tr"]), np.exp(A["g_te"])
            out[f"{who}_withdrawals"], out[f"{who}_blown"] = A["cyc"], A["blown"]
            out[f"{who}_starts_a_day"] = (A["taken"] - A["put"]) / days               # starts taken out, less starts put back in, a day
            cut = self.t_last if self.train_until is None else min(max(self.train_until, self.t_first or 0), self.t_last or 0)
            out[f"{who}_train_starts_a_day"] = A["net_tr"] / max(1e-9, ((cut or 0) - (self.t_first or 0)) / 86400.0)
            out[f"{who}_test_starts_a_day"] = A["net_te"] / max(1e-9, ((self.t_last or 0) - (cut or 0)) / 86400.0)
        return out


def _ts(text):
    from sim_clock import parse_time
    return parse_time(text)


def rank_corr(a, b):
    """Spearman's rank correlation of two columns (do the settings that did well in one do well in the other?)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[ok])).astype(np.float64), np.argsort(np.argsort(b[ok])).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")
