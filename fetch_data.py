"""Integrated data store, raw-to-array preparer, Telonex downloader, and GTD-main secret guard."""
"""The prepared data, as the simulator reads it (sim_prepare.py writes it; nothing here knows Telonex's own columns).

<data>/catalog.json                 every window's market: slug, tf, start, end, ids, tokens, winner
<data>/binance/<day>/*.npy          Binance trades: t_ex, t_rx (microseconds), px, qty, bm (buyer is maker),
                                      tid (Binance's own trade id; -1 where the files had none; from 1.6)
<data>/binance_q/<day>/*.npy        Binance best bid/ask (optional): t_ex, t_rx, bid, ask,
                                      bq, aq (the sizes there; NaN where the files had none; from 1.6)
<data>/oracle/<day>/*.npy           the settlement price's ticks: t_src, t_rx, px
<data>/pm/<slug>.npz                one market, both tokens (u_ = Up, d_ = Down):
                                      *_bt_ex, *_bt_rx        book rows' times
                                      *_bp, *_bs, *_ap, *_as  (rows x levels) bid/ask prices and sizes, best first, NaN past the end
                                      *_tt_ex, *_tt_rx, *_tp, *_ts, *_td   trades: times, price, size, taker's side (+1 buy, -1 sell, 0 unknown)
The .npy folders are memory-mapped, so many runs on one box share one copy in memory.
"""
import bisect
import collections
import hashlib
import json
import os

import numpy as np

from sim_clock import day_of

SERIES = {("BTC", 15): "10192", ("BTC", 5): "10684", ("ETH", 15): "10191", ("ETH", 5): "10683",
          ("SOL", 15): "10423", ("SOL", 5): "10686", ("XRP", 15): "10422", ("XRP", 5): "10685"}


class DataError(Exception):
    pass


def save_arrays(folder, **arrays):
    os.makedirs(folder, exist_ok=True)
    for name, arr in arrays.items():
        tmp = os.path.join(folder, name + ".tmp.npy")
        np.save(tmp, np.ascontiguousarray(arr))
        os.replace(tmp, os.path.join(folder, name + ".npy"))


def load_arrays(folder, names, optional=()):
    out = {}
    for n in names:
        p = os.path.join(folder, n + ".npy")
        if not os.path.exists(p):
            return None
        out[n] = np.load(p, mmap_mode="r")
    for n in optional:                                 # data prepared before these were kept simply has none
        p = os.path.join(folder, n + ".npy")
        if os.path.exists(p):
            out[n] = np.load(p, mmap_mode="r")
    return out


class Market:
    __slots__ = ("slug", "tf", "start", "end", "id", "cid", "up", "down", "winner", "asset", "resolve_at", "extra")

    def __init__(self, d):
        self.slug = d["slug"]
        self.tf = int(d["tf"])
        self.start = float(d["start"])
        self.end = float(d["end"])
        h = hashlib.sha256(self.slug.encode()).hexdigest()
        self.id = str(d.get("id") or int(h[:8], 16) % 9_000_000 + 1_000_000)
        self.cid = str(d.get("cid") or "0x" + hashlib.sha256(("condition:" + self.slug).encode()).hexdigest())
        self.up = str(d["up"])
        self.down = str(d["down"])
        self.winner = d.get("winner")                  # "UP" | "DOWN" | None (not known: worked out from its last prices)
        self.asset = d.get("asset", "BTC")
        self.resolve_at = None
        self.extra = d


class Side:
    """One token's recorded book and trades."""
    __slots__ = ("bt_ex", "bt_rx", "bp", "bs", "ap", "as_", "tt_ex", "tt_rx", "tp", "ts", "td", "n", "levels")

    def __init__(self, z, p):
        self.bt_ex = z[p + "bt_ex"]
        self.bt_rx = z[p + "bt_rx"]
        self.bp, self.bs, self.ap, self.as_ = z[p + "bp"], z[p + "bs"], z[p + "ap"], z[p + "as"]
        self.tt_ex, self.tt_rx = z[p + "tt_ex"], z[p + "tt_rx"]
        self.tp, self.ts, self.td = z[p + "tp"], z[p + "ts"], z[p + "td"]
        self.n = len(self.bt_ex)
        self.levels = self.bp.shape[1] if self.bp.ndim == 2 else 0

    @classmethod
    def made(cls, like, bt_ex, bt_rx, bp, bs, ap, as_):
        """A Side with these book rows and `like`'s trades."""
        s = cls.__new__(cls)
        s.bt_ex, s.bt_rx, s.bp, s.bs, s.ap, s.as_ = bt_ex, bt_rx, bp, bs, ap, as_
        s.tt_ex, s.tt_rx, s.tp, s.ts, s.td = like.tt_ex, like.tt_rx, like.tp, like.ts, like.td
        s.n = len(bt_ex)
        s.levels = bp.shape[1] if bp.ndim == 2 else 0
        return s

    def row_at(self, t_us):
        """Index of the book in force at exchange time t (microseconds); -1 before the first."""
        return int(np.searchsorted(self.bt_ex, t_us, side="right")) - 1

    def book(self, i):
        """(bids, asks) of row i as lists of (price, size), best first."""
        if i < 0 or i >= self.n:
            return [], []
        bp, bs, ap, as_ = self.bp[i], self.bs[i], self.ap[i], self.as_[i]
        if bs.dtype == np.float64:                     # 8-byte data: the sizes as recorded (prices sit on a grid of 4 decimals at most)
            bids = [(round(p, 6), s) for p, s in zip(bp.tolist(), bs.tolist()) if p == p and s > 0]
            asks = [(round(p, 6), s) for p, s in zip(ap.tolist(), as_.tolist()) if p == p and s > 0]
            return bids, asks
        bids = [(round(p, 6), round(s, 4)) for p, s in zip(bp.tolist(), bs.tolist()) if p == p and s > 0]
        asks = [(round(p, 6), round(s, 4)) for p, s in zip(ap.tolist(), as_.tolist()) if p == p and s > 0]
        return bids, asks                              # rounded: the arrays hold 4-byte numbers (0.39 reads as 0.38999998...)


def first_small_tick(side, receive_time=True):
    """When the top of a token's recorded book is first past Polymarket's tick limits (an ask under 0.04, a bid over 0.96):
    the row's own time in unix seconds (as recorded: no feed offset), inf when never. From then on the token's tick is
    0.001 (services: the tick_size_change message, /tick-size; features: the look that message wakes)."""
    if side is None or not side.n:
        return float("inf")
    ask = np.asarray(side.ap[:, 0], dtype=np.float64)
    past = (ask > 0) & (ask < 0.04 - 1e-9)
    if side.levels:
        past = past | (np.asarray(side.bp[:, 0], dtype=np.float64) > 0.96 + 1e-9)
    if not past.any():
        return float("inf")
    key = side.bt_rx if receive_time else side.bt_ex
    return float(key[int(np.argmax(past))]) / 1e6


def _wide(a, levels):
    """(rows x levels) with NaN columns added up to `levels`."""
    if a.ndim != 2 or a.shape[1] >= levels:
        return np.asarray(a)
    out = np.full((a.shape[0], levels), np.nan, dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


def mirror_price(p):
    """A price of one outcome seen from the other: 1 - p, on the grid of 4 decimals (NaN stays NaN)."""
    return np.round(1.0 - np.asarray(p, dtype=np.float64), 4).astype(p.dtype)


def one_book(u, d):
    """(2.2, feeds.one_book) Polymarket keeps ONE book per market: a bid for Up at 0.53 is an ask for Down at 0.47. A
    recording has a row per outcome for the same change, and the two can be out of step (one a little later, one
    missing). This gives each outcome the book as the market had it: the latest row to ARRIVE of either recording, the
    other outcome's seen through the mirror (its asks at p are bids here at 1 - p, its bids are asks; sizes as they
    are; best first stays best first). A row that changes nothing (the other recording's own copy of a change already
    in) is left out. Trades stay each outcome's own.
    Two recordings that are exact mirrors in step come back as they were (rows that change nothing apart).
    -> (Up's Side, Down's Side): the same row times in both, and each the mirror of the other."""
    out = []
    for own, oth in ((u, d), (d, u)):
        L = max(own.levels, oth.levels)
        rx = np.concatenate([np.asarray(own.bt_rx), np.asarray(oth.bt_rx)])
        ex = np.concatenate([np.asarray(own.bt_ex), np.asarray(oth.bt_ex)])
        bp = np.concatenate([_wide(own.bp, L), mirror_price(_wide(oth.ap, L))])
        bs = np.concatenate([_wide(own.bs, L), _wide(oth.as_, L).astype(own.bs.dtype, copy=False)])
        ap = np.concatenate([_wide(own.ap, L), mirror_price(_wide(oth.bp, L))])
        as_ = np.concatenate([_wide(own.as_, L), _wide(oth.bs, L).astype(own.as_.dtype, copy=False)])
        order = np.argsort(rx, kind="stable")              # by arrival; on a tie its own row first
        rx, ex, bp, bs, ap, as_ = rx[order], ex[order], bp[order], bs[order], ap[order], as_[order]
        if len(rx) > 1:

            def same(a):                                   # is each row what the row before it is (NaN equal to NaN)
                x, y = a[1:], a[:-1]
                return np.all((x == y) | ((x != x) & (y != y)), axis=1)
            keep = np.r_[True, ~(same(bp) & same(bs) & same(ap) & same(as_))]
            rx, ex, bp, bs, ap, as_ = rx[keep], ex[keep], bp[keep], bs[keep], ap[keep], as_[keep]
        out.append(Side.made(own, np.maximum.accumulate(ex) if len(ex) else ex, rx, bp, bs, ap, as_))
    return out[0], out[1]


def one_book_of(feeds):
    """feeds.one_book: "auto" (as it comes): on when feeds.changes_per is "market"; "on" / "off": whatever that is."""
    v = (feeds or {}).get("one_book", "auto")
    if isinstance(v, str):
        v = v.strip().lower()
        if v in ("auto", ""):
            return str((feeds or {}).get("changes_per", "token")).strip().lower() == "market"
        return v in ("true", "on", "yes", "1")
    return bool(v)


class Store:
    def __init__(self, folder, one_book=False):
        self.folder = folder
        self.one_book = bool(one_book)                 # (2.2) each market's two recordings read as one book (one_book())
        path = os.path.join(folder, "catalog.json")
        if not os.path.exists(path):
            raise DataError(f"no catalog.json in {folder}: run sim_prepare.py first (or sim_check.py for made-up data)")
        cat = json.load(open(path, encoding="utf-8"))
        self.info = {k: v for k, v in cat.items() if k != "markets"}
        self.markets = [Market(d) for d in cat["markets"]]
        self.markets.sort(key=lambda m: (m.tf, m.start))
        self.by_slug = {m.slug: m for m in self.markets}
        self.by_token = {}
        self.by_cid = {}
        self.by_tf = collections.defaultdict(list)
        for m in self.markets:
            self.by_token[m.up] = (m, "u")
            self.by_token[m.down] = (m, "d")
            self.by_cid[m.cid.lower()] = m
            self.by_tf[m.tf].append(m)
        self._starts = {tf: [m.start for m in ms] for tf, ms in self.by_tf.items()}
        self._mkt = collections.OrderedDict()
        self._days = {}
        self._candles = {}

    # --- markets
    def market_at(self, tf, ts):
        ms, st = self.by_tf.get(tf) or [], self._starts.get(tf) or []
        i = bisect.bisect_right(st, ts) - 1
        if i >= 0 and ms[i].start <= ts < ms[i].end:
            return ms[i]
        return None

    def markets_from(self, tf, ts, n):
        """The window in force at ts and the next ones, at most n."""
        ms, st = self.by_tf.get(tf) or [], self._starts.get(tf) or []
        i = max(0, bisect.bisect_right(st, ts) - 1)
        out = [m for m in ms[i:i + n + 2] if m.end > ts]
        return out[:n]

    def market_data(self, slug):
        z = self._mkt.get(slug)
        if z is not None:
            self._mkt.move_to_end(slug)
            return z
        p = os.path.join(self.folder, "pm", slug + ".npz")
        if not os.path.exists(p):
            return None
        raw = np.load(p)
        z = {"u": Side(raw, "u_"), "d": Side(raw, "d_")}
        if self.one_book:
            z["u"], z["d"] = one_book(z["u"], z["d"])
        self._mkt[slug] = z
        while len(self._mkt) > int(os.environ.get("POB_MARKET_CACHE", "3")):
            self._mkt.popitem(last=False)
        return z

    def first_times(self, slug, key):
        """The first book row's time of each token, reading only that column."""
        p = os.path.join(self.folder, "pm", slug + ".npz")
        if not os.path.exists(p):
            return []
        if self.one_book:
            z = self.market_data(slug)
            return [float(getattr(s, key)[0]) for s in (z["u"], z["d"]) if s.n]
        with np.load(p) as raw:
            cols = [raw[o + "_" + key] for o in ("u", "d")]
        return [float(c[0]) for c in cols if len(c)]

    def side(self, token):
        hit = self.by_token.get(str(token))
        if not hit:
            return None, None
        m, o = hit
        z = self.market_data(m.slug)
        return m, (z[o] if z else None)

    # --- day files
    def _day(self, kind, day, names, optional=()):
        key = (kind, day)
        if key not in self._days:
            self._days[key] = load_arrays(os.path.join(self.folder, kind, day), names, optional)
            if len(self._days) > 12:
                self._days.pop(next(iter(self._days)))
        return self._days[key]

    def binance(self, day):
        return self._day("binance", day, ("t_ex", "t_rx", "px", "qty", "bm"), ("tid",))

    def binance_q(self, day):
        return self._day("binance_q", day, ("t_ex", "t_rx", "bid", "ask"), ("bq", "aq"))

    def oracle(self, day):
        return self._day("oracle", day, ("t_src", "t_rx", "px"))

    def has_day(self, kind, day):
        return os.path.isdir(os.path.join(self.folder, kind, day))

    # --- candles from the trades (what Binance's own candles are made of)
    def minute_candles(self, day):
        """(open_ms, o, h, l, c, v) arrays of the day's 1-minute candles, from its trades' exchange times."""
        if day in self._candles:
            return self._candles[day]
        b = self.binance(day)
        if b is None or len(b["t_ex"]) == 0:
            self._candles[day] = None
            return None
        t = np.asarray(b["t_ex"]) // 60_000_000
        px, qty = np.asarray(b["px"]), np.asarray(b["qty"])
        order = np.argsort(t, kind="stable")
        t, px, qty = t[order], px[order], qty[order]
        mins, first = np.unique(t, return_index=True)
        last = np.r_[first[1:], len(t)] - 1
        out = (mins * 60_000, px[first], np.maximum.reduceat(px, first), np.minimum.reduceat(px, first), px[last],
               np.add.reduceat(qty, first))
        self._candles[day] = out
        if len(self._candles) > 6:
            self._candles.pop(next(iter(self._candles)))
        return out

    def candles(self, interval_s, upto_ts, limit):
        """Closed candles of interval_s that ended at or before upto_ts, newest last, at most limit, as dicts."""
        need_from = upto_ts - (limit + 2) * interval_s
        rows = []
        d = day_of(need_from)
        days = []
        t = need_from
        while t <= upto_ts + 86400:
            dd = day_of(t)
            if dd not in days:
                days.append(dd)
            if dd == day_of(upto_ts):
                break
            t += 86400
        for dd in days:
            c = self.minute_candles(dd)
            if c is None:
                continue
            om, o, h, l, cl, v = c
            sel = (om >= need_from * 1000 - 60_000) & (om + 60_000 <= upto_ts * 1000)
            for i in np.flatnonzero(sel):
                rows.append((int(om[i]), float(o[i]), float(h[i]), float(l[i]), float(cl[i]), float(v[i])))
        if interval_s != 60:
            step = int(interval_s * 1000)
            agg = collections.OrderedDict()
            for om, o, h, l, cl, v in rows:
                k = om - om % step
                a = agg.get(k)
                if a is None:
                    agg[k] = [k, o, h, l, cl, v]
                else:
                    a[2], a[3], a[4], a[5] = max(a[2], h), min(a[3], l), cl, a[5] + v
            rows = [tuple(a) for a in agg.values() if a[0] + step <= upto_ts * 1000]
        rows = rows[-limit:]
        step_ms = int(interval_s * 1000)
        return [{"openTime": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5],
                 "closeTime": r[0] + step_ms - 1} for r in rows]

    def price_at(self, ts):
        """Binance's last trade price at or before ts (exchange time), or None."""
        b = self.binance(day_of(ts))
        if b is None:
            return None
        i = int(np.searchsorted(b["t_ex"], int(ts * 1e6), side="right")) - 1
        return float(b["px"][i]) if i >= 0 else None

    def move_over(self, ts, window_s):
        """|BTC's move| over the window_s before ts, from Binance trades; 0 when not known."""
        a, b = self.price_at(ts - window_s), self.price_at(ts)
        return abs(b - a) if a and b else 0.0

    def span(self):
        days = sorted(d for d in os.listdir(os.path.join(self.folder, "binance"))) if os.path.isdir(os.path.join(self.folder, "binance")) else []
        return days


# ==== prepare
"""Raw downloads -> the prepared data the simulator reads (see store.py for its layout).

Raw files are found by folder, not by file name; each may be .parquet, .csv or .csv.gz (a CSV with a header line),
so recordings from any vendor, or your own recorder's, go in the same way:
  <raw>/binance/trades/<symbol>/*                  Binance trades
  <raw>/binance/quotes/<symbol>/*                  Binance best bid/ask (optional)
  <raw>/polymarket/crypto_prices/<anything>/*      the settlement price's ticks
  <raw>/polymarket/<book channel>/<slug>/<Up|Down>/*   book snapshots (book_snapshot_5 / _25 / _full)
  <raw>/polymarket/trades/<slug>/<Up|Down>/*       trades
(sim_download.py writes exactly this, in parquet, from Telonex.)

Column names are looked up from lists of the names such files are known to use (NAMES below), units are told from the
size of the numbers, and the book's levels are read from any of three shapes. If a file has none of the names for a
column, the run stops and prints the file's own columns: add the name to NAMES (or pass --name kind=column).

NOTHING IS THINNED unless you ask for it (from 1.6). Every row of every file is kept, with every price level the
recording has, in 8-byte numbers, with the sizes at Binance's best bid and ask and Binance's own trade ids where the
files have them. Each of these has a switch (prepare()'s arguments, sim_prepare.py's options), and what was kept is
written into catalog.json ("kept"), so every run's summary says what its data holds.
"""
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shutil

import numpy as np

pass  # save_arrays integrated above

NAMES = {
    "t_ex": ["timestamp_us", "exchange_timestamp_us", "timestamp_ms", "timestamp", "ts", "time", "block_timestamp_us", "T", "E"],
    "t_rx": ["local_timestamp_us", "local_timestamp", "receive_timestamp_us", "recv_timestamp_us", "received_at", "local_ts"],
    "t_srv": ["server_timestamp_us", "server_timestamp"],
    "price": ["price", "px", "p", "value", "fill_price"],
    "size": ["size", "amount", "quantity", "qty", "q", "shares"],
    "side": ["side", "taker_side", "aggressor_side", "trader_side"],
    "buyer_maker": ["is_buyer_maker", "buyer_maker", "m"],
    "bid": ["bid_price", "best_bid", "bid", "b", "bid_px"],
    "ask": ["ask_price", "best_ask", "ask", "a", "ask_px"],
    "bid_size": ["bid_size", "bid_amount", "bid_qty", "bid_quantity", "best_bid_size", "bid_sz", "B"],
    "ask_size": ["ask_size", "ask_amount", "ask_qty", "ask_quantity", "best_ask_size", "ask_sz", "A"],
    "trade_id": ["trade_id", "id", "tid", "agg_trade_id", "t"],
    "symbol": ["symbol", "asset", "pair", "ticker", "slug", "asset_id"],
    "asset_id": ["asset_id", "token_id", "assetId"],
}
for _kind, _cols in json.loads(os.environ.get("TOG_SIM_NAMES", "{}")).items():     # sim_prepare.py --name kind=column
    if _kind in NAMES:
        NAMES[_kind] = [c for c in _cols if c not in NAMES[_kind]] + NAMES[_kind]
SLUG_RE = re.compile(r"^([a-z]+)-updown-(\d+)m-(\d{9,11})$")
LEAD_S, TAIL_S = 20 * 60, 20 * 60                      # sim_download.py: the days a market's files are asked for; and the
#                                                        rows a market's result is read from (its last book by TAIL_S)
KEEP = {"levels": 0, "numbers": 8, "quotes": "all", "lead_min": None, "tail_min": None}   # as they come: nothing thinned


class PrepareError(Exception):
    pass


def pick(columns, kind, path, needed=True):
    for n in NAMES[kind]:
        if n in columns:
            return n
    if needed:
        raise PrepareError(f"{path}: none of the names for '{kind}' ({', '.join(NAMES[kind])}) is among its columns: "
                           f"{', '.join(columns)}")
    return None


def to_us(col):
    """Any time column as whole microseconds (int64)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    if pa.types.is_timestamp(col.type):
        return np.asarray(pc.cast(col, pa.timestamp("us")).cast(pa.int64()).to_numpy(zero_copy_only=False), dtype=np.int64)
    a = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
    if len(a) == 0:
        return a.astype(np.int64)
    m = float(np.nanmedian(a))
    mult = 1e-3 if m > 1e17 else 1.0 if m > 1e14 else 1e3 if m > 1e11 else 1e6
    return np.nan_to_num(a * mult).astype(np.int64)


def to_f(col):
    import pyarrow as pa
    import pyarrow.compute as pc
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        col = pc.cast(col, pa.float64())
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)


RAW = ("*.parquet", "*.csv", "*.csv.gz")              # what a raw file may be (from 1.9: any vendor's CSV, or your own recorder's)


def raw_files(*parts, recursive=False):
    """The raw files under a folder pattern, parquet or CSV."""
    out = []
    for ext in RAW:
        out += glob.glob(os.path.join(*parts, ext), recursive=recursive)
    return sorted(out)


def read_one(path):
    """One raw file as a table. A CSV needs a header line; its columns are found by the same names as a parquet's."""
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(path)
    import pyarrow.csv as pc
    return pc.read_csv(path)                          # (.csv.gz is unpacked by pyarrow itself)


def read_tables(files):
    import pyarrow as pa
    tabs = [read_one(f) for f in sorted(files)]
    tabs = [t for t in tabs if t.num_rows]
    if not tabs:
        return None
    try:
        return pa.concat_tables(tabs, promote_options="default")
    except TypeError:
        return pa.concat_tables(tabs, promote=True)


def times_of(tab, path):
    cols = tab.column_names
    ex = to_us(tab.column(pick(cols, "t_ex", path)).combine_chunks())
    rx_name = pick(cols, "t_rx", path, needed=False)
    rx = to_us(tab.column(rx_name).combine_chunks()) if rx_name else ex.copy()
    rx = np.where(rx <= 0, ex, rx)
    return ex, rx


# ------------------------------------------------------------------------------------------- Binance and the oracle
def _is_sorted(arr) -> bool:
    if len(arr) <= 1:
        return True
    return not bool(np.any(arr[1:] < arr[:-1]))


class _DayBatchWriter:
    """Stages streamed batches into temporary per-day raw binary files so Step 2
    NEVER reloads, concatenates, or re-sorts the growing day array on every batch.

    Call .append(folder, **arrays) for each batch, then .finalize(key) once after
    all batches of a file finish. Finalization streams column-by-column into
    <folder>/<name>.npy using memmap (minimal peak RAM, O(N) disk I/O).
    """

    def __init__(self):
        self._days = {}  # folder -> {"dtypes": {n: dtype}, "counts": {n: int}, "paths": {n: str}}

    def append(self, folder, **arrays):
        if not arrays:
            return
        os.makedirs(folder, exist_ok=True)
        meta = self._days.get(folder)
        if meta is None:
            meta = {"dtypes": {}, "counts": {}, "paths": {}}
            self._days[folder] = meta
        for name, arr in arrays.items():
            a = np.ascontiguousarray(arr)
            if name not in meta["dtypes"]:
                meta["dtypes"][name] = a.dtype
                meta["counts"][name] = 0
                p = os.path.join(folder, f".{name}.stage.bin")
                if os.path.exists(p):
                    os.remove(p)
                meta["paths"][name] = p
            else:
                dt_target = meta["dtypes"][name]
                if a.dtype != dt_target:
                    a = np.ascontiguousarray(a, dtype=dt_target)
            with open(meta["paths"][name], "ab") as fh:
                fh.write(a.tobytes())
            meta["counts"][name] += int(len(a))

    def finalize(self, key):
        from numpy.lib.format import open_memmap
        for folder, meta in list(self._days.items()):
            names = list(meta["paths"].keys())
            new_n = int(meta["counts"].get(key, 0))
            if new_n == 0:
                self._cleanup(meta)
                continue
            has_old = all(os.path.exists(os.path.join(folder, n + ".npy")) for n in names)
            old_maps = {n: np.load(os.path.join(folder, n + ".npy"), mmap_mode="r") for n in names} if has_old else {}
            old_n = int(len(old_maps[key])) if has_old else 0
            total_n = old_n + new_n

            new_maps = {
                n: np.memmap(meta["paths"][n], dtype=meta["dtypes"][n], mode="r", shape=(new_n,))
                for n in names
            }

            # Decide if already globally sorted (skip argsort completely when ordered!)
            new_key = new_maps[key]
            need_sort = not _is_sorted(new_key)
            if not need_sort and old_n > 0:
                old_key = old_maps[key]
                if int(old_key[-1]) > int(new_key[0]) or not _is_sorted(old_key):
                    need_sort = True

            order = None
            if need_sort:
                if old_n > 0:
                    comb_key = np.empty(total_n, dtype=old_maps[key].dtype)
                    comb_key[:old_n] = old_maps[key]
                    comb_key[old_n:] = new_key
                else:
                    comb_key = np.asarray(new_key)
                order = np.argsort(comb_key, kind="stable")
                del comb_key

            # Write each column sequentially into final .npy via memmap (1 column in RAM at a time)
            for n in names:
                out_dtype = old_maps[n].dtype if (has_old and old_n > 0) else meta["dtypes"][n]
                tmp_path = os.path.join(folder, n + ".tmp.npy")
                out_mm = open_memmap(tmp_path, mode="w+", dtype=out_dtype, shape=(total_n,))
                if order is None:
                    chunk = 1_000_000
                    if old_n > 0:
                        for i in range(0, old_n, chunk):
                            j = min(i + chunk, old_n)
                            out_mm[i:j] = old_maps[n][i:j]
                    for i in range(0, new_n, chunk):
                        j = min(i + chunk, new_n)
                        out_mm[old_n + i:old_n + j] = new_maps[n][i:j]
                else:
                    if old_n > 0:
                        old_arr = np.asarray(old_maps[n], dtype=out_dtype)
                        new_arr = np.asarray(new_maps[n], dtype=out_dtype)
                        in_old = order < old_n
                        out_col = np.empty(total_n, dtype=out_dtype)
                        out_col[in_old] = old_arr[order[in_old]]
                        out_col[~in_old] = new_arr[order[~in_old] - old_n]
                        out_mm[:] = out_col
                        del old_arr, new_arr, in_old, out_col
                    else:
                        new_arr = np.asarray(new_maps[n], dtype=out_dtype)
                        out_mm[:] = new_arr[order]
                        del new_arr
                out_mm.flush()
                del out_mm
                # Release mmap handle before replacing on Windows
                if n in old_maps:
                    old_m = old_maps.pop(n)
                    if hasattr(old_m, "_mmap") and old_m._mmap is not None:
                        old_m._mmap.close()
                    del old_m
                nm = new_maps.pop(n)
                if hasattr(nm, "_mmap") and nm._mmap is not None:
                    nm._mmap.close()
                del nm
                os.replace(tmp_path, os.path.join(folder, n + ".npy"))

            del order, old_maps, new_maps
            self._cleanup(meta)
            _free_mem()
        self._days.clear()

    @staticmethod
    def _cleanup(meta):
        for p in meta["paths"].values():
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def add_day(folder, key, **arrays):
    """Adds rows to a day's arrays, kept in the order of `key` (a file's rows near midnight belong to the day next door)."""
    writer = _DayBatchWriter()
    writer.append(folder, **arrays)
    writer.finalize(key)


def by_day(ex):
    days = (ex // 86_400_000_000).astype(np.int64)
    for d in np.unique(days):
        yield dt.datetime.fromtimestamp(int(d) * 86400, dt.timezone.utc).strftime("%Y-%m-%d"), days == d


def _free_mem() -> None:
    """Releases unused PyArrow buffers and runs Python GC to keep Step 2 RSS low."""
    import gc
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def _iter_table_batches(path, batch_size=250_000):
    """Yields PyArrow Tables chunk-by-chunk so large daily Binance Parquet files
    never load completely into RAM at once."""
    if path.lower().endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size):
            if batch.num_rows:
                yield pa.Table.from_batches([batch])
    else:
        tab = read_one(path)
        if tab is not None and tab.num_rows:
            yield tab


def _file_sig(path):
    st = os.stat(path)
    return f"{st.st_size}:{int(st.st_mtime)}"


def _load_prep_manifest(out):
    mp = os.path.join(out, "_prep_manifest.json")
    if os.path.isfile(mp):
        try:
            return json.load(open(mp, encoding="utf-8"))
        except Exception:
            pass
    return {"settings": {}, "trades": {}, "quotes": {}, "oracle": {}}


def _save_prep_manifest(out, manifest):
    mp = os.path.join(out, "_prep_manifest.json")
    tmp = mp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, mp)


def prep_binance_trades(files, out):
    n = 0
    for path in sorted(files):
        writer = _DayBatchWriter()
        for tab in _iter_table_batches(path):
            cols = tab.column_names
            ex, rx = times_of(tab, path)
            px = to_f(tab.column(pick(cols, "price", path)).combine_chunks())
            qty = to_f(tab.column(pick(cols, "size", path)).combine_chunks())
            bm_name, side_name = pick(cols, "buyer_maker", path, needed=False), pick(cols, "side", path, needed=False)
            if bm_name:
                bm = np.asarray(tab.column(bm_name).combine_chunks().to_numpy(zero_copy_only=False)).astype(bool)
            elif side_name:
                s = np.char.lower(np.asarray(tab.column(side_name).combine_chunks().to_pylist(), dtype=str))
                bm = np.char.startswith(s, "s")                    # the taker sold: the buyer was the maker
            else:
                bm = np.zeros(len(px), bool)
            tid = _whole(tab, pick(cols, "trade_id", path, needed=False), len(px))
            if not _is_sorted(rx):
                order = np.argsort(rx, kind="stable")
                ex, rx, px, qty, bm, tid = ex[order], rx[order], px[order], qty[order], bm[order], tid[order]
                del order
            for day, sel in by_day(rx):
                writer.append(os.path.join(out, "binance", day), t_ex=ex[sel], t_rx=rx[sel], px=px[sel], qty=qty[sel], bm=bm[sel],
                              tid=tid[sel])
                n += int(sel.sum())
            del tab, ex, rx, px, qty, bm, tid
            _free_mem()
        writer.finalize("t_rx")
    return n


def _whole(tab, name, n):
    """A column of whole numbers as int64; -1 everywhere when there is no such column or it does not hold whole numbers."""
    none = np.full(n, -1, np.int64)
    if not name:
        return none
    import pyarrow as pa
    import pyarrow.compute as pc
    col = tab.column(name).combine_chunks()
    try:
        if pa.types.is_integer(col.type):
            a = pc.fill_null(col, -1).to_numpy(zero_copy_only=False)
            return none if a.dtype == object else np.asarray(a, dtype=np.int64)
        a = np.asarray(col.to_pylist(), dtype=object)
        return np.asarray([int(x) for x in a], dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return none


def prep_binance_quotes(files, out, quotes="all"):
    """Binance's best bid and ask, streamed in batches to keep RAM low.
    quotes="all": every recorded message; "changes": only where a price changed.
    Returns (rows kept, rows in the files, True when the files have the sizes)."""
    n_kept = 0
    n_in = 0
    sizes_all = True
    saw_any = False
    last_bid = None
    last_ask = None
    for path in sorted(files):
        writer = _DayBatchWriter()
        for tab in _iter_table_batches(path):
            saw_any = True
            cols = tab.column_names
            ex, rx = times_of(tab, path)
            bid = to_f(tab.column(pick(cols, "bid", path)).combine_chunks())
            ask = to_f(tab.column(pick(cols, "ask", path)).combine_chunks())
            bn, an = pick(cols, "bid_size", path, needed=False), pick(cols, "ask_size", path, needed=False)
            sizes = bool(bn and an)
            if not sizes:
                sizes_all = False
            bq = to_f(tab.column(bn).combine_chunks()) if sizes else np.full(len(bid), np.nan)
            aq = to_f(tab.column(an).combine_chunks()) if sizes else np.full(len(bid), np.nan)
            if not _is_sorted(rx):
                order = np.argsort(rx, kind="stable")
                ex, rx, bid, ask, bq, aq = ex[order], rx[order], bid[order], ask[order], bq[order], aq[order]
                del order
            n_in += len(rx)
            if quotes == "changes" and len(rx):
                if last_bid is None:
                    first_chg = True
                else:
                    first_chg = (bid[0] != last_bid) or (ask[0] != last_ask)
                change = np.r_[first_chg, (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])]
                last_bid, last_ask = float(bid[-1]), float(ask[-1])
                ex, rx, bid, ask, bq, aq = ex[change], rx[change], bid[change], ask[change], bq[change], aq[change]
            if len(rx):
                for day, sel in by_day(rx):
                    writer.append(os.path.join(out, "binance_q", day), t_ex=ex[sel], t_rx=rx[sel], bid=bid[sel], ask=ask[sel],
                                  bq=bq[sel], aq=aq[sel])
                n_kept += len(rx)
            del tab, ex, rx, bid, ask, bq, aq
            _free_mem()
        writer.finalize("t_rx")
    return n_kept, n_in, (saw_any and sizes_all)


def prep_oracle(files, out, asset="btc"):
    n = 0
    for path in sorted(files):
        writer = _DayBatchWriter()
        for tab in _iter_table_batches(path):
            cols = tab.column_names
            src, rx = times_of(tab, path)
            px = to_f(tab.column(pick(cols, "price", path)).combine_chunks())
            sym = pick(cols, "symbol", path, needed=False)
            keep = np.ones(len(px), bool)
            if sym:
                names = np.char.lower(np.asarray(tab.column(sym).combine_chunks().to_pylist(), dtype=str))
                hit = np.char.find(names, asset.lower()) >= 0
                if hit.any():
                    keep = hit
            keep &= np.isfinite(px) & (px > 0)
            src, rx, px = src[keep], rx[keep], px[keep]
            if len(rx):
                if not _is_sorted(rx):
                    order = np.argsort(rx, kind="stable")
                    src, rx, px = src[order], rx[order], px[order]
                    del order
                for day, sel in by_day(rx):
                    writer.append(os.path.join(out, "oracle", day), t_src=src[sel], t_rx=rx[sel], px=px[sel])
                n += len(px)
            del tab, src, rx, px, keep
            _free_mem()
        writer.finalize("t_rx")
    return n


def oracle_from_binance(out, days, lag_s=1.0):
    """No settlement-price files: one tick a second from Binance's last trade, lag_s late. Approximate, and said so."""
    pass  # load_arrays integrated above
    n = 0
    for day in days:
        b = load_arrays(os.path.join(out, "binance", day), ("t_ex", "t_rx", "px"))
        if b is None or not len(b["t_ex"]):
            continue
        t0 = int(b["t_ex"][0]) // 1_000_000 + 1
        t1 = int(b["t_ex"][-1]) // 1_000_000
        secs = np.arange(t0, t1 + 1, dtype=np.int64) * 1_000_000
        idx = np.searchsorted(b["t_ex"], secs, side="right") - 1
        px = np.asarray(b["px"])[np.clip(idx, 0, None)]
        save_arrays(os.path.join(out, "oracle", day), t_src=secs, t_rx=secs + int(lag_s * 1e6), px=px)
        n += len(secs)
    return n


# ------------------------------------------------------------------------------------------- one Polymarket market
def book_arrays(tab, path, levels=0, numbers=8):
    """(n x width) bid/ask price and size arrays, best first, NaN past the end. levels=0: every level the recording
    has (the width is the deepest book in the file); N: the best N on each side. numbers: 8-byte (as recorded) or
    4-byte (7 digits: half the memory; a size over 167,772 shares is then off by a cent or two)."""
    import pyarrow as pa
    cols = tab.column_names
    n = tab.num_rows
    kind = np.float64 if int(numbers) == 8 else np.float32
    cut = int(levels) if levels and int(levels) > 0 else None

    def empty(width):
        width = max(1, width if cut is None else min(width, cut) if width else cut)
        return np.full((n, width), np.nan, kind), np.zeros((n, width), kind)

    def from_lists(prices, sizes, bid):
        rows = []
        for pp, ss in zip(prices, sizes):
            pp = (json.loads(pp) if pp else []) if isinstance(pp, str) else pp       # a row's list written as JSON text
            ss = (json.loads(ss) if ss else []) if isinstance(ss, str) else ss
            rows.append(sorted(((float(a), float(b)) for a, b in zip(pp, ss) if a is not None and b is not None and float(b) > 0),
                               reverse=bid)[:cut] if pp else ())
        p, s = empty(max((len(r) for r in rows), default=0))
        for i, pairs in enumerate(rows):
            for j, (a, b) in enumerate(pairs):
                p[i, j], s[i, j] = a, b
        return p, s

    def from_struct(col, bid):
        col = col.combine_chunks()
        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)
        offs = np.asarray(col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        vals = col.values
        if pa.types.is_struct(vals.type):
            names = [f.name for f in vals.type]
            pn = next((x for x in ("price", "px", "p") if x in names), None)
            sn = next((x for x in ("size", "amount", "qty", "quantity", "s") if x in names), None)
            if pn is None or sn is None:
                raise PrepareError(f"{path}: a book level has the fields {names}; no price/size among them")
            fp, fs = to_f(vals.field(pn)), to_f(vals.field(sn))
        else:                                              # list<list<price, size>>
            flat = to_f(vals.values) if hasattr(vals, "values") else None
            if flat is None:
                raise PrepareError(f"{path}: book levels are of a kind not known here ({vals.type})")
            fp, fs = flat[0::2], flat[1::2]
        p, s = empty(int((offs[1:] - offs[:-1]).max()) if n else 0)
        for i in range(n):
            a, b = offs[i], offs[i + 1]
            if b <= a:
                continue
            pp, ss = fp[a:b], fs[a:b]
            ok = (ss > 0) & np.isfinite(pp)
            pp, ss = pp[ok], ss[ok]
            order = np.argsort(-pp if bid else pp, kind="stable")[:p.shape[1]]
            k = len(order)
            p[i, :k], s[i, :k] = pp[order], ss[order]
        return p, s

    def same_width(bp, bs, ap, as_):
        w = max(bp.shape[1], ap.shape[1])                  # both sides as wide as the deeper one

        def wide(p, s):
            if p.shape[1] == w:
                return p, s
            p2, s2 = np.full((n, w), np.nan, kind), np.zeros((n, w), kind)
            p2[:, :p.shape[1]], s2[:, :s.shape[1]] = p, s
            return p2, s2
        return wide(bp, bs) + wide(ap, as_)

    def from_text(col, bid):
        """Each row's levels as JSON text: [[price, size], ...] or [{"price": ..., "size": ...}, ...]."""
        prices, sizes = [], []
        for x in col.to_pylist():
            lv = json.loads(x) if x else []
            if lv and isinstance(lv[0], dict):
                pk = next((k for k in ("price", "px", "p") if k in lv[0]), None)
                sk = next((k for k in ("size", "amount", "qty", "quantity", "s") if k in lv[0]), None)
                if pk is None or sk is None:
                    raise PrepareError(f"{path}: a book level has the fields {sorted(lv[0])}; no price/size among them")
                lv = [(d[pk], d[sk]) for d in lv]
            prices.append([a for a, _ in lv]), sizes.append([b for _, b in lv])
        return from_lists(prices, sizes, bid)

    def is_text(name):
        t = tab.schema.field(name).type
        return pa.types.is_string(t) or pa.types.is_large_string(t)

    if "bids" in cols and "asks" in cols:
        read = from_text if is_text("bids") else from_struct
        bp, bs = read(tab.column("bids"), True)
        ap, as_ = read(tab.column("asks"), False)
        bp, bs, ap, as_ = same_width(bp, bs, ap, as_)
    elif "bid_prices" in cols:
        bp, bs = from_lists(tab.column("bid_prices").to_pylist(), tab.column("bid_sizes").to_pylist(), True)
        ap, as_ = from_lists(tab.column("ask_prices").to_pylist(), tab.column("ask_sizes").to_pylist(), False)
        bp, bs, ap, as_ = same_width(bp, bs, ap, as_)
    else:
        pat = re.compile(r"^(bid|ask)s?[\[_.]?(\d+)[\]_.]*(price|size|amount|px|sz|qty)$|^(bid|ask)_(price|size|amount|px|sz|qty)_?(\d+)$")
        found = {}
        for c in cols:
            m = pat.match(c)
            if m:
                sd, lv, what = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4), m.group(6), m.group(5))
                found[(sd, int(lv), "p" if what in ("price", "px") else "s")] = c
        if not found:
            raise PrepareError(f"{path}: no book levels found (looked for bids/asks lists or JSON text, bid_prices/ask_prices, "
                               f"and numbered columns); its columns: {', '.join(cols)}")
        lv0 = min(k[1] for k in found)
        width = max(k[1] for k in found) - lv0 + 1
        bp, bs = empty(width)
        ap, as_ = empty(width)
        for (sd, lv, what), c in found.items():
            j = lv - lv0
            if j < bp.shape[1]:
                arr = to_f(tab.column(c).combine_chunks())
                tgt = (bp if what == "p" else bs) if sd == "bid" else (ap if what == "p" else as_)
                tgt[:, j] = np.nan_to_num(arr, nan=(np.nan if what == "p" else 0.0))
    return bp, bs, ap, as_


def token_id(slug, outcome):
    return str(int(hashlib.sha256(f"{slug}:{outcome}".encode()).hexdigest(), 16) % 10 ** 60)


def prep_market(raw, book_channel, slug, out, levels=0, numbers=8, lead_min=None, tail_min=None):
    """One market's files -> <out>/pm/<slug>.npz. Returns its catalog entry, or None when it has no book rows.
    lead_min / tail_min: None keeps every row of the files; a number keeps the rows from that many minutes before the
    market opens to that many after it ends."""
    m = SLUG_RE.match(slug)
    asset, tf, start = m.group(1).upper(), int(m.group(2)), float(m.group(3))
    end = start + tf * 60
    lo = -(2 ** 62) if lead_min is None else int((start - float(lead_min) * 60) * 1e6)
    hi = 2 ** 62 if tail_min is None else int((end + float(tail_min) * 60) * 1e6)
    near_lo, near_hi = int((start - LEAD_S) * 1e6), int((end + TAIL_S) * 1e6)
    arrays, entry = {}, {"slug": slug, "tf": tf, "start": start, "end": end, "asset": asset, "rows": 0, "rows_cut": 0,
                         "rows_far": 0, "levels": 0}
    last_mid = {}
    for o, name in (("u", "Up"), ("d", "Down")):
        files = raw_files(raw, "polymarket", book_channel, slug, name)
        tab = read_tables(files) if files else None
        if tab is None:
            return None
        ex, rx = times_of(tab, files[0])
        bp, bs, ap, as_ = book_arrays(tab, files[0], levels, numbers)
        order = np.argsort(ex, kind="stable")
        keep = order[(ex[order] >= lo) & (ex[order] <= hi)]
        entry["rows_cut"] += int(len(order) - len(keep))
        ex, rx, bp, bs, ap, as_ = ex[keep], np.maximum.accumulate(rx[keep]) if len(keep) else rx[keep], bp[keep], bs[keep], ap[keep], as_[keep]
        if not len(ex):
            return None
        entry["rows"] += int(len(ex))
        entry["rows_far"] += int(((ex < near_lo) | (ex > near_hi)).sum())      # kept rows more than 20 minutes from its life
        entry["levels"] = max(entry["levels"], int(bp.shape[1]))
        aid = pick(tab.column_names, "asset_id", files[0], needed=False)
        tok = None
        if aid:
            v = tab.column(aid)[0].as_py()
            tok = str(v) if v not in (None, "") else None
        entry["up" if o == "u" else "down"] = tok or token_id(slug, name)
        arrays.update({o + "_bt_ex": ex, o + "_bt_rx": rx, o + "_bp": bp, o + "_bs": bs, o + "_ap": ap, o + "_as": as_})
        k = int(np.searchsorted(ex, near_hi, side="right")) - 1        # its result: the last book by 20 minutes after its end
        b0, a0 = (bp[k, 0], ap[k, 0]) if k >= 0 else (np.nan, np.nan)
        last_mid[o] = float(np.nanmean([x for x in (b0, a0) if x == x])) if (b0 == b0 or a0 == a0) else None
        tfiles = raw_files(raw, "polymarket", "trades", slug, name)
        ttab = read_tables(tfiles) if tfiles else None
        if ttab is not None:
            tex, trx = times_of(ttab, tfiles[0])
            tp = to_f(ttab.column(pick(ttab.column_names, "price", tfiles[0])).combine_chunks())
            ts = to_f(ttab.column(pick(ttab.column_names, "size", tfiles[0])).combine_chunks())
            sn = pick(ttab.column_names, "side", tfiles[0], needed=False)
            if sn:
                s = np.char.lower(np.asarray(ttab.column(sn).combine_chunks().to_pylist(), dtype=str))
                td = np.where(np.char.startswith(s, "b"), 1, np.where(np.char.startswith(s, "s"), -1, 0)).astype(np.int8)
            else:
                td = np.zeros(len(tp), np.int8)
            order = np.argsort(tex, kind="stable")
            keep = order[(tex[order] >= lo) & (tex[order] <= hi)]
            tex, trx, tp, ts, td = tex[keep], trx[keep], tp[keep], ts[keep], td[keep]
        else:
            tex = trx = np.zeros(0, np.int64)
            tp = ts = np.zeros(0, np.float64)
            td = np.zeros(0, np.int8)
        arrays.update({o + "_tt_ex": tex, o + "_tt_rx": trx, o + "_tp": tp, o + "_ts": ts, o + "_td": td})
    u, d = last_mid.get("u"), last_mid.get("d")
    if u is not None and d is not None and abs(u - d) > 0.2:
        entry["winner"] = "UP" if u > d else "DOWN"
    elif u is not None and (u > 0.9 or u < 0.1):
        entry["winner"] = "UP" if u > 0.5 else "DOWN"
    os.makedirs(os.path.join(out, "pm"), exist_ok=True)
    tmp = os.path.join(out, "pm", slug + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(out, "pm", slug + ".npz"))
    return entry


def silences(out, days, worth_s=20.0):
    """The longest stretch without a message in each feed, day by day, where it is over worth_s: a hole in the
    recording is a stretch the simulated bot sees nothing in, while your real bot did."""
    pass  # load_arrays integrated above
    found = []
    for feed, what in (("binance", "Binance trades"), ("oracle", "settlement price")):
        for day in days:
            a = load_arrays(os.path.join(out, feed, day), ("t_rx",))
            if a is None or len(a["t_rx"]) < 2:
                continue
            t = np.asarray(a["t_rx"])
            gaps = np.diff(t)
            k = int(np.argmax(gaps))
            if gaps[k] / 1e6 >= worth_s:
                at = dt.datetime.fromtimestamp(int(t[k]) / 1e6, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                found.append((float(gaps[k]) / 1e6, f"{what}: nothing for {gaps[k] / 1e6:,.0f} s from {at} UTC"))
    found.sort(reverse=True)
    return [line for _, line in found[:40]]


def _market_job(args):
    try:
        return prep_market(*args), None
    except Exception as e:
        return None, f"{args[2]}: {type(e).__name__}: {e}"


def find_book_channel(raw, want=None):
    """The book channel to prepare: the one asked for, or the deepest that was downloaded."""
    for ch in ([want] if want else ["book_snapshot_full", "book_snapshot_25", "book_snapshot_5"]):
        if os.path.isdir(os.path.join(raw, "polymarket", ch)):
            return ch
    return None


def prepare(raw, out, levels=0, workers=1, symbol="btcusdt", only_new=True, say=print, numbers=8, quotes="all",
            lead_min=None, tail_min=None, book=None):
    """Everything under <raw> -> <out>. Returns the catalog's summary.
    As it comes nothing is thinned: levels=0 (every price level recorded), numbers=8 (8-byte), quotes="all" (every
    best bid/ask message), lead_min=tail_min=None (every row of a market's files). Each can be cut: see KEEP."""
    os.makedirs(out, exist_ok=True)
    if int(numbers) not in (4, 8):
        raise PrepareError("numbers is 4 or 8 (bytes)")
    if quotes not in ("all", "changes"):
        raise PrepareError('quotes is "all" or "changes"')
    kept = {"levels": int(levels or 0), "numbers": int(numbers), "quotes": quotes,
            "lead_min": None if lead_min is None else float(lead_min), "tail_min": None if tail_min is None else float(tail_min)}
    info = {"raw": os.path.abspath(raw), "levels": int(levels or 0), "kept": kept, "notes": []}
    bt = raw_files(raw, "binance", "trades", "*")
    if not bt:
        raise PrepareError(f"no Binance trades under {raw}/binance/trades/<symbol>/")
    manifest = _load_prep_manifest(out) if only_new else {"settings": {}, "trades": {}, "quotes": {}, "oracle": {}}
    feed_settings = {"symbol": symbol, "quotes": quotes}
    if manifest.get("settings") != feed_settings:
        for feed in ("binance", "binance_q", "oracle"):
            shutil.rmtree(os.path.join(out, feed), ignore_errors=True)
        manifest = {"settings": feed_settings, "trades": {}, "quotes": {}, "oracle": {}}

    # MEND (pob_check): a file already prepared is another file now -> this feed again from nothing, as the kit does
    if any(manifest["trades"].get(os.path.relpath(f, raw)) not in (None, _file_sig(f)) for f in bt):
        shutil.rmtree(os.path.join(out, "binance"), ignore_errors=True)
        manifest["trades"] = {}
    new_bt = 0
    n = 0
    for f in bt:
        rel_f = os.path.relpath(f, raw)
        sig = _file_sig(f)
        if only_new and manifest["trades"].get(rel_f) == sig and os.path.isdir(os.path.join(out, "binance")):
            continue
        n += prep_binance_trades([f], out)
        manifest["trades"][rel_f] = sig
        new_bt += 1
        _save_prep_manifest(out, manifest)
        _free_mem()
    say(f"Binance trades: {n:,} new rows from {new_bt}/{len(bt)} files" + (" (cached skipped)" if new_bt < len(bt) else ""))

    bq = raw_files(raw, "binance", "quotes", "*")
    if bq:
        # MEND (pob_check): the same for best bid/ask
        if any(manifest["quotes"].get(os.path.relpath(f, raw)) not in (None, _file_sig(f)) for f in bq):
            shutil.rmtree(os.path.join(out, "binance_q"), ignore_errors=True)
            manifest["quotes"] = {}
        new_bq = 0
        nq = n_in = 0
        sizes = True
        for f in bq:
            rel_f = os.path.relpath(f, raw)
            sig = _file_sig(f)
            if only_new and manifest["quotes"].get(rel_f) == sig and os.path.isdir(os.path.join(out, "binance_q")):
                continue
            g0, g1, g2 = prep_binance_quotes([f], out, quotes)
            nq += g0
            n_in += g1
            if g1 and not g2:
                sizes = False
            manifest["quotes"][rel_f] = sig
            new_bq += 1
            _save_prep_manifest(out, manifest)
            _free_mem()
        kept.update(quote_rows=nq, quote_rows_in_files=n_in, quote_sizes=bool(sizes))
        say(f"Binance best bid/ask: {nq:,} of {n_in:,} new messages kept from {new_bq}/{len(bq)} files"
            + ("" if quotes == "all" else " (quotes=changes: only where a price changed)")
            + ("" if new_bq < len(bq) else "")
            + ("" if sizes else "; the files have no sizes, so the bot is sent a size of 1"))

    days = sorted(os.listdir(os.path.join(out, "binance")))
    of = raw_files(raw, "polymarket", "crypto_prices", "**", recursive=True)
    if of:
        # MEND (pob_check): the same for the settlement price; a first time with files also clears ticks made from Binance earlier
        if not manifest["oracle"] or any(manifest["oracle"].get(os.path.relpath(f, raw)) not in (None, _file_sig(f)) for f in of):
            shutil.rmtree(os.path.join(out, "oracle"), ignore_errors=True)
            manifest["oracle"] = {}
        new_of = 0
        no = 0
        for f in of:
            rel_f = os.path.relpath(f, raw)
            sig = _file_sig(f)
            if only_new and manifest["oracle"].get(rel_f) == sig and os.path.isdir(os.path.join(out, "oracle")):
                continue
            no += prep_oracle([f], out, symbol[:3])
            manifest["oracle"][rel_f] = sig
            new_of += 1
            _save_prep_manifest(out, manifest)
            _free_mem()
        say(f"settlement price: {no:,} new ticks from {new_of}/{len(of)} files")
        info["oracle"] = "recorded"
    else:
        no = oracle_from_binance(out, days)
        info["oracle"] = "made from Binance trades (no crypto_prices files): strikes follow Binance, not Chainlink"
        info["notes"].append(info["oracle"])
        say(f"settlement price: NO crypto_prices files; {no:,} ticks made from Binance trades instead (approximate)")
    info["silences"] = silences(out, days)
    for line in info["silences"][:6]:
        say("  " + line)
    ch = find_book_channel(raw, book)
    if ch is None:
        raise PrepareError(f"no book snapshots under {raw}/polymarket/" + (book or "book_snapshot_*") + "/")
    slugs = sorted(s for s in os.listdir(os.path.join(raw, "polymarket", ch)) if SLUG_RE.match(s))
    cat_path = os.path.join(out, "catalog.json")
    old = {}
    if only_new and os.path.exists(cat_path):
        was = json.load(open(cat_path, encoding="utf-8"))
        how = lambda d: [d.get("book_channel")] + [(d.get("kept") or {}).get(k, "?") for k in ("levels", "numbers", "lead_min", "tail_min")]
        if how(was) == how(dict(info, book_channel=ch)):
            old = {m["slug"]: m for m in was.get("markets", [])}
        else:
            say("the markets already prepared were kept another way (channel, levels, numbers or minutes): preparing all again")
    jobs = [(raw, ch, s, out, levels, numbers, lead_min, tail_min) for s in slugs
            if not (s in old and os.path.exists(os.path.join(out, "pm", s + ".npz")))]
    entries, errors = [old[s] for s in slugs if s in old and os.path.exists(os.path.join(out, "pm", s + ".npz"))], []
    _free_mem()
    if workers > 1 and len(jobs) > 4:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(_market_job, jobs, chunksize=4)
            for k, (e, err) in enumerate(results):
                if e:
                    entries.append(e)
                if err:
                    errors.append(err)
                if (k + 1) % 200 == 0:
                    say(f"  markets: {k + 1} of {len(jobs)}")
    else:
        for k, j in enumerate(jobs):
            e, err = _market_job(j)
            if e:
                entries.append(e)
            if err:
                errors.append(err)
            if (k + 1) % 200 == 0:
                say(f"  markets: {k + 1} of {len(jobs)}")
            if (k + 1) % 50 == 0:
                _free_mem()
    entries.sort(key=lambda m: (m["tf"], m["start"]))
    rows, cut, far = (sum(int(e.get(k) or 0) for e in entries) for k in ("rows", "rows_cut", "rows_far"))
    kept.update(book_rows=rows, book_rows_cut=cut, book_rows_over_20_min_from_a_market=far,
                book_levels_deepest=max([int(e.get("levels") or 0) for e in entries] or [0]))
    info.update(book_channel=ch, markets=len(entries), days=days, errors=errors[:50],
                no_winner=sum(1 for e in entries if not e.get("winner")))
    json.dump(dict(info, markets=entries), open(cat_path + ".tmp", "w", encoding="utf-8"))
    os.replace(cat_path + ".tmp", cat_path)
    say(f"markets: {len(entries)} prepared from {ch} ({len(jobs)} new), {len(errors)} could not be read, "
        f"{info['no_winner']} without a clear result in their last prices")
    say(f"books: {rows:,} rows kept, {cut:,} cut" + ("" if lead_min is None and tail_min is None else " (lead/tail minutes)")
        + f"; up to {kept['book_levels_deepest']} prices a side" + ("" if not kept["levels"] else f" (cut at {kept['levels']})")
        + f", {numbers}-byte numbers; {far:,} of the kept rows are more than 20 minutes from their market's life")
    for e in errors[:5]:
        say("  " + e)
    return info


def fineness(path):
    """One line on how fine a file is in time: its rows, the time it spans, rows a second, the usual gap between two
    rows, and (a file with a best bid and ask) the share of rows where no price changed. Two book channels of one
    market can be told apart with it: the one with more rows a second holds more of what happened."""
    tab = read_tables([path])
    if tab is None:
        return "no rows"
    ex, rx = times_of(tab, path)
    t = np.sort(rx if len(rx) else ex)
    n = len(t)
    if n < 2:
        return f"{n} row"
    span = (t[-1] - t[0]) / 1e6
    gaps = np.diff(t) / 1e3
    line = (f"{n:,} rows over {span / 60:,.1f} minutes ({n / max(span, 1e-9):,.1f} a second); the gap between two rows: "
            f"half are under {np.median(gaps):,.1f} ms, 9 in 10 under {np.percentile(gaps, 90):,.1f} ms, the longest {gaps.max() / 1000:,.1f} s")
    cols = tab.column_names
    b, a = pick(cols, "bid", path, needed=False), pick(cols, "ask", path, needed=False)
    if b and a:
        order = np.argsort(rx, kind="stable")
        bid, ask = to_f(tab.column(b).combine_chunks())[order], to_f(tab.column(a).combine_chunks())[order]
        same = int(((bid[1:] == bid[:-1]) & (ask[1:] == ask[:-1])).sum())
        line += f"; {same:,} rows ({100.0 * same / max(1, n - 1):.0f}%) change no price (a size alone)"
    return line


def schema_of(path):
    if not path.lower().endswith(".parquet"):
        t = read_one(path)
        return [(f.name, str(f.type)) for f in t.schema], t.num_rows
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    return [(f.name, str(f.type)) for f in pf.schema_arrow], pf.metadata.num_rows


# ==== Integrated Telonex downloader & dataset preparation for POB ====
import asyncio as _asyncio
import datetime as _dt
import json as _json
import os as _os
import re as _re
import sys as _sys
from pathlib import Path as _Path
from typing import Any as _Any, Dict as _Dict, Optional as _Optional, Tuple as _Tuple

BASE_DIR = _Path(__file__).resolve().parent
_UTC = _dt.timezone.utc
_KEY_SHAPE = _re.compile(rb"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
_KEY_NAME = _re.compile(rb"(?i)private[_ ]?key|priv[_ ]?key|secret|mnemonic|seed[_ ]?phrase")
_ALLOW_HEX = (b"0" * 64, b"f" * 64)


def load_config(config_path=None) -> _Dict[str, _Any]:
    path = _Path(config_path) if config_path else BASE_DIR / "config.json"
    with open(path, "r", encoding="utf-8") as f:
        return _json.load(f)


def resolve_path(value: str, default_rel: str) -> _Path:
    p = _Path(value) if value else _Path(default_rel)
    if not p.is_absolute():
        p = (BASE_DIR / p).resolve()
    return p


def _parse_iso_dt(s: str) -> _dt.datetime:
    text = s.strip().replace("Z", "+00:00")
    d = _dt.datetime.fromisoformat(text)
    if d.tzinfo is None:
        d = d.replace(tzinfo=_UTC)
    return d.astimezone(_UTC)


def _day_str(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, _UTC).strftime("%Y-%m-%d")


def _parse_day_ts(s: str) -> float:
    return _dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=_UTC).timestamp()


def verify_original_bot(config: _Dict[str, _Any] = None) -> _Path:
    """Validates that the integrated strategy files (strategy_main.py, strategy_config.json, bot_*.py)
    are present inside POB (self-contained — zero external GTD-main folder needed)."""
    missing = [name for name in ("strategy_main.py", "strategy_config.json") if not (BASE_DIR / name).is_file()]
    bot_modules = list(BASE_DIR.glob("bot_*.py"))
    if missing or not bot_modules:
        detail = f"missing {', '.join(missing)}" if missing else "no bot_*.py strategy modules found"
        raise FileNotFoundError(f"Integrated strategy files incomplete in {BASE_DIR}: {detail}.")
    return BASE_DIR


def verify_no_secrets(bot_dir: _Path) -> None:
    """Confirms no secret values from original config.json leak into a run's working copy."""
    import sim_settings as _S
    conf_path = bot_dir / "config.json"
    if not conf_path.is_file():
        return
    conf = _json.loads(conf_path.read_text(encoding="utf-8"))
    secrets = [v.encode() for v in set(_S.secret_values(conf))]
    if not secrets:
        return
    for root, dirs, files in _os.walk(bot_dir):
        dirs[:] = [d for d in dirs if d not in ("logs", "__pycache__", ".git", "venv", ".venv", "node_modules") and not d.startswith(".")]
        for f in files:
            if f == "config.json" or f.endswith((".pyc", ".log", ".csv", ".parquet", ".zip")):
                continue
            p = _Path(root) / f
            if not f.endswith((".py", ".html", ".js", ".css", ".json", ".toml", ".txt", ".md")):
                continue
            data = p.read_bytes()
            if any(sv in data for sv in secrets):
                raise RuntimeError(f"Secret value detected in {p.relative_to(bot_dir)} — aborting.")
            if f.endswith((".json", ".txt", ".toml")):
                # the simulator's manifest lists a SHA-256 of each bot file: same shape as a key, but not one
                hashes = set()
                if p.name == "manifest.json":
                    hashes = {str(v).encode() for v in (_json.loads(data).get("bot_files") or {}).values()}
                for m in _KEY_SHAPE.finditer(data):
                    h = m.group(0).lower().removeprefix(b"0x")
                    if h not in _ALLOW_HEX and h not in hashes and len(set(h)) > 8:
                        raise RuntimeError(f"Private-key-shaped string detected in {p.relative_to(bot_dir)} — aborting.")


def _download_plan(start_date: str, end_date: str, raw_dir: str, asset: str, symbol: str,
                   timeframes: list[int], book: str, no_trades: bool, binance: str, oracle_id: str) -> list[dict]:
    t0, t1 = _parse_day_ts(start_date), _parse_day_ts(end_date)
    jobs = []
    for tf in timeframes:
        w = tf * 60
        ws = t0 - (t0 % w)
        while ws < t1:
            slug = f"{asset}-updown-{tf}m-{int(ws)}"
            d0, d1 = _day_str(ws - LEAD_S), _day_str(ws + w + TAIL_S + 86400)
            for outcome in ("Up", "Down"):
                for ch in [book] + ([] if no_trades else ["trades"]):
                    jobs.append(dict(
                        exchange="polymarket", channel=ch, slug=slug, outcome=outcome,
                        from_date=d0, to_date=d1,
                        dir=_os.path.join(raw_dir, "polymarket", ch, slug, outcome),
                    ))
            ws += w
    b0, b1 = _day_str(t0 - 86400), _day_str(t1 + 86400)
    if binance == "telonex":
        for ch in ("trades", "quotes"):
            jobs.append(dict(
                exchange="binance", channel=ch, slug=symbol, from_date=b0, to_date=b1,
                dir=_os.path.join(raw_dir, "binance", ch, symbol),
            ))
    key, _, val = oracle_id.partition("=")
    jobs.append(dict(
        exchange="polymarket", channel="crypto_prices",
        from_date=_day_str(t0 - 3600), to_date=b1,
        dir=_os.path.join(raw_dir, "polymarket", "crypto_prices", val.replace("/", "-")),
        **{key: val},
    ))
    return jobs


async def _fetch_telonex(jobs: list[dict], api_key: str, workers: int = 16, again: bool = False,
                         progress_cb=None, stop_check=None) -> int:
    from telonex import download_async
    from telonex.exceptions import EntitlementError, NotFoundError, TelonexError
    sem = _asyncio.Semaphore(workers)
    done = [0, 0, 0]
    completed_jobs = [0]
    total_jobs = len(jobs)
    log_step = max(10, min(50, total_jobs // 20 or 10))
    stop = {"why": None}
    t0_dl = _dt.datetime.now(_UTC).timestamp()

    def _emit(label: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb("downloading", completed_jobs[0], total_jobs, label,
                            {"fetched": done[0], "cached": done[1], "failed": done[2]})
            except Exception:
                pass

    _emit(f"Starting {total_jobs:,} Telonex download jobs...")
    print(f"[Data] Starting {total_jobs:,} Telonex jobs (workers={workers}) ...")

    async def one(j):
        if stop_check is not None and stop_check():
            stop["why"] = stop["why"] or "Stopped by user."
            return
        # Binance and the settlement price share one folder across all runs, so their marker must name the dates
        shared = j.get("exchange") == "binance" or j.get("channel") == "crypto_prices"
        mark = _os.path.join(j["dir"], f".done_{j['from_date']}_{j['to_date']}" if shared else ".done")
        label = f"{j['channel']} {j.get('slug', '')} {j.get('outcome', '')}".strip()
        if _os.path.exists(mark) and not again:
            done[1] += 1
            completed_jobs[0] += 1
            cj = completed_jobs[0]
            if cj == total_jobs or cj % 10 == 0:
                _emit(f"Cached: {label}")
            if cj == total_jobs or cj % log_step == 0:
                pct = 100.0 * cj / max(1, total_jobs)
                print(f"[Data] Download {cj:,}/{total_jobs:,} ({pct:.0f}%) | fetched={done[0]:,} cached={done[1]:,} failed={done[2]}")
            return
        async with sem:
            if stop["why"]:
                return
            if stop_check is not None and stop_check():
                stop["why"] = "Stopped by user."
                return
            _os.makedirs(j["dir"], exist_ok=True)
            kw = {k: v for k, v in j.items() if k != "dir"}
            try:
                files = await download_async(api_key=api_key, download_dir=j["dir"], concurrency=2, **kw)
                done[0] += len(files or [])
                open(mark, "w", encoding="utf-8").write("ok\n")
            except NotFoundError:
                open(mark, "w", encoding="utf-8").write("no data\n")
            except EntitlementError as e:
                stop["why"] = f"Telonex refused the download (plan or download limit): {type(e).__name__}"
                print(f"[Data] ERROR: {stop['why']}")
            except TelonexError as e:
                done[2] += 1
                if done[2] <= 5:
                    print(f"[Data] WARN {label}: {type(e).__name__}: {str(e)[:120]}")
            completed_jobs[0] += 1
            cj = completed_jobs[0]
            _emit(f"Fetched: {label}")
            if cj == 1 or cj == total_jobs or cj % log_step == 0:
                pct = 100.0 * cj / max(1, total_jobs)
                elapsed = _dt.datetime.now(_UTC).timestamp() - t0_dl
                print(f"[Data] Download {cj:,}/{total_jobs:,} ({pct:.0f}%) | fetched={done[0]:,} cached={done[1]:,} failed={done[2]} | {elapsed:.0f}s")

    await _asyncio.gather(*(one(j) for j in jobs))
    dl_secs = _dt.datetime.now(_UTC).timestamp() - t0_dl
    _emit(f"Done: {done[0]:,} files fetched, {done[1]:,} cached, {done[2]} failed")
    print(f"[Data] Download finished in {dl_secs:.1f}s — {done[0]:,} files fetched, {done[1]:,} cached, {done[2]} failed"
          + (f"; stopped: {stop['why']}" if stop["why"] else ""))
    return 1 if stop["why"] or done[2] else 0


def _binance_public(start_date: str, end_date: str, raw_dir: str, symbol: str, again: bool = False) -> None:
    import csv, io, urllib.request, zipfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0, t1 = _parse_day_ts(start_date) - 86400, _parse_day_ts(end_date)
    sym = symbol.upper()
    out = _os.path.join(raw_dir, "binance", "trades", symbol)
    _os.makedirs(out, exist_ok=True)
    t = t0
    while t <= t1:
        d = _day_str(t)
        t += 86400
        dst = _os.path.join(out, f"{d}.parquet")
        if _os.path.exists(dst) and not again:
            continue
        url = f"https://data.binance.vision/data/spot/daily/trades/{sym}/{sym}-trades-{d}.zip"
        raw = urllib.request.urlopen(url, timeout=120).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        ts, px, qty, bm = [], [], [], []
        for row in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8")):
            if not row or not row[0].isdigit():
                continue
            v = int(row[4])
            ts.append(v if v > 10 ** 14 else v * 1000)
            px.append(float(row[1]))
            qty.append(float(row[2]))
            bm.append(row[5].strip().lower() == "true")
        pq.write_table(pa.table({"timestamp_us": ts, "local_timestamp_us": ts, "price": px, "size": qty, "is_buyer_maker": bm}), dst)
        print(f"[Data] Binance public {d}: {len(ts):,} trades")


def _catalog_covers(prepared_dir: _Path, start_iso: str, end_iso: str, timeframe: int,
                    tlx: _Optional[_Dict[str, _Any]] = None) -> bool:
    cat_path = prepared_dir / "catalog.json"
    if not cat_path.is_file():
        return False
    try:
        cat = _json.loads(cat_path.read_text(encoding="utf-8"))
        if tlx:
            kept = cat.get("kept") or {}
            if str(kept.get("quotes", "")) != str(tlx.get("quotes", "all")):
                return False
            if int(kept.get("levels", -1)) != int(tlx.get("levels", 0)):
                return False
            if int(kept.get("numbers", -1)) != int(tlx.get("numbers", 8)):
                return False
            if str(cat.get("book_channel", "")) != str(tlx.get("book", "book_snapshot_full")):
                return False
        t0 = _parse_iso_dt(start_iso).timestamp()
        t1 = _parse_iso_dt(end_iso).timestamp()
        matching = [
            m for m in (cat.get("markets") or [])
            if int(m.get("tf", 0)) == int(timeframe)
            and float(m.get("start", 0)) >= t0 - 1
            and float(m.get("end", 0)) <= t1 + 1
        ]
        wanted = int(round((t1 - t0) / (int(timeframe) * 60)))
        if len({float(m.get("start", 0)) for m in matching}) < wanted:
            return False
        b_dir = prepared_dir / "binance"
        if not b_dir.is_dir():
            return False
        d0 = _dt.date.fromisoformat(start_iso[:10])
        d1 = _dt.date.fromisoformat(end_iso[:10])
        cur = d0
        while cur < d1:
            if not (b_dir / cur.isoformat()).is_dir():
                return False
            if (prepared_dir / "oracle").is_dir() and not (prepared_dir / "oracle" / cur.isoformat()).is_dir():
                return False
            cur += _dt.timedelta(days=1)
        return True
    except Exception:
        return False


def _resolve_api_key(config: _Dict[str, _Any]) -> str:
    """Reads Telonex API key from config['telonex']['api_key']."""
    tlx = config.get("telonex") or {}
    return str(tlx.get("api_key") or "").strip()


def prepare_dataset(config: _Dict[str, _Any], progress_cb=None, stop_check=None) -> _Tuple[_Path, str, str]:
    """Downloads real market data via Telonex API and prepares it un-thinned in-process."""
    paths = config.get("paths") or {}
    data_dir = resolve_path(paths.get("data_dir", "data"), "data")
    start_date = str(config["start_date"])
    end_date = str(config["end_date"])
    tf = int(config.get("timeframe", 15))
    symbol = str(config.get("symbol", "BTCUSDT")).lower()
    asset = symbol.replace("usdt", "").replace("usd", "") or "btc"

    tlx = config.get("telonex") or {}
    raw_dir = data_dir / "raw" / "telonex"
    # Single shared per-day / per-market cache reused across ANY date range
    prep_dir = data_dir / "prepared" / "telonex"

    if _catalog_covers(prep_dir, start_date, end_date, tf, tlx):
        print(f"[Data] Reusing shared cached Telonex dataset: {prep_dir} ({start_date} -> {end_date}, {tf}m)")
        if progress_cb is not None:
            progress_cb("downloading", 1, 1, "Reusing cached Telonex dataset", {"cached": 1, "fetched": 0, "failed": 0})
            progress_cb("preparing", 1, 1, "Prepared dataset already cached", {})
        return prep_dir, start_date, end_date

    api_key = _resolve_api_key(config)
    if not api_key:
        raise EnvironmentError(
            "Telonex API key is not set.\n"
            "Add it on the Settings page or set telonex.api_key in config.json."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    binance_src = str(tlx.get("binance", "telonex"))
    if binance_src == "public":
        if progress_cb is not None:
            progress_cb("downloading", 0, 1, "Downloading Binance public trades...", {})
        _binance_public(start_date, end_date, str(raw_dir), symbol)

    jobs = _download_plan(
        start_date=start_date,
        end_date=end_date,
        raw_dir=str(raw_dir),
        asset=asset,
        symbol=symbol,
        timeframes=[tf],
        book=str(tlx.get("book", "book_snapshot_full")),
        no_trades=bool(tlx.get("no_trades", False)),
        binance=binance_src,
        oracle_id=str(tlx.get("oracle_id", f"slug={asset}")),
    )
    print(f"[Data] Fetching {len(jobs):,} Telonex jobs for {start_date} -> {end_date} ({tf}m) ...")
    rc = _asyncio.run(_fetch_telonex(jobs, api_key, workers=int(tlx.get("workers", 16)),
                                     progress_cb=progress_cb, stop_check=stop_check))
    if stop_check is not None and stop_check():
        raise InterruptedError("Stopped by user during Telonex download.")
    if rc != 0:
        raise RuntimeError("Telonex download reported errors or stopped early.")

    print(f"[Data] Preparing un-thinned arrays -> {prep_dir}")
    t0_prep = _dt.datetime.now(_UTC).timestamp()
    if progress_cb is not None:
        progress_cb("preparing", 0, 1, f"Preparing un-thinned arrays for {start_date} -> {end_date} ({tf}m)...", {})
    prep_workers = max(1, min(int(tlx.get("prep_workers", 2)), max(1, (_os.cpu_count() or 2) - 1)))
    def _state() -> list:
        return [(prep_dir / n).read_bytes() if (prep_dir / n).is_file() else b"" for n in ("catalog.json", "_prep_manifest.json")]

    before = _state()
    prepare(
        str(raw_dir),
        str(prep_dir),
        levels=int(tlx.get("levels", 0)),
        workers=prep_workers,
        symbol=symbol,
        only_new=True,
        numbers=int(tlx.get("numbers", 8)),
        quotes=str(tlx.get("quotes", "all")),
        lead_min=None,
        tail_min=None,
        book=str(tlx.get("book", "book_snapshot_full")),
    )
    if _state() != before and (prep_dir / "features").is_dir():
        print("[Data] The prepared data changed: feature days will be built again.")
        shutil.rmtree(prep_dir / "features")
    _free_mem()
    prep_secs = _dt.datetime.now(_UTC).timestamp() - t0_prep
    print(f"[Data] Array preparation finished in {prep_secs:.1f}s -> {prep_dir}")
    if progress_cb is not None:
        progress_cb("preparing", 1, 1, f"Arrays ready ({prep_secs:.1f}s)", {})

    if not _catalog_covers(prep_dir, start_date, end_date, tf, tlx):
        raise RuntimeError(f"Prepared dataset at {prep_dir} does not contain markets for {start_date}..{end_date} ({tf}m).")
    return prep_dir, start_date, end_date


if __name__ == "__main__":
    cfg = load_config()
    verify_original_bot(cfg)
    prep, s, e = prepare_dataset(cfg)
    print(f"[OK] Prepared Telonex data ready: {prep} ({s} -> {e})")
