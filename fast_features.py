# Integrated flat from tog_sim_kit_2.4 (hearing.py + botcandles.py + features.py)
from __future__ import annotations

# === hearing ===
"""What the bot HEARD of Polymarket's two price sockets, when a socket was not there all the time.

The bot takes Polymarket's settlement price from two sockets: the price stream ("bolt": the live price and its
60-second average; bot/polybolt.py) and the older live-data socket ("rtds": the live price only; bot/ws_data.py
PolymarketChainlinkStream). In a plain run both are up from the bot's start to its end and every recorded price
reaches it. In an outage ([outages] price_feed, price_stall, all) they are not: a price sent while a socket was down
never reaches it over that socket, the bot reconnects by its own rules (each socket has its own), and when the price
stream is subscribed again Polymarket sends its latest points at once (feeds.price_stream_snapshot, 120 as it comes).

Three things come out of that, and all three are the bot's own code:
  * the 60-second average for a window's boundary may never be heard, or be heard late with the snapshot. Without the
    one for the window's start the bot has no "price to beat" from Polymarket: it trades on its own strike if it
    caught one in the window's first 20 seconds, and not at all if it did not. Without both the start's and the end's
    it cannot book the window on Polymarket's numbers and books it itself, 90 s later, from its own price
    ("close_vs_open": the settlement fallback);
  * its live price goes stale (older than 10 s), which stops its basis (and after 120 s switches its model to Binance
    alone) and its long shots' chance on Polymarket's numbers;
  * fewer messages wake its entry check.

This module turns "when was each socket up" into "what did the bot hold when". The first comes from one of two places:
  from_record(run folder)      a simulator run's own sockets.csv (record.sockets_csv): exact, for checks
  from_plan(cfg, seed, ...)    the outage plan and the bot's reconnect rules, with the sweep's own luck for the random
                               part of the price stream's waits (the bot draws them from its own random numbers)
Both give {"bolt": [[from, to], ...], "rtds": [[from, to], ...], "snapshot": N}: the stretches each socket was up and
subscribed, in unix seconds. features.py builds the layout under it (feeds["hear"]); nothing else needs to know.

Everything here can be changed: the rules are the constants below (they are the bot's own numbers), and a different
bot's sockets are a different pair of functions (bolt_tries, rtds_tries)."""
import weakref
import zipfile
import csv
import math
import os
import random

import numpy as np

EVER, NEVER = 0.0, 9.0e18                               # "from before everything", "to after everything"

# the price stream's client (bot/polybolt.py)
BOLT_STALL_S = 15.0                                    # no frame at all for this long: it lets go and connects again
BOLT_FIRST_BACKOFF_S = 1.0                             # a dropped connection: wait this long, then twice as long each time ...
BOLT_MAX_BACKOFF_S = 30.0                              # ... up to this, each with a random extra of up to the same again
BOLT_SHORT_WAITS_S = 60.0                              # prices came in within this: start again from the short waits
# the live-data socket's client (bot/ws_data.py PolymarketChainlinkStream)
RTDS_STALL_S = 30.0                                    # ws.receive(timeout=30): no FRAME for this long is an error
RTDS_BEAT_S = 20.0                                     # ... and its heartbeat (ws_connect(heartbeat=20.0)): a far end that is there answers
#                                                        every ping, and a pong is a frame: a silence in the PRICES alone never ends it
FRAMES = {"live_ping_s": 25.0, "phase_s": 0.0, "handle_s": 0.0, "reply_s": 0.0}
#   (2.4) from_plan's `frames`: the price stream's far end pings every connection this often ([connections] live_ping_s);
#   the loop clock's phase ([think] loop_phase_s); the bot's time for one price message; a pong's round trip (feeds.reply_ms)
RTDS_RETRY_S = 2.0                                     # after an error: sleep this long, then connect again
# the simulator's side (services.py)
CONNECT_S = 0.05                                       # a connection takes this long to be answered (services.connect_s)
_CONNECT = [CONNECT_S]                                 # ... the time in force while a plan is worked out (connecting)


class connecting:
    """(2.4) with connecting(seconds): the plans worked out inside take a connection to be answered after that long (a
    socket that goes through a proxy: CONNECT_S and proxy.connect_ms)."""

    def __init__(self, seconds):
        self.s = float(seconds)

    def __enter__(self):
        self.old, _CONNECT[0] = _CONNECT[0], self.s
        return self

    def __exit__(self, *a):
        _CONNECT[0] = self.old
        return False

# the bot's own rules for the price it holds (main.py)
FRESH_S = 10.0                                         # POLY_WS_MAX_AGE_MS: a live price that arrived within this is "fresh"
STRIKE_WAIT_S = 2.5                                    # STRIKE_WAIT_MS: a price received before the open is the strike only after this
CAPTURE_S = 20.0                                       # MARK_CAPTURE_WINDOW_MS: the bot's own strike is caught in a window's first seconds only
OPEN_PASS_S = 0.002                                    # _wait_next_pass: the pass at a window's opening comes 2 ms after it
BASIS_MAX_AGE_S = 120.0                                # BasisTracker: not updated for this long = not ready (and it starts again)


# ----------------------------------------------------------------------------------------------- when each socket was up
def from_record(folder, snapshot=None):
    """A simulator run's sockets.csv -> {"bolt": [[a, b], ...], "rtds": [...], "snapshot": N}; None when the run kept
    none or its price sockets were up from start to end (a plain run: the plain layout is the right one). The time
    before the bot's first connection and after its last counts as up: the layout's bot has always been running."""
    p = os.path.join(folder, "sockets.csv")
    if not os.path.exists(p):
        return None
    socks, refused = {}, {}
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["socket"] in ("bolt", "rtds") and r["event"] == "refused":
                refused.setdefault(r["socket"], float(r["unix"]))        # (2.4) its first refusal: an outage was on
            if r["socket"] not in ("bolt", "rtds") or r["event"] == "refused":
                continue
            s = socks.setdefault((r["socket"], int(r["n"])), {"open": None, "sub": {}, "end": None, "why": ""})
            t = float(r["unix"])
            if r["event"] == "open":
                s["open"] = t
            elif r["event"] == "subscribed":
                s["sub"][r["why"]] = t
            elif r["event"] == "end" and s["end"] is None:
                s["end"], s["why"] = t, r["why"]
    out = {"bolt": [], "rtds": []}
    for (name, _), s in sorted(socks.items(), key=lambda kv: kv[0][1]):
        if name == "bolt":
            if len(s["sub"]) < 2:                      # (never subscribed to both channels: it heard nothing)
                continue
            a = max(s["sub"].values())
        else:
            a = s["open"]
        if a is None:
            continue
        out[name].append([a, s["end"] if s["end"] is not None else NEVER, s["why"]])
    for name in out:
        iv = sorted(out[name])
        if iv:
            if not (name in refused and refused[name] < iv[0][0]):     # (2.4) refused before it first opened: it was down till then
                iv[0][0] = EVER
            if iv[-1][2] in ("", "the bot closed it"):  # the run's end: not an outage
                iv[-1][1] = NEVER
        out[name] = [[a, b] for a, b, _ in iv if b > a]
    more = {name: sock_from_record(folder, name) for name in OTHERS}      # (2.4) the book feed's and Binance's own stretches
    more = {k: v for k, v in more.items() if v is not None}               # (None: up all through)
    if all(len(v) == 1 and v[0][0] == EVER and v[0][1] == NEVER for v in out.values()) and not more:
        return None
    out.update(more)
    if snapshot is None:
        snapshot = 120
        try:
            import json
            with open(os.path.join(folder, "settings_used.json"), encoding="utf-8") as fh:
                snapshot = int(json.load(fh).get("feeds", {}).get("price_stream_snapshot", 120))
        except Exception:
            pass
    out["snapshot"] = int(snapshot)
    return out


def bolt_tries(t_end, how, last_frame, down, rng, last_data=None):
    """The price stream's client after its socket stopped being served at t_end (how: "drop" it was closed, by the far
    end or by the client's own watch; "stall" it went silent). down(t): is the feed still out at t. last_frame: when
    its last frame arrived; last_data: its last price. -> when it is up again.
    bot/polybolt.py run_forever: after its session ends it waits backoff + random(0, backoff) and tries; a refused try
    waits the same way; backoff doubles from 1 s to 30 s, and starts again from 1 s while prices came in within 60 s."""
    last_data = last_frame if last_data is None else last_data
    t = t_end if how == "drop" else max(t_end, last_frame + BOLT_STALL_S)     # its own watch notices a silent socket
    backoff = BOLT_FIRST_BACKOFF_S
    for _ in range(100000):
        if t - last_data < BOLT_SHORT_WAITS_S:
            backoff = BOLT_FIRST_BACKOFF_S
        t += backoff + rng.uniform(0.0, backoff)
        backoff = min(backoff * 2.0, BOLT_MAX_BACKOFF_S)
        t += _CONNECT[0]
        if not down(t):
            return t
    return NEVER


def _ceil_s(t, phase=0.0):
    """aiohttp sets a timer of more than 5 s to a whole second of the loop's clock ([think] loop_phase_s: where those
    fall against the wall clock's)."""
    return math.ceil(t - phase - 1e-6) + phase


def beat_lost(last_frame, t_dead, beat_s, phase=0.0, reply_s=0.0):
    """(2.4) aiohttp's heartbeat (ws_connect(heartbeat=beat_s)) on a socket whose far end is silent from t_dead on ->
    (when it gives the socket up, the last frame it read). A ping goes out beat_s after the last frame read; a far end
    that is there answers, and the pong, reply_s later, is a frame; a ping with no pong half a heartbeat later ends the
    connection. Waits of more than 5 s end on whole seconds of the loop's clock (net.py SimWS)."""
    up = (lambda t, w: _ceil_s(t + w, phase)) if beat_s > 5.0 else (lambda t, w: t + w)
    half = (lambda t: _ceil_s(t + beat_s / 2.0, phase)) if beat_s / 2.0 > 5.0 else (lambda t: t + beat_s / 2.0)
    f = float(last_frame)
    p = up(f, beat_s)
    for _ in range(10000000):
        if p + reply_s > t_dead:                       # (this ping's pong never comes)
            break
        f = p + reply_s
        p = up(f, beat_s)
    return half(p), f


def rtds_tries(t_end, how, last_frame, down, rng=None, last_data=None, beat=None):
    """The live-data socket's client after its socket stopped. One the far end closed is connected again at once, a
    refused connection 2 s later. A silent one (2.4): its read gives up when no frame came for 30 s (an error: 2 s, then
    a try), unless its heartbeat (20 s) gives the socket up first (no error: a try at once); the two are 30 s after the
    last frame and the next whole second after that, so the heartbeat is first only when that frame was read within
    the bot's own handling time of a whole second. beat: (the loop clock's phase, that handling time, a pong's round
    trip); a pong to one of its heartbeat's pings is a frame too."""
    if how == "drop":
        t = t_end + _CONNECT[0]
    else:
        phase, handle_s, reply_s = beat or (0.0, 0.0, 0.0)
        lost, f = beat_lost(last_frame, t_end, RTDS_BEAT_S, phase, reply_s)
        if lost < f + RTDS_STALL_S + handle_s:
            t = max(t_end, lost) + _CONNECT[0]
        else:
            t = max(t_end, f + RTDS_STALL_S) + RTDS_RETRY_S + _CONNECT[0]
    for _ in range(1000000):
        if not down(t):
            return t
        t += RTDS_RETRY_S + _CONNECT[0]
    return NEVER


CLIENTS = {"bolt": (bolt_tries, BOLT_STALL_S, False), "rtds": (rtds_tries, RTDS_STALL_S, True)}
#           name: (its reconnect rule, how long without a frame before it lets go by itself, does its own let-go count as an error:
#                  the live-data socket's time-out is an exception, which sleeps before the next try; the price stream's is not)


def from_plan(edges, down, sent, seed, snapshot=120, t_from=EVER, t_to=NEVER, frames=None):
    """The outage plan and the recording -> the same shape as from_record, by the bot's own reconnect rules.
    edges: [(at, names, how)] every moment an outage takes feeds (world.Outages.feed_edges: names like ("rtds", "bolt"),
    how "drop" or "stall"). down(name, t): can that feed not be opened at t (world.Outages.feed_down). sent: when each
    recorded settlement price is sent (rising). [t_from, t_to]: the stretch that matters (a run's span, a day).
    Two things end a socket: an outage, and the client's own watch when nothing came for a while (a hole in the
    recording, or a stall): the price stream's client lets go after 15 s without a frame and the live-data socket's
    after 30 s, and each connects again by its own rule. The random part of the price stream's waits is drawn from the
    seed (Random(f"{seed}:bolt:retry:{n}"): the n-th time it lost its socket), not from the bot's own numbers: a given
    run of the bot is up again a little earlier or later than this (compare with from_record on a run's own record)."""
    sent = np.asarray(sent, dtype=np.float64)
    if not len(sent):
        return None
    fr = dict(FRAMES, **{k: v for k, v in (frames or {}).items() if k not in ("connect_s", "first_open")})
    lo_t, hi_t = max(t_from, float(sent[0])), min(t_to, float(sent[-1]))
    conn_s, base_c = dict((frames or {}).get("connect_s") or {}), _CONNECT[0]      # (2.4) each socket's own connection time (a proxy's)
    open_0 = (frames or {}).get("first_open") or {}                                # ... and when its first connection was answered
    out = {}
    for name, (tries, stall_s, errs) in CLIENTS.items():
        _CONNECT[0] = float(conn_s.get(name, base_c))
        first_open = float(open_0[name]) if open_0.get(name) is not None else (t_from if t_from > EVER else float(sent[0])) + _CONNECT[0]     # the bot's first connection (the far end's pings count from it)
        mine = sorted((float(at), how) for at, names, how in edges if name in names and lo_t <= at <= hi_t)
        # (2.4) frames that are no prices. The price stream's far end pings every live_ping_s from the connection's opening,
        # and the client's wait for a frame starts again with each. The live-data socket's own heartbeat is answered by a
        # far end that is there, and a pong is a frame: no silence in its prices ends it.
        ping_s = float(fr["live_ping_s"]) if name == "bolt" else 0.0
        holes = np.flatnonzero(np.diff(sent) > stall_s) if name != "rtds" else np.zeros(0, dtype=np.int64)

        def last_ping(t, opened, ping_s=ping_s):       # the far end's last ping by t on a connection opened at `opened`
            if ping_s <= 0 or t - opened < ping_s:
                return -np.inf
            return opened + math.floor((t - opened) / ping_s + 1e-9) * ping_s

        def quiet_after(frame, opened, name=name, stall_s=stall_s, holes=holes, ping_s=ping_s):
            """When its own watch lets go, counting from a frame at `frame`, on a connection opened at `opened`."""
            if name == "rtds":
                return NEVER
            i = int(np.searchsorted(sent, frame, side="right"))
            if i >= len(sent):
                return NEVER                           # (the recording is over: not a silence the bot lived through)
            k = int(np.searchsorted(holes, i, side="left"))
            def gaps():                                # the silences that could end it: after `frame` itself, then after each
                if float(sent[i]) - frame > stall_s:   # price followed by more than stall_s without one
                    yield frame, float(sent[i])
                for h in holes[k:]:
                    yield float(sent[h]), float(sent[h + 1])
            for f0, g in gaps():
                t = f0
                for _ in range(1000000):
                    p = (opened + (math.floor((t - opened) / ping_s + 1e-9) + 1) * ping_s) if ping_s > 0 else NEVER
                    nxt = min(g, p)
                    if nxt - t > stall_s:
                        return t + stall_s
                    if nxt >= g:
                        break                          # (the next price came in time: a ping of the far end's bridged it)
                    t = nxt
            return NEVER

        iv, a, n, e = [], EVER, 0, 0
        if lo_t > EVER and bool(down(name, lo_t)):     # (2.4) an outage is on when the bot starts: its first connection is
            n += 1                                     # refused, and it tries on by its own rule until one opens
            a = tries(lo_t, "drop", lo_t, (lambda t, name=name: bool(down(name, t))), random.Random(f"{int(seed)}:{name}:retry:{n}"), lo_t)
            if a >= NEVER:
                out[name] = []
                continue
        for _ in range(1000000):
            while e < len(mine) and mine[e][0] < max(a, lo_t):
                e += 1                                 # (an outage that began while it was not up: nothing to take)
            t_out, how = (mine[e] if e < len(mine) else (NEVER, "drop"))
            opened = a if a > EVER else first_open
            t_quiet = quiet_after(max(a, lo_t), opened)
            t_end = min(t_out, t_quiet)
            if t_end >= hi_t:
                break
            n += 1
            rng = random.Random(f"{int(seed)}:{name}:retry:{n}")
            is_down = lambda t, name=name: bool(down(name, t))
            j = int(np.searchsorted(sent, t_end, side="left")) - 1
            last = max(float(sent[j]) if j >= 0 else lo_t, a if a > EVER else lo_t)      # its last frame (a subscription's answer is one)
            last_data = float(sent[j]) if j >= 0 else last
            last = max(last, last_ping(t_end, opened))                                   # (2.4: ... and so is a ping of the far end's)
            iv.append([a, t_end])
            if t_out <= t_quiet:                       # an outage took it
                e += 1
                if name == "rtds":
                    a = tries(t_out, how, last, is_down, rng, last_data, beat=(float(fr["phase_s"]), float(fr["handle_s"]), float(fr["reply_s"])))
                else:
                    a = tries(t_out, how, last, is_down, rng, last_data)
            elif errs:                                 # its own watch let go of a silent socket: an error, for the live-data socket
                a = rtds_after_error(t_quiet, is_down)
            else:                                      # ... and an ordinary end of session for the price stream
                a = tries(t_quiet, "drop", last, is_down, rng, last_data)
            if a >= NEVER:
                break
        if a < NEVER:
            iv.append([a, NEVER])
        out[name] = [x for x in iv if x[1] > x[0]]
    _CONNECT[0] = base_c
    if all(len(v) == 1 and v[0][0] <= EVER for v in out.values()):     # (one stretch each, from before everything: always up)
        return None
    out["snapshot"] = int(snapshot)
    return out


def rtds_after_error(t, down):
    """The live-data socket's client after an error at t (a time-out, a refused connection): 2 s, then a try."""
    t += RTDS_RETRY_S + _CONNECT[0]
    for _ in range(1000000):
        if not down(t):
            return t
        t += RTDS_RETRY_S + _CONNECT[0]
    return NEVER


def canon(hear):
    """The same thing in one fixed shape, every time as it is (what the layout's folder name is made from, and what the
    layout is built under: a layout's content is a function of its name, to the last digit)."""
    if not hear:
        return None
    out = {"bolt": [[float(a), float(b)] for a, b in hear.get("bolt", [[EVER, NEVER]])],
           "rtds": [[float(a), float(b)] for a, b in hear.get("rtds", [[EVER, NEVER]])],
           "snapshot": int(hear.get("snapshot", 120))}
    for name in OTHERS:                                # (2.4) the book feed and Binance's sockets, each when it was not up all through
        if hear.get(name) is not None:
            out[name] = [[float(a), float(b)] for a, b in hear[name]]
    return out


# ----------------------------------------------------------------------------------------------- (2.4) the book feed
BOOK_HEARTBEAT_S = 20.0                                # bot/ws_data.py PolymarketClobMarketStream: ws_connect(heartbeat=20.0)
BOOK_RETRY_S = 2.0                                     # ... a connection that fails: sleep 2 s, then again
CHAIN_BEAT_S = 20.0                                    # the chain socket's client (bot/ws_data.py): ws_connect(heartbeat=20.0),
CHAIN_RETRY_S = 2.0                                    # ... and after a connection that fails: sleep 2 s, then again
BOOK_PING_S = 10.0                                     # ... and its own text PING every 10 s from the connection's opening


OTHERS = ("book", "trade", "quote", "kline_1m", "kline_5m")
#   (2.4) the sockets beside the two price sockets whose stretches a plan may hold: Polymarket's book feed, and Binance's
#   trades, best bid and ask, and the two candle streams. A name that is not there: up all through.


def book_from_record(folder):
    return sock_from_record(folder, "book")


def sock_from_record(folder, name):
    """A simulator run's sockets.csv -> [[from, to], ...]: the stretches in which a socket of the bot's of this name ("book",
    "trade", "quote", "kline_1m", "kline_5m") was open and served (the union over its connections: with inputs.book_both
    or inputs.binance_both it keeps two); None when one was up all through or the run kept no record. Before its first
    connection and after its last counts as up, as for the price sockets."""
    p = os.path.join(folder, "sockets.csv")
    if not os.path.exists(p):
        return None
    socks, refused = {}, None
    with open(p, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["socket"] != name:
                continue
            t = float(r["unix"])
            if r["event"] == "refused":
                refused = t if refused is None else refused
                continue
            s = socks.setdefault(int(r["n"]), {"open": None, "end": None, "why": "", "sub": None})
            if r["event"] == "open":
                s["open"] = t
            elif r["event"] == "subscribed" and s["sub"] is None:
                s["sub"] = t                           # (its first list took effect: it is served from here)
            elif r["event"] == "end" and s["end"] is None:
                s["end"], s["why"] = t, r["why"]
    iv = sorted([s["sub"] if s["sub"] is not None else s["open"], s["end"] if s["end"] is not None else NEVER, s["why"]]
                for s in socks.values() if s["open"] is not None)
    if not iv:
        return None
    if not (refused is not None and refused < iv[0][0]):
        iv[0][0] = EVER
    last = max(range(len(iv)), key=lambda i: iv[i][1])
    if iv[last][2] in ("", "the bot closed it"):
        iv[last][1] = NEVER
    merged = []
    for a, b, _ in iv:                                 # the union
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if len(merged) == 1 and merged[0][0] == EVER and merged[0][1] == NEVER:
        return None
    return merged


def book_from_plan(edges, down, last_frame, t_from=EVER, t_to=NEVER, frames=None, text_pong=True, first_open=None):
    """The outage plan -> the same shape, by the book client's own rules (bot/ws_data.py PolymarketClobMarketStream):
    a socket the far end closed is connected again at once, and a connection that is refused 2 s later, again and again;
    a socket that went silent ([outages] book_stall) is given up by aiohttp's heartbeat (20 s: beat_lost), and then the
    same tries. Its subscription takes effect a round trip after the connection opens (feeds.reply_ms: frames["reply_s"]):
    a stretch starts there. last_frame(t): when the last book message the bot follows arrived by t (the recording's;
    exact.hear_for). text_pong: Polymarket answers the client's PING (every 10 s from the connection's opening) with
    PONG, a frame like any other ([connections] text_pong). edges, down: as from_plan."""
    return sock_from_plan("book", edges, down, last_frame, BOOK_HEARTBEAT_S, t_from, t_to, frames, served_after_reply=True,
                          pong_every=BOOK_PING_S if text_pong else 0.0, first_open=first_open)


BINANCE_BEAT_S = {"trade": 15.0, "quote": 15.0, "kline_1m": 20.0, "kline_5m": 20.0}     # ws_connect(heartbeat=...) of each (bot/ws_data.py)
BINANCE_PING_S = 20.0                                  # Binance pings every connection this often ([connections] binance_ping_s): frames
BINANCE_SHORT_S = 1.0                                  # inputs.binance_both: a connection that lasted under this is tried again 2 s later


def sock_from_plan(name, edges, down, last_frame, beat_s, t_from=EVER, t_to=NEVER, frames=None, served_after_reply=False, pong_every=0.0,
                   ping_every=0.0, short_s=0.0, retry_s=BOOK_RETRY_S, life_s=0.0, first_open=None):
    """(2.4) The outage plan -> [[from, to], ...] for one of the bot's sockets whose client is a plain aiohttp loop (the book
    feed's, Binance's trades, best bid and ask and candles): a socket the far end closed is connected again at once (one
    that lasted under short_s: retry_s later), a refused connection retry_s later, again and again; a socket that went
    silent is given up by aiohttp's heartbeat (beat_s: beat_lost), and then the same tries. None: up all through.
    last_frame(t): when its last message arrived by t. Frames that are no messages count too: the far end's ping every
    ping_every from the connection's opening (Binance), the PONG to the client's own PING every pong_every (the book
    feed). served_after_reply: the stretch starts a round trip after the opening (the book feed's subscription).
    life_s (2.4): the far end closes a connection that is this old (Binance: connections.binance_life_h, 24 hours), and the
    client connects again as after any close; 0: never. first_open: when the bot's first connection was answered (unix;
    exact.first_open: its start, a read, a connection); not given: a connection's time into the stretch."""
    fr = dict(FRAMES, **(frames or {}))
    phase, reply = float(fr["phase_s"]), float(fr["reply_s"])
    base = "kline" if str(name).startswith("kline") else name
    mine = sorted((float(at), how) for at, names, how in edges if base in names and t_from <= at <= t_to)
    is_down = lambda t: bool(down(name, t))
    first_open = float(first_open) if first_open is not None else (t_from if t_from > EVER else (mine[0][0] if mine else 0.0)) + _CONNECT[0]
    life_s = float(life_s or 0.0)
    if life_s > 0 and first_open + life_s <= t_to:     # its connections grow old inside the stretch: the outages and those ends, in turn
        return _with_life(name, mine, is_down, last_frame, beat_s, t_from, t_to, fr, served_after_reply, pong_every, ping_every,
                          short_s, retry_s, life_s, first_open)
    if not mine and not (t_from > EVER and bool(down(name, t_from))):
        return None
    shift = reply if served_after_reply else 0.0

    def tries(t):                                      # connected again from moment t on: when is it up
        t += _CONNECT[0]
        for _ in range(1000000):
            if not is_down(t):
                return t
            t += retry_s + _CONNECT[0]
        return NEVER
    iv, a, opened = [], EVER, first_open
    if t_from > EVER and is_down(t_from):
        opened = tries(t_from)
        a = opened + shift if opened < NEVER else NEVER
    for at, how in mine:
        if at < a or a >= NEVER:
            continue                                   # (an outage that began while it was not up)
        iv.append([a, at])
        if how == "drop":
            gone = at
        else:                                          # silent: aiohttp's heartbeat gives it up, then it tries
            f = max(float(last_frame(at)), opened)     # its last frame: a message, the opening's own answer,
            if pong_every > 0 and at - opened >= pong_every:      # ... the PONG to its last PING,
                f = max(f, opened + math.floor((at - opened - reply) / pong_every + 1e-9) * pong_every + reply)
            if ping_every > 0 and at - opened >= ping_every:      # ... or the far end's last ping
                f = max(f, opened + math.floor((at - opened) / ping_every + 1e-9) * ping_every)
            gone, _ = beat_lost(f, at, beat_s, phase, reply)
        opened = tries(gone + (retry_s if short_s > 0 and gone - opened < short_s else 0.0))
        a = opened + shift if opened < NEVER else NEVER
    if a < NEVER:
        iv.append([a, NEVER])
    iv = [x for x in iv if x[1] > x[0]]
    if len(iv) == 1 and iv[0][0] <= EVER and iv[0][1] >= NEVER:
        return None
    return iv


def _with_life(name, mine, is_down, last_frame, beat_s, t_from, t_to, fr, served_after_reply, pong_every, ping_every, short_s, retry_s,
               life_s, first_open):
    """sock_from_plan with connections that grow old (life_s): the same walk, where a connection opened at `opened` is
    also ended by the far end at opened + life_s (a close: the client connects again at once, as after an outage's drop)."""
    phase, reply = float(fr["phase_s"]), float(fr["reply_s"])
    shift = reply if served_after_reply else 0.0

    def tries(t):
        t += _CONNECT[0]
        for _ in range(1000000):
            if not is_down(t):
                return t
            t += retry_s + _CONNECT[0]
        return NEVER
    iv, a, opened, e = [], EVER, first_open, 0
    if t_from > EVER and is_down(t_from):
        opened = tries(t_from)
        a = opened + shift if opened < NEVER else NEVER
    for _ in range(10000000):
        if a >= NEVER:
            break
        while e < len(mine) and mine[e][0] < a:
            e += 1                                     # (an outage that began while it was not up)
        t_out, how = mine[e] if e < len(mine) else (NEVER, "drop")
        t_old = opened + life_s
        at = min(t_out, t_old)
        if at >= NEVER or at > t_to:
            break
        if t_old < t_out:
            how = "drop"
        else:
            e += 1
        iv.append([a, at])
        if how == "drop":
            gone = at
        else:
            f = max(float(last_frame(at)), opened)
            if pong_every > 0 and at - opened >= pong_every:
                f = max(f, opened + math.floor((at - opened - reply) / pong_every + 1e-9) * pong_every + reply)
            if ping_every > 0 and at - opened >= ping_every:
                f = max(f, opened + math.floor((at - opened) / ping_every + 1e-9) * ping_every)
            gone, _ = beat_lost(f, at, beat_s, phase, reply)
        opened = tries(gone + (retry_s if short_s > 0 and gone - opened < short_s else 0.0))
        a = opened + shift if opened < NEVER else NEVER
    if a < NEVER:
        iv.append([a, NEVER])
    iv = [x for x in iv if x[1] > x[0]]
    if len(iv) == 1 and iv[0][0] <= EVER and iv[0][1] >= NEVER:
        return None
    return iv


def prices_only(hear):
    """(2.4) The price sockets' part of a (cut) plan: None when both were up all through it, whatever the book feed did."""
    if not hear:
        return None
    full = lambda iv: len(iv) == 1 and iv[0][0] <= EVER and iv[0][1] >= NEVER
    if full(hear.get("bolt", [[EVER, NEVER]])) and full(hear.get("rtds", [[EVER, NEVER]])):
        return None
    return {k: v for k, v in hear.items() if k not in OTHERS}


def cut(hear, t0, t1):
    """The part that matters for [t0, t1]: None when every socket was up all through it."""
    if not hear:
        return None
    out = {"snapshot": int(hear.get("snapshot", 120))}
    plain = True
    for name in ("bolt", "rtds") + tuple(k for k in OTHERS if hear.get(k) is not None):
        iv = [[a, b] for a, b in hear.get(name, [[EVER, NEVER]]) if b > t0 and a < t1]
        if not (len(iv) == 1 and iv[0][0] <= t0 and iv[0][1] >= t1):
            plain = False
        elif name in OTHERS:
            continue                                   # (up all through this stretch: as if it had no entry)
        out[name] = [[EVER if a <= t0 else a, NEVER if b >= t1 else b] for a, b in iv]
    return None if plain else out


def up_of(hear, name, t0, t1):
    """One socket's stretches for [t0, t1] ([[from, to], ...]), or None when it was up all through it."""
    c = cut(hear, t0, t1)
    return None if not c else (c.get(name) or None)


# ----------------------------------------------------------------------------------------------- what it held when
def heard(src, sent, px, avg, hear, extra=None):
    """The recorded settlement prices (src: each one's own stamp; sent: when it is sent, rising; px; avg: its 60-second
    average) -> what reached the bot. extra (2.4, each connection its own path): {"bolt": f, "rtds": f} with
    f(a, t) -> the seconds the connection that was up from `a` adds to messages sent at moments t (an array).
    What reached the bot:
      bolt  (stamp, arrival, price, average) of every point its price-stream list took, in the order it took them. A
            point sent while the socket was subscribed arrives when it is sent; the snapshot's points arrive with the
            subscription. The bot's list only takes a point stamped later than its last (bot/polybolt.py handle).
      rtds  (stamp, arrival, price) of every price the live-data socket delivered.
      b_n   (2.4) beside bolt's: True for a point that came in a subscription's snapshot over a connection with no path
            of its own. The far end answers the subscription in the very turn it gets it, so the bot takes such a point
            up in the stretch of work that begins at that moment and stamps it with that moment; a point sent as a
            message waits, like any message, while the bot is at work (whole.py _price_of).
    hear None: both were always up."""
    src, sent, px, avg = (np.asarray(a, dtype=np.float64) for a in (src, sent, px, avg))
    n = len(sent)
    ex_b, ex_r = (extra or {}).get("bolt"), (extra or {}).get("rtds")
    r_arr = None
    if hear is None:
        idx, arr = np.arange(n), (sent if ex_b is None else sent + ex_b(EVER, sent))
        snp = np.zeros(n, dtype=bool)
        r_idx = np.arange(n)
        if ex_r is not None:
            r_arr = sent + ex_r(EVER, sent)
    else:
        snap = int(hear.get("snapshot", 120))
        parts_i, parts_a, parts_n = [], [], []
        for a, b in hear.get("bolt", []):
            lo, hi = int(np.searchsorted(sent, a, side="right")), int(np.searchsorted(sent, b, side="left"))
            if a > EVER and snap > 0 and lo > 0:       # the subscription's snapshot: the latest points sent by then
                s_i = np.arange(max(0, lo - snap), lo)
                parts_i.append(s_i)
                parts_a.append(np.full(len(s_i), float(a) + (float(ex_b(a, np.array([float(a)]))[0]) if ex_b is not None else 0.0)))
                parts_n.append(np.full(len(s_i), ex_b is None, dtype=bool))
            if hi > lo:
                at_ = sent[lo:hi] if ex_b is None else sent[lo:hi] + ex_b(a, sent[lo:hi])
                keep_ = at_ < b                        # (a point still on its way when the connection ended never arrived)
                parts_i.append(np.arange(lo, hi)[keep_])
                parts_a.append(at_[keep_])
                parts_n.append(np.zeros(int(keep_.sum()), dtype=bool))
        idx = np.concatenate(parts_i).astype(np.int64) if parts_i else np.zeros(0, dtype=np.int64)
        arr = np.concatenate(parts_a) if parts_a else np.zeros(0)
        snp = np.concatenate(parts_n) if parts_n else np.zeros(0, dtype=bool)
        r_parts, r_at = [], []
        for a, b in hear.get("rtds", []):
            ri = np.arange(int(np.searchsorted(sent, a, side="right" if a > EVER else "left")), int(np.searchsorted(sent, b, side="left")))
            if ex_r is not None and len(ri):
                at_ = sent[ri] + ex_r(a, sent[ri])
                ri, at_ = ri[at_ < b], at_[at_ < b]
                r_at.append(at_)
            r_parts.append(ri)
        r_idx = np.concatenate(r_parts).astype(np.int64) if r_parts else np.zeros(0, dtype=np.int64)
        if ex_r is not None:
            r_arr = np.concatenate(r_at) if r_at else np.zeros(0)
    s = src[idx]
    if len(s):
        before = np.r_[-np.inf, np.maximum.accumulate(s)[:-1]]
        took = s > before
        idx, arr, snp = idx[took], arr[took], snp[took]
    return {"b_s": src[idx], "b_a": np.asarray(arr, dtype=np.float64), "b_p": px[idx], "b_v": avg[idx], "b_n": snp,
            "r_s": src[r_idx], "r_a": sent[r_idx] if r_arr is None else np.asarray(r_arr, dtype=np.float64), "r_p": px[r_idx]}


def chain_heard(spec, src, px, t_from, t_to, extra=None, marks=False):
    """(2.4) What the bot's chain socket gave it between t_from and t_to -> (arrival, price) arrays, in order.
    marks: -> (arrival, price, answer): answer True for a call's answer over a connection with no path of its own (the
    node answers in the very turn it gets the call: the bot takes it up in the stretch that begins then; a log is a
    message, and waits like one while the bot is at work).
    spec (the layout's feeds["chain"]; None: the bot has no chain socket):
      {"file": <a run's chainlink.csv>, ...}     a replay: the rows the run wrote (a call's answer, a log; not the reads over HTTP)
      {"open": unix, "up": [[opened, closed or None], ...] (2.4: under a node outage; not given: open for good),
       "every_s": 5.0, "answer_s": .., "seen_s": .., "logs": bool, "deviation_pct": .., "heartbeat_s": ..,
       "write_s": .., "block_s": .., "write_spread_s": .., "seed": .., "rounds": <a rounds file or None>}
                                             a sweep: the bot asks when its socket opens and every every_s after, the
                                             answer is back answer_s later and holds the newest round a node has by
                                             then; with logs, each round's log comes too, the moment a node has it
    src, px: the settlement-price recording (each price's own stamp, rising or not; the price): what the model's rounds
    are written from. extra: f(a, t) of the chain connection's own path (features.Conns.extra), or None."""
    empty = (np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)) if marks else (np.zeros(0), np.zeros(0))
    if not spec:
        return empty
    if spec.get("file"):
        ts, ps, cs = [], [], []
        try:
            with open(spec["file"], newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["what"] in ("call", "log"):
                        ts.append(float(r["unix"]))
                        ps.append(float(r["price"]))
                        cs.append(r["what"] == "call")
        except OSError:
            return empty
        at, pr, ca = np.asarray(ts, dtype=np.float64), np.asarray(ps, dtype=np.float64), np.asarray(cs, dtype=bool)
    else:
        import sim_exchange as CF
        rounds = CF.load_rounds(spec["data"], spec.get("symbol", "BTCUSDT")) if spec.get("data") else None
        if rounds is None:
            o = np.argsort(np.asarray(src, dtype=np.float64), kind="stable")
            rounds = CF.model_rounds(np.asarray(src, dtype=np.float64)[o], np.asarray(px, dtype=np.float64)[o], spec.get("deviation_pct", 0.1),
                                     spec.get("heartbeat_s", 27.0), spec.get("write_s", 6.0), spec.get("block_s", 2.0),
                                     spec.get("write_spread_s", 0.0), spec.get("seed", 0))
        tb, ans, _ = rounds
        seen = tb + float(spec.get("seen_s", 0.0))
        every, ans_s = max(0.05, float(spec.get("every_s", 5.0))), float(spec.get("answer_s", 0.0))
        # (2.4) the stretches the socket is open (spec["up"]: [[opened, closed or None], ...]; none given: from "open" on, for
        # good): on each the bot asks as it opens and every every_s after; an answer that would come back after the socket
        # closed never comes; a log comes only while it is open
        ups = spec.get("up") or [[float(spec.get("open", t_from)), None]]
        parts_at, open_m = [], np.zeros(len(seen), dtype=bool)
        for o_k, e_k in ups:
            o_k, e_k = float(o_k), (t_to + every if e_k is None else float(e_k))
            first = o_k + ans_s
            k0 = max(0, int(math.floor((t_from - first) / every)))
            a_k = first + every * np.arange(k0, max(k0, int(math.floor((min(t_to, e_k) - first) / every)) + 1))
            parts_at.append(a_k[(a_k <= e_k) & (a_k >= first - 1e-9)])
            open_m |= (seen >= o_k) & (seen <= e_k)
        at = np.concatenate(parts_at) if parts_at else np.zeros(0)
        i = np.searchsorted(seen, at, side="right") - 1
        at, pr = at[i >= 0], ans[np.clip(i, 0, None)][i >= 0]
        ca = np.ones(len(at), dtype=bool)
        if spec.get("logs"):
            keep = (seen >= t_from) & (seen <= t_to) & open_m
            at, pr, ca = np.r_[at, seen[keep]], np.r_[pr, ans[keep]], np.r_[ca, np.zeros(int(keep.sum()), dtype=bool)]
            o = np.argsort(at, kind="stable")
            at, pr, ca = at[o], pr[o], ca[o]
    keep = (at >= t_from) & (at <= t_to)
    at, pr, ca = at[keep], pr[keep], ca[keep]
    if extra is not None and len(at):
        at = at + extra(EVER, at)
        o = np.argsort(at, kind="stable")
        at, pr, ca = at[o], pr[o], np.zeros(len(at), dtype=bool)
    return (at, pr, ca) if marks else (at, pr)


def averages(src, px, window_s=60.0):
    """Each recorded price's 60-second average as Polymarket's stream sends it with that price: the mean of the prices
    stamped in the window_s up to its own stamp (services.py OracleSource), in the order they are sent."""
    src, px = np.asarray(src, dtype=np.float64), np.asarray(px, dtype=np.float64)
    out = np.empty(len(px))
    lo, total = 0, 0.0
    for i in range(len(px)):                           # (the simulator's own running sum, with its own rounding: a point leaves
        total += px[i]                                 # the window when its stamp is window_s or more behind)
        while lo < i and src[lo] <= src[i] - window_s:
            total -= px[lo]
            lo += 1
        out[i] = total / (i - lo + 1)
    return out


class Price:
    """The settlement price as the bot holds it at a moment (main.py update_loop): the price stream's newest live price
    while one arrived within FRESH_S, else the live-data socket's last price whatever its age."""

    def __init__(self, h, prices=True):
        self.h = h
        self.prices = bool(prices)                     # (2.3) price_stream.prices: off, the stream's live price is not the bot's
                                                       # price, its average is not the strike, and its ticks wake nothing
        # (2.4) the chain's answer (h["c_a"], h["c_p"]: chain_heard) is the bot's price while neither of Polymarket's
        # sockets has ever given it one; it has no stamp the bot looks at, and the bot takes it as fresh
    def at(self, t, side="right"):
        """-> (price, fresh, received at) at moments t (arrays); price NaN when it has never had one. side "right": a
        price that arrives at the very moment counts (a pass woken by it); "left": only what came before."""
        h = self.h
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        nan = np.full(len(t), np.nan)
        if len(h["b_a"]):
            ib = np.searchsorted(h["b_a"], t, side=side) - 1
            jb = np.clip(ib, 0, None)
            b_ok = (ib >= 0) & (t - h["b_a"][jb] <= FRESH_S) & self.prices
            b_px, b_at = h["b_p"][jb], h["b_a"][jb]
        else:
            b_ok, b_px, b_at = np.zeros(len(t), dtype=bool), nan, nan
        if len(h["r_a"]):
            ir = np.searchsorted(h["r_a"], t, side=side) - 1
            jr = np.clip(ir, 0, None)
            r_has = ir >= 0
            r_px, r_at = np.where(r_has, h["r_p"][jr], np.nan), np.where(r_has, h["r_a"][jr], np.nan)
        else:
            r_px, r_at = nan, nan
        price = np.where(b_ok, b_px, r_px)
        got = np.where(b_ok, b_at, r_at)
        ca = h.get("c_a")
        if ca is not None and len(ca):
            ic = np.searchsorted(ca, t, side=side) - 1
            use_c = ~np.isfinite(price) & (ic >= 0)
            price = np.where(use_c, h["c_p"][np.clip(ic, 0, None)], price)
            got = np.where(use_c, t, got)              # (no stamp: as good as received this moment, as the bot takes it)
        with np.errstate(invalid="ignore"):
            fresh = np.isfinite(price) & (t - got <= FRESH_S)
        return price, fresh, got

    def one(self, t):
        p, f, g = self.at([t])
        return float(p[0]), bool(f[0]), float(g[0])

    def average(self, boundary, tol=2.0):
        """(value, when the bot has it) of the 60-second average for a window boundary: the first point its list holds
        stamped at or after it, if within tol (bot/polybolt.py twap_point_at); (None, None) when it never gets one. A
        point taken later with a stamp further on does not change the answer once one is in: the list is in stamp order
        and the first at or after the boundary stays the first."""
        h = self.h
        j = int(np.searchsorted(h["b_s"], boundary - 1e-6, side="left"))
        if j >= len(h["b_s"]) or h["b_s"][j] - boundary > tol:
            return None, None
        return float(h["b_v"][j]), float(h["b_a"][j])

    def wakes(self, start, t_to):
        """When a price stamped at or after `start` reaches the bot before t_to, over either socket: each one runs its
        loop's next pass at once while the window has no strike (_on_poly_chainlink_tick)."""
        h = self.h
        a = np.concatenate([h["b_a"][h["b_s"] >= start], h["r_a"][h["r_s"] >= start]]) if self.prices else h["r_a"][h["r_s"] >= start]
        return np.unique(a[(a >= start) & (a < t_to)])

    def arrivals(self):
        """Every moment a price reaches the bot over either socket, or (2.4) the chain's answer over its chain socket
        (each one wakes its entry check)."""
        ca = self.h.get("c_a")
        ca = np.zeros(0) if ca is None else ca
        return np.unique(np.concatenate([self.h["b_a"], self.h["r_a"], ca])) if self.prices else np.unique(np.concatenate([self.h["r_a"], ca]))


def window_strike(price, start, end, step, tol=2.0):
    """How the bot gets window [start, end)'s strike (main.py update_loop: mark_window_open, _ps_strike) -> a dict:
      k1, t1    its first strike and the pass that has it (unix; NaN, inf when it never has one: the window is not traded)
      k2, t2    Polymarket's average taking over from the bot's own strike at a later pass (NaN, inf when it does not)
      own       k1 is the bot's own strike (the live price it held at that pass), not Polymarket's average
      bare      the passes before t1: they decide nothing (no strike), and still look at the window before
      k_avg, t_avg   Polymarket's average for the start and when the bot has it (NaN, inf: never)
    The passes: one 2 ms after the open, then every `step`; and at once whenever a price stamped at or after the open
    arrives while the window has no strike (so the first such price runs a pass the moment it arrives)."""
    inf = float("inf")
    k_avg, t_avg = price.average(start, tol)
    k_avg, t_avg = (float("nan"), inf) if k_avg is None else (k_avg, max(t_avg, start))
    wakes = price.wakes(start, end)
    out = {"k1": float("nan"), "t1": inf, "k2": float("nan"), "t2": inf, "own": False, "bare": [], "k_avg": k_avg, "t_avg": t_avg}
    use_avg = getattr(price, "prices", True)           # (2.3) price_stream.prices off: the strike is the bot's own, always
    wi = 0
    T = start + OPEN_PASS_S
    if len(wakes) and wakes[0] < T:
        T = float(wakes[0])
    own = None
    while T < end:
        if own is None and 0.0 <= T - start < CAPTURE_S:
            p, fresh, got = price.one(T)
            if fresh and p > 0 and (got >= start or T - start >= STRIKE_WAIT_S):
                own = p
        if use_avg and t_avg <= T:                     # Polymarket's average is in the bot's list: that is the strike
            out["k1"], out["t1"], out["own"] = k_avg, T, False
            return out
        if own is not None:                            # its own strike: no more wake-ups, a pass every step from here
            out["k1"], out["t1"], out["own"] = own, T, True
            if use_avg and t_avg < inf:
                T2 = T + math.ceil((t_avg - T) / step - 1e-9) * step      # the first of those passes at or after the average
                if T2 < end:
                    out["k2"], out["t2"] = k_avg, T2
            return out
        out["bare"].append(T)
        while wi < len(wakes) and wakes[wi] <= T:
            wi += 1
        nxt = T + step
        if wi < len(wakes) and wakes[wi] < nxt:
            nxt = float(wakes[wi])
        T = nxt
    return out

# === botcandles ===
"""(2.4) The bot's two candle lists as Binance's candle streams fill them, and what the bot works out from them.

The bot keeps 240 one-minute and 200 five-minute candles (bot/ws_data.py BinanceKlineStream) and its once-a-second pass
reads volatility, RSI, the Heikin-Ashi streaks, ADX and its two other volatility models off those lists (main.py
update_loop, bot/indicators.py). The entry check between two passes uses the last pass's numbers. So what the bot holds
at a moment is: the lists as the candle MESSAGES that had reached it by then left them, and the bot's own sums over them.

Up to 2.3 the layout (features.py) worked these out from the trades by their own times with running sums over the whole
day: close, and not the same (the forming candle held trades that had not arrived yet; the averages ran over all history
where the bot's run over its list). This module does it the bot's way, message by message:

  Stream       one interval's candle messages as the simulator's Binance sends them (services.Kline, KlineSource): a trade
               goes into the candle of its own time when it ARRIVES; pushes sit on the clock every feeds.kline_every_s
               ([candles] phase_ms later); a candle ends when a trade of a later one arrives, or a second after its time
               is up; its last message (closed) goes out at the next push, with what had arrived by then, and the forming
               candle's message after it when it changed ([candles] close_ms holds both back; close_on = "trade" sends the
               closed one the moment a trade ends it).
  BotList      the bot's list under those messages: the same candle again replaces the last one, a newer one is added
               (the oldest goes past the limit), a gap of more than a candle and a half makes the bot ask Binance for the
               whole list again over REST (the answer REPLACES the list: closed candles only, as the simulator serves them).
  one_minute(), five_minute()   the bot's own formulas on a list, to the last digit: the same operations in the same order.
  events()     runs both lists over a day's messages -> for each list the moments it changed and the numbers after each.

Nothing here reads the bot: the formulas were ported once and are checked against a run's own record (decisions.csv has
the bot's volatility, RSI, ADX and exhaustion flags at every pass: gpu_check.py)."""
import math

import numpy as np

GRACE_MS = 1000                                        # services.Kline.GRACE_MS
LIMITS = {60: 240, 300: 200}                           # bot/main.py: BinanceKlineStream(symbol, "1m", 240), ("5m", 200)
INF, NAN = float("inf"), float("nan")
FOUR_LN2 = 4.0 * math.log(2.0)


def ticks_of(t_from, t_to, every, phase_s=0.0, run_from=None):
    """The moments of Binance's regular candle pushes in [t_from, t_to]: on the clock (every `every` seconds from midnight,
    phase_s later), or with run_from counted from where a run's replay started (candles.phase = "run")."""
    if run_from is not None:
        out, t = [], float(run_from) + every
        while t <= t_to:
            if t >= t_from:
                out.append(t)
            t = t + every
        return np.asarray(out, dtype=np.float64)
    k0 = math.floor((t_from - phase_s) / every) + 1
    k1 = math.floor((t_to - phase_s) / every)
    return np.arange(k0, k1 + 1, dtype=np.float64) * every + phase_s


def _px(x):
    """A price as the message words it (two decimals) and the bot reads it."""
    return float("%.2f" % x)


class Stream:
    """One interval's candles as the simulator's Binance makes them from the trades (services.Kline + KlineSource).
    arr_t: when each trade arrives at Binance's candle maker (rising); ex_ms: its own time in ms; px: its price;
    ticks: the push moments (rising). messages(): what goes out; forming(t): the candle in the making at a moment (what a
    REST read of the list has as its last row)."""

    def __init__(self, arr_t, ex_ms, px, step_ms, ticks, close_s=0.0, on_trade=False, run_from=None):
        self.run_from = None if run_from is None else float(run_from)
        self.arr_t = np.asarray(arr_t, dtype=np.float64)
        self.ex_ms = np.asarray(ex_ms, dtype=np.int64)
        self.px = np.asarray(px, dtype=np.float64)
        self.step, self.ticks = int(step_ms), np.asarray(ticks, dtype=np.float64)
        self.close_s, self.on_trade = float(close_s), bool(on_trade)
        self.bucket = self.ex_ms - self.ex_ms % self.step
        self.top = np.maximum.accumulate(self.bucket) if len(self.bucket) else self.bucket
        self.ob = np.argsort(self.bucket, kind="stable")
        ub, first = np.unique(self.bucket[self.ob], return_index=True)
        self.bounds = np.r_[first, len(self.ob)]
        self.where = {int(b): j for j, b in enumerate(ub.tolist())}
        self.cache = {}

    def content(self, b, n):
        """The candle of bucket b from its trades among the first n that arrived: open is the earliest by its own time
        (the first to arrive of two at one ms), close the latest (the last to arrive), high and low over all."""
        a = self.cache.get(b)
        if a is None:
            j = self.where.get(b)
            if j is None:
                return None
            idx = self.ob[self.bounds[j]:self.bounds[j + 1]]       # (in the order they arrived: the sort is stable)
            ms_b, p_b = self.ex_ms[idx], self.px[idx]
            ar = np.arange(len(idx))
            lo_ms, hi_ms = np.minimum.accumulate(ms_b), np.maximum.accumulate(ms_b)
            oi = np.maximum.accumulate(np.where(np.r_[True, ms_b[1:] < lo_ms[:-1]], ar, 0))
            ci = np.maximum.accumulate(np.where(np.r_[True, ms_b[1:] >= hi_ms[:-1]], ar, 0))
            a = self.cache[b] = (idx, p_b[oi], np.maximum.accumulate(p_b), np.minimum.accumulate(p_b), p_b[ci])
            if len(self.cache) > 8:
                del self.cache[next(iter(self.cache))]
        k = int(np.searchsorted(a[0], n, side="left"))
        if k <= 0:
            return None
        return (_px(a[1][k - 1]), _px(a[2][k - 1]), _px(a[3][k - 1]), _px(a[4][k - 1]))

    def forming(self, t):
        """(open ms, o, h, l, c) of the candle in the making at t, or None: the one of the latest candle a trade has arrived
        for, unless a push has ended it (a second after its time was up)."""
        n = int(np.searchsorted(self.arr_t, t, side="right"))
        if n <= 0:
            return None
        b = int(self.top[n - 1])
        k = int(np.searchsorted(self.ticks, t, side="right")) - 1
        if k >= 0 and int(float(self.ticks[k]) * 1000) >= b + self.step + GRACE_MS:
            return None
        c = self.content(b, n)
        return None if c is None else (b,) + c

    def messages(self):
        """[(when sent, the candle's open time in ms, open, high, low, close, closed?)] in the order they go out."""
        arr_t, bucket, ticks, step_ms, close_s = self.arr_t, self.bucket, self.ticks, self.step, self.close_s
        out = []
        nk = np.searchsorted(arr_t, ticks, side="right")   # (a trade at a push's very instant is in it: the trades go first)
        cur, done, dirty, n_prev = None, -1, False, 0
        closed = []
        if self.run_from is not None:                      # candles.phase = "run": the pushes count from a run's start, and the
            # simulator's warm-up has put the ten minutes of trades before it through the candle maker with no push
            # (services.BinanceSource.warm): the candle in the making is there, nothing waits to go out, the first push sends it
            lo_t = math.floor(self.run_from / 300.0) * 300.0 - 300.0 - 5.0
            n_lo, n0 = int(np.searchsorted(arr_t, lo_t, side="left")), int(np.searchsorted(arr_t, self.run_from, side="left"))
            if n0 > n_lo:
                tops = np.maximum.accumulate(bucket[n_lo:n0])
                cur = int(tops[-1])
                older = tops[tops < cur]
                done = int(older[-1]) if len(older) else -1
                dirty = True
            n_prev = n0

        def send_closed(now, n):
            held = [b for b in closed if now < (b + step_ms) / 1000.0 + close_s] if close_s > 0 else []
            for b in closed:
                if b not in held:
                    c = self.content(b, n)
                    if c is not None:
                        out.append((now, b) + c + (True,))
            closed[:] = held
            return held
        for k in range(len(ticks)):
            now, n1 = float(ticks[k]), int(nk[k])
            if n1 > n_prev:
                seg = bucket[n_prev:n1]
                starts = [0] + ((np.flatnonzero(seg[1:] != seg[:-1]) + 1).tolist() if len(seg) > 1 else [])
                for s_i in starts:                         # the trades since the last push, a stretch of one candle at a time
                    kb = int(seg[s_i])
                    if cur is not None and kb == cur:
                        dirty = True
                    elif kb > done and (cur is None or kb > cur):
                        if cur is not None:                # a trade of a later candle ends this one
                            closed.append(cur)
                            done = cur
                            if self.on_trade:              # candles.close_on = "trade": its last message goes out now
                                send_closed(float(arr_t[n_prev + s_i]), n_prev + s_i + 1)
                        cur, dirty = kb, True
                    # (else: late for a candle that has ended: in its last message if that has not gone out, else dropped)
                n_prev = n1
            if cur is not None and int(now * 1000) >= cur + step_ms + GRACE_MS:
                closed.append(cur)                         # its time is up and no trade has opened the next one
                done, cur = cur, None
            held = send_closed(now, n1)
            if not held:
                if cur is not None and dirty:
                    c = self.content(cur, n1)
                    if c is not None:
                        out.append((now, cur) + c + (False,))
                dirty = False
        out.sort(key=lambda m: m[0])                       # (stable: at one moment in the order they were made)
        return out


class BotList:
    """bot/ws_data.py BinanceKlineStream's list of candles: (open time ms, open, high, low, close), oldest first."""

    def __init__(self, step_s):
        self.step, self.limit = int(step_s) * 1000, LIMITS.get(int(step_s), 240)
        self.T, self.O, self.H, self.L, self.C = [], [], [], [], []
        self.ver = 0                                   # moves whenever anything but its last candle's numbers changes
        self.pre = {}                                  # the sums up to its last candle, kept while ver stands (_pre)

    def set(self, rows):
        """set_candles: the list is replaced (Binance's REST answer): no candle twice, the newest `limit`."""
        seen, ded = set(), []
        for r in sorted(rows, key=lambda r: r[0]):
            if r[0] not in seen:
                seen.add(r[0])
                ded.append(r)
        ded = ded[-self.limit:]
        self.T, self.O, self.H, self.L, self.C = ([r[i] for r in ded] for i in range(5))
        self.ver += 1

    def update(self, t, o, h, l, c):
        """_update_candle -> True when the bot asks Binance for the whole list again (its _backfill_gap)."""
        if not self.T:
            self._add(t, o, h, l, c)
            return True
        last = self.T[-1]
        if t == last:
            self.O[-1], self.H[-1], self.L[-1], self.C[-1] = o, h, l, c
            return False
        if t > last:
            ask = (t - last) > self.step * 1.5 or len(self.T) < 15
            self._add(t, o, h, l, c)
            if len(self.T) > self.limit:
                for a in (self.T, self.O, self.H, self.L, self.C):
                    a.pop(0)
            return ask
        self.ver += 1
        for i, x in enumerate(self.T):
            if x == t:
                self.O[i], self.H[i], self.L[i], self.C[i] = o, h, l, c
                return False
        rows = sorted(list(zip(self.T, self.O, self.H, self.L, self.C)) + [(t, o, h, l, c)], key=lambda r: r[0])[-self.limit:]
        self.T, self.O, self.H, self.L, self.C = ([r[i] for r in rows] for i in range(5))
        return False

    def _add(self, t, o, h, l, c):
        self.T.append(t)
        self.O.append(o)
        self.H.append(h)
        self.L.append(l)
        self.C.append(c)
        self.ver += 1


# ---------------------------------------------------------------------------------------------- the bot's formulas
def ewma_vol(C, span, bar_s):
    """bot/indicators.py ewma_vol_per_sqrt_s: the last max(120, 4 * span) closes; the first 10 squared returns' mean, then
    var = lam * var + alpha * r^2 down the rest; per square-root second. NaN where the bot has None."""
    closes = C[-max(120, int(span) * 4):]
    if len(closes) < 12:
        return NAN
    rets = np.diff(np.log(np.asarray(closes, dtype=float)))
    if len(rets) < 10:
        return NAN
    alpha = 2.0 / (max(2, int(span)) + 1.0)
    lam = 1.0 - alpha
    var = float(np.mean(rets[:10] ** 2))
    for r in rets[10:].tolist():
        var = lam * var + alpha * (r * r)
    if var <= 0.0:
        return NAN
    return float(math.sqrt(var) / math.sqrt(float(bar_s)))


def rsi(C, period):
    """bot/indicators.py compute_rsi, which is ta's RSIIndicator over every close of the list (pandas' ewm with
    alpha = 1 / period, adjust off: each step (old * avg + new * x) / (old + new), left alone when x is the average).
    The pass asks for it from 15 closes on. NaN where the bot has None."""
    n, period = len(C), int(period)
    if n < 15 or n < period:
        return NAN
    a = 1.0 / period
    alpha = 1.0 / (1.0 + (1.0 - a) / a)
    old, new = 1.0 - alpha, alpha
    up = dn = 0.0
    prev = C[0]
    for x in C[1:]:
        d = x - prev
        prev = x
        u = d if d > 0 else 0.0
        v = -d if d < 0 else 0.0
        if up != u:
            up = (old * up + new * u) / (old + new)
        if dn != v:
            dn = (old * dn + new * v) / (old + new)
    if dn == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + up / dn))


def ha_streak(O, H, L, C):
    """compute_heiken_ashi + count_consecutive over the list: (the last candle's colour is green?, how many of that colour
    in a row at the end); (None, 0) under two candles."""
    n = len(C)
    if n < 2:
        return None, 0
    ho = (O[0] + C[0]) / 2
    hc = (O[0] + H[0] + L[0] + C[0]) / 4
    green, count = hc >= ho, 1
    for i in range(1, n):
        ho = (ho + hc) / 2
        hc = (O[i] + H[i] + L[i] + C[i]) / 4
        g = hc >= ho
        count = count + 1 if g == green else 1
        green = g
    return green, count


def realized(C, lookback=300):
    """realized_drift_vol: (mean, standard deviation) of the log returns between the last `lookback` closes; (NaN, NaN)
    where the bot has (None, None)."""
    closes = C[-lookback:]
    if len(closes) < 20:
        return NAN, NAN
    rets = np.diff(np.log(np.asarray(closes, dtype=float)))
    if len(rets) < 10:
        return NAN, NAN
    return float(np.mean(rets)), float(np.std(rets))


def regime(C5, long_lookback=300, short_lookback=12, hot_ratio=1.5):
    """regime_vol_drift_per_s: (volatility per square-root second, drift per second); (NaN, 0.0) where the bot has (None, 0)."""
    drift_long, sigma_long = realized(C5, long_lookback)
    if not sigma_long == sigma_long or sigma_long <= 0.0:
        return NAN, 0.0
    closes_s = C5[-(short_lookback + 1):]
    sigma_short = None
    if len(closes_s) >= 6:
        rets_s = np.diff(np.log(np.asarray(closes_s, dtype=float)))
        if len(rets_s) >= 5:
            sigma_short = float(np.std(rets_s))
    if sigma_short is not None and sigma_short > sigma_long:
        ratio = sigma_short / sigma_long
        w = min(1.0, max(0.0, (ratio - 1.0) / max(1e-6, float(hot_ratio) - 1.0)))
        sigma_eff = w * sigma_short + (1.0 - w) * sigma_long
    else:
        sigma_eff = sigma_long
    return float(sigma_eff) / math.sqrt(300.0), float(drift_long or 0.0) / 300.0


def parkinson(H, L, C, short_bars=5, bar_s=60.0):
    """parkinson_vol_per_sqrt_s: the last short_bars candles' high-low ranges, scaled onto the close-to-close size of the
    last 240; NaN where the bot has None."""
    n = len(C)
    if not n or n < max(3, int(short_bars)):
        return NAN

    def pk(hs, ls):
        vals = []
        for h, l in zip(hs, ls):
            if h > 0 and l > 0 and h >= l:
                lr = math.log(h / l)
                vals.append((lr * lr) / FOUR_LN2)
        if not vals:
            return None
        var = sum(vals) / len(vals)
        return math.sqrt(var) if var > 0.0 else None
    pk_short = pk(H[-int(short_bars):], L[-int(short_bars):])
    if pk_short is None or pk_short <= 0.0:
        return NAN
    scale = 1.0
    pk_all = pk(H[-240:], L[-240:])
    closes = C[-240:]
    if pk_all and pk_all > 0.0 and len(closes) >= 12:
        rets = np.diff(np.log(np.asarray(closes, dtype=float)))
        if len(rets) >= 10:
            c2c_all = float(np.sqrt(np.mean(rets * rets)))
            if c2c_all > 0.0:
                scale = min(2.0, max(0.5, c2c_all / pk_all))
    return float((pk_short * scale) / math.sqrt(float(bar_s)))


def adx(H, L, C, period=14):
    """compute_adx: Wilder's ADX over the list; the pass asks for it from 29 candles on. NaN where the bot has None."""
    n = len(C)
    if n < 29 or n < (2 * period + 1):
        return NAN
    tr, pdm, mdm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        tr[i] = max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1]))
        up = H[i] - H[i - 1]
        dn = L[i - 1] - L[i]
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0.0) else 0.0
    atr, sp, sm = sum(tr[1:period + 1]), sum(pdm[1:period + 1]), sum(mdm[1:period + 1])
    k, adx_val = 0, None
    dxs = []
    for i in range(period, n):
        if i > period:
            atr = atr - atr / period + tr[i]
            sp = sp - sp / period + pdm[i]
            sm = sm - sm / period + mdm[i]
        pdi = (100.0 * sp / atr) if atr > 0.0 else 0.0
        mdi = (100.0 * sm / atr) if atr > 0.0 else 0.0
        denom = pdi + mdi
        dx = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0
        k += 1
        if k <= period:
            dxs.append(dx)
            if k == period:
                adx_val = sum(dxs) / period
        elif adx_val is not None:
            adx_val = (adx_val * (period - 1) + dx) / period
    return NAN if adx_val is None else adx_val


# The same sums, kept going: between two candles of a list only its LAST candle changes (a push every two seconds), so what
# every sum holds before that candle is worked out once per candle (BotList.ver says when it moved) and the last step is
# made per message. The operations and their order are the ones above: the numbers are the same to the last digit.
def _pre(lst, name, make):
    c = lst.pre
    if c.get("ver") != (lst.ver, len(lst.C)):
        c.clear()
        c["ver"] = (lst.ver, len(lst.C))
    v = c.get(name)
    if v is None:
        v = c[name] = make()
    return v


def _ewma_fast(lst, span, bar_s):
    closes = lst.C[-max(120, int(span) * 4):]
    if len(closes) < 12:
        return NAN
    rets = np.diff(np.log(np.asarray(closes, dtype=float)))
    if len(rets) < 11:
        return ewma_vol(lst.C, span, bar_s)
    alpha = 2.0 / (max(2, int(span)) + 1.0)
    lam = 1.0 - alpha

    def make():
        var = float(np.mean(rets[:10] ** 2))
        for r in rets[10:-1].tolist():
            var = lam * var + alpha * (r * r)
        return var
    r = float(rets[-1])
    var = lam * _pre(lst, ("ewma", span), make) + alpha * (r * r)
    if var <= 0.0:
        return NAN
    return float(math.sqrt(var) / math.sqrt(float(bar_s)))


def _rsi_fast(lst, period):
    C = lst.C
    n, period = len(C), int(period)
    if n < 15 or n < period:
        return NAN
    a = 1.0 / period
    alpha = 1.0 / (1.0 + (1.0 - a) / a)
    old, new = 1.0 - alpha, alpha

    def make():
        up = dn = 0.0
        prev = C[0]
        for x in C[1:-1]:
            d = x - prev
            prev = x
            u = d if d > 0 else 0.0
            v = -d if d < 0 else 0.0
            if up != u:
                up = (old * up + new * u) / (old + new)
            if dn != v:
                dn = (old * dn + new * v) / (old + new)
        return up, dn
    up, dn = _pre(lst, ("rsi", period), make)
    d = C[-1] - C[-2]
    u = d if d > 0 else 0.0
    v = -d if d < 0 else 0.0
    if up != u:
        up = (old * up + new * u) / (old + new)
    if dn != v:
        dn = (old * dn + new * v) / (old + new)
    if dn == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + up / dn))


def _ha_fast(lst):
    O, H, L, C = lst.O, lst.H, lst.L, lst.C
    n = len(C)
    if n < 2:
        return None, 0

    def make():
        ho = (O[0] + C[0]) / 2
        hc = (O[0] + H[0] + L[0] + C[0]) / 4
        green, count = hc >= ho, 1
        for i in range(1, n - 1):
            ho = (ho + hc) / 2
            hc = (O[i] + H[i] + L[i] + C[i]) / 4
            g = hc >= ho
            count = count + 1 if g == green else 1
            green = g
        return ho, hc, green, count
    ho, hc, green, count = _pre(lst, "ha", make)
    ho = (ho + hc) / 2
    hc = (O[-1] + H[-1] + L[-1] + C[-1]) / 4
    g = hc >= ho
    return g, (count + 1 if g == green else 1)


def _adx_fast(lst, period=14):
    H, L, C = lst.H, lst.L, lst.C
    n = len(C)
    if n < 29 or n < (2 * period + 1) or n - 1 <= period:
        return adx(H, L, C, period)

    def make():                                        # everything up to the candle before the last
        m = n - 1
        tr, pdm, mdm = [0.0] * m, [0.0] * m, [0.0] * m
        for i in range(1, m):
            tr[i] = max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1]))
            up = H[i] - H[i - 1]
            dn = L[i - 1] - L[i]
            pdm[i] = up if (up > dn and up > 0.0) else 0.0
            mdm[i] = dn if (dn > up and dn > 0.0) else 0.0
        atr, sp, sm = sum(tr[1:period + 1]), sum(pdm[1:period + 1]), sum(mdm[1:period + 1])
        k, adx_val, dxs = 0, None, []
        for i in range(period, m):
            if i > period:
                atr = atr - atr / period + tr[i]
                sp = sp - sp / period + pdm[i]
                sm = sm - sm / period + mdm[i]
            pdi = (100.0 * sp / atr) if atr > 0.0 else 0.0
            mdi = (100.0 * sm / atr) if atr > 0.0 else 0.0
            denom = pdi + mdi
            dx = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0
            k += 1
            if k <= period:
                dxs.append(dx)
                if k == period:
                    adx_val = sum(dxs) / period
            elif adx_val is not None:
                adx_val = (adx_val * (period - 1) + dx) / period
        return atr, sp, sm, k, adx_val, tuple(dxs)
    atr, sp, sm, k, adx_val, dxs = _pre(lst, ("adx", period), make)
    i = n - 1
    tr_i = max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1]))
    up = H[i] - H[i - 1]
    dn = L[i - 1] - L[i]
    pdm_i = up if (up > dn and up > 0.0) else 0.0
    mdm_i = dn if (dn > up and dn > 0.0) else 0.0
    atr = atr - atr / period + tr_i
    sp = sp - sp / period + pdm_i
    sm = sm - sm / period + mdm_i
    pdi = (100.0 * sp / atr) if atr > 0.0 else 0.0
    mdi = (100.0 * sm / atr) if atr > 0.0 else 0.0
    denom = pdi + mdi
    dx = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0
    k += 1
    if k <= period:
        if k == period:
            adx_val = sum(list(dxs) + [dx]) / period
    elif adx_val is not None:
        adx_val = (adx_val * (period - 1) + dx) / period
    return NAN if adx_val is None else adx_val


def _pk_term(h, l):
    if h > 0 and l > 0 and h >= l:
        lr = math.log(h / l)
        return (lr * lr) / FOUR_LN2
    return None


def _parkinson_fast(lst, short_bars=5, bar_s=60.0):
    H, L, C = lst.H, lst.L, lst.C
    n = len(C)
    if not n or n < max(3, int(short_bars)):
        return NAN
    short = [x for x in (_pk_term(h, l) for h, l in zip(H[-int(short_bars):], L[-int(short_bars):])) if x is not None]
    if not short:
        return NAN
    var = sum(short) / len(short)
    pk_short = math.sqrt(var) if var > 0.0 else None
    if pk_short is None or pk_short <= 0.0:
        return NAN
    return _pk_scale(lst, pk_short, bar_s)


def _pk_scale(lst, pk_short, bar_s):
    H, L, C = lst.H, lst.L, lst.C

    def make():                                        # the last 240 candles but the very last: their terms, kept (the logs are
        return [x for x in (_pk_term(h, l) for h, l in zip(H[-240:-1], L[-240:-1])) if x is not None]     # the work; the sum
    vals = _pre(lst, "pk", make)                       # itself is Python's own sum(), as in the bot: from 3.12 on it is a
    x = _pk_term(H[-1], L[-1])                         # compensated sum, and no running total gives its last digit)
    if x is not None:
        vals = vals + [x]
    pk_all = None
    if vals:
        var = sum(vals) / len(vals)
        pk_all = math.sqrt(var) if var > 0.0 else None
    scale = 1.0
    closes = C[-240:]
    if pk_all and pk_all > 0.0 and len(closes) >= 12:
        rets = np.diff(np.log(np.asarray(closes, dtype=float)))
        if len(rets) >= 10:
            c2c_all = float(np.sqrt(np.mean(rets * rets)))
            if c2c_all > 0.0:
                scale = min(2.0, max(0.5, c2c_all / pk_all))
    return float((pk_short * scale) / math.sqrt(float(bar_s)))


def one_minute(lst, rsi_period=14):
    """What a pass reads off the one-minute list: (volatility per sqrt second, RSI, green streak, red streak, the plain
    volatility of its returns, Parkinson's). The streaks: the count when the last candle has that colour, else 0."""
    green, count = _ha_fast(lst)
    return (_ewma_fast(lst, 30, 60.0), _rsi_fast(lst, rsi_period), count if green is True else 0, count if green is False else 0,
            realized(lst.C, 300)[1], _parkinson_fast(lst, 5, 60.0))


def five_minute(lst):
    """... and off the five-minute list: (its volatility per sqrt second [the bot's fallback when the one-minute list gives
    none], green streak, red streak, ADX, the regime model's volatility, its drift per second)."""
    green, count = _ha_fast(lst)
    srv, drv = regime(lst.C)
    return (_ewma_fast(lst, 12, 300.0), count if green is True else 0, count if green is False else 0, _adx_fast(lst, 14), srv, drv)


def slow(lst, step_s, rsi_period=14):
    """The same numbers by the plain formulas above, each from the whole list (for checks: they must be the fast ones')."""
    green, count = ha_streak(lst.O, lst.H, lst.L, lst.C)
    g, r_ = (count if green is True else 0), (count if green is False else 0)
    if int(step_s) == 60:
        return (ewma_vol(lst.C, 30, 60.0), rsi(lst.C, rsi_period), g, r_, realized(lst.C, 300)[1], parkinson(lst.H, lst.L, lst.C, 5, 60.0))
    srv, drv = regime(lst.C)
    return (ewma_vol(lst.C, 12, 300.0), g, r_, adx(lst.H, lst.L, lst.C, 14), srv, drv)


def read_fn(rest):
    """How long a REST read sent at T takes there and back (live.Luck.read_s: its luck comes from the run's seed and the
    millisecond it leaves in). rest: seconds (a number), or [ms, sd_ms, seed] (the run's latency.rest_ms, rest_sd_ms and
    run.seed) -> f(T) seconds."""
    if isinstance(rest, (int, float)):
        return lambda T: float(rest)
    import random
    ms, sd, seed = float(rest[0]), float(rest[1]), int(rest[2])
    if ms <= 0:
        base = lambda T: 0.0
    elif sd <= 0:
        base = lambda T: ms / 1000.0
    else:
        base = lambda T: max(ms / 3.0, ms + sd * random.Random(f"{seed}:read:{int(T * 1000)}").gauss(0.0, 1.0)) / 1000.0
    if len(rest) < 6 or (float(rest[3]) <= 0 and float(rest[4]) <= 0):
        return base
    # (2.4) the read goes through a proxy ([proxy] out_ms, back_ms, sd_ms: world.Proxy.leg, each leg's luck from the seed and
    # the millisecond the read leaves in): [ms, sd_ms, seed, out_ms, back_ms, the proxy's sd_ms]
    o_ms, b_ms, p_sd = float(rest[3]), float(rest[4]), float(rest[5])

    def leg(which, ms_, T):
        if ms_ <= 0:
            return 0.0
        z = random.Random(f"{seed}:proxy:{which}:{int(T * 1000)}").gauss(0.0, 1.0) if p_sd > 0 else 0.0
        return max(ms_ / 3.0, ms_ + p_sd * z) / 1000.0
    return lambda T: (base(T) / 2.0 + leg("out_ms", o_ms, T)) + (base(T) / 2.0 + leg("back_ms", b_ms, T))


def events(msgs, step_s, rest, t_seed, work, read_s=0.04, arrive=None, up=None, start="forever", work_from=-INF, grid_ms=0):
    """The bot's list of one interval over a stretch. msgs: messages(); rest(upto): Binance's REST answer for the list at
    that moment, rows of (open ms, o, h, l, c) (the simulator's: the closed candles, then the one in the making);
    work(lst): the numbers to keep after each change; read_s: how long a REST read takes there and back (read_fn);
    arrive(times): when messages sent at those moments reach the bot (its candle connection's path); up: the stretches
    [[from, to], ...] its candle socket was open (None: all through; a message sent while it was down never arrives).
    start: "forever": the bot has had the list all along: at t_seed it is Binance's own of that moment, and every message
    from then on is applied. "bot": the bot STARTS at t_seed (BinanceKlineStream.start): its list is empty and it asks
    Binance for it at once; the answer is back read_s later, with the list as Binance had it half way.
    work_from: before this moment only the list is kept (a warm-up: no numbers worked out); the first row is the list as
    it stands at work_from. grid_ms: above 0, the open of every candle whose open time is a multiple of it is followed
    too (the bot's model_open is the open of the candle a window starts with).
    -> (times, rows, asks, opens): the moments the list changed (the bot's own time) and the numbers after each; when
    the bot asked Binance for the whole list again (after a gap, or with under 15 candles); [(when, open ms, open)]."""
    read_s = read_fn(read_s)
    lst = BotList(step_s)
    times, rows, asks, opens = [], [], [], []
    began = [False]
    seen_open, seen_ver = {}, [-1]
    keep = 4 if int(step_s) >= 300 else 16

    def note_opens(t):
        if not grid_ms or not lst.T or (lst.ver == seen_ver[0] and lst.T[-1] % grid_ms):
            return
        seen_ver[0] = lst.ver
        n = len(lst.T)
        for i in range(max(0, n - keep), n):
            b = lst.T[i]
            if b % grid_ms == 0 and seen_open.get(b) != lst.O[i]:
                seen_open[b] = lst.O[i]
                opens.append((t, b, lst.O[i]))
        if len(seen_open) > 64:
            for b in sorted(seen_open)[:-32]:
                del seen_open[b]

    def before(t):                                     # the list as it stands when the numbers begin to be kept
        if not began[0] and t >= work_from:
            began[0] = True
            times.append(max(work_from, t_seed))
            rows.append(work(lst))

    def put(t):
        note_opens(t)
        if began[0]:
            times.append(t)
            rows.append(work(lst))
    pend = None                                        # a read on its way: (when the answer is back, when Binance looked)
    if start == "bot":
        r = read_s(t_seed)
        pend = (t_seed + r, t_seed + r / 2.0)
        asks.append(t_seed)
    else:
        lst.set(rest(t_seed))
        note_opens(t_seed)
    sent = np.asarray([m[0] for m in msgs], dtype=np.float64)
    got = np.asarray(arrive(sent), dtype=np.float64) if arrive is not None else sent
    heard = np.ones(len(msgs), dtype=bool)
    if up is not None:
        heard[:] = False
        for a, b in up:
            heard |= (sent > a) & (got <= b)
    last = None

    def answer():
        nonlocal pend, last
        fresh = rest(pend[1])
        t_back = pend[0]
        pend = None
        if len(fresh) >= 15:
            before(t_back)
            lst.set(fresh)
            last = None
            put(t_back)
    for i, m in enumerate(msgs):
        if not heard[i] or got[i] < t_seed:
            continue
        ta = float(got[i])
        if pend is not None and pend[0] <= ta:
            answer()
        before(ta)
        ask = lst.update(m[1], m[2], m[3], m[4], m[5])
        if ask and pend is None:
            r = read_s(ta)
            pend = (ta + r, ta + r / 2.0)
            asks.append(ta)
        now = (lst.ver, lst.O[-1], lst.H[-1], lst.L[-1], lst.C[-1])
        if now != last:                                # (a message that changes no number the bot reads changes nothing here)
            last = now
            put(ta)
    if pend is not None:
        answer()
    before(INF)
    return np.asarray(times, dtype=np.float64), rows, asks, opens

# === features ===
"""Everything the bot's regular-bet decision looks at, at every moment it looks, for every window of a day.

The full simulator runs the bot's own code message by message. The sweep (gpu.py) instead works the decision out for
thousands of settings at once, so it needs the decision's INPUTS laid out as arrays. This module makes those arrays from
the prepared data, once per day, and keeps them on disk (<data>/features/...).

The moments. The bot checks its entry when something wakes it (main.py: _market_event): a Binance trade, a change of
Binance's best bid or ask (its bookTicker stream), a settlement price from Polymarket's stream, and a change of the
window's order book: all window long with the bot's ev.book_wake_enabled on, and otherwise in the window's last minute
(its long-shot look window). So a window's moments are the distinct arrival times of those messages inside it. A day is laid out flat: window w owns the cells
off[w] to off[w+1].

What a cell holds follows the bot's own code (UPDATE_1: main.py update_loop / evaluate_entry, bot/indicators.py):
  tsec       seconds into the window
  spot       Binance's price as the bot holds it: the newest of the last trade and the middle of the best bid and ask
  x          ln((spot - basis) / strike): the chance of UP is Phi(x / (sigma * sqrt(seconds left)))
               basis   a 30-second-half-life average of (Binance - settlement price), sampled once a second (BasisTracker)
               strike  Polymarket's 60-second average at the window's start: the first one stamped at or after it
  sig        EWMA (span 30) of squared 1-minute log returns, the forming candle included, per square-root second
  imp        spot now minus spot 8 seconds ago (the impulse gate)
  rsi        RSI(14) of 1-minute closes, the forming candle included
  hag, har   the Heikin-Ashi streak when it is green / red: the longer of the 1-minute and 5-minute ones
  ask_u/d    best ask of Up / Down as received by then
  liq_u/d    shares in the top 5 ask prices as the bot's last pass saw them: a regular bet's thin-book rule and the
             most it stakes go by the pass's own snapshot of the book, at the ask of the moment
Per window:
  ready      seconds into the window from which the bot can bet (its strike has arrived and its loop has seen it)
  close      the 60-second average at the window's end;  win_bot  UP wins when close >= strike (the bot's own rule)
  win_mkt    the recorded market's result (what a live wallet is paid on)
And the best asks at every change of the book (window w: boff[w] to boff[w+1]; bt seconds into the window, b_au, b_ad):
the price a delayed live order meets. b_bu, b_bd are the best bids: what a sell meets.

From 2.2 a cell also holds the bot's ADX and its two other volatility models (bot/indicators.py, on the candles the bot
keeps: 240 one-minute and 200 five-minute ones, the forming one last; as of the same candle message as sig):
  adx        compute_adx(klines_5m, 14): Wilder's ADX(14) of the five-minute candles; NaN under 29 candles
             (ev.adx_filter_enabled: no entry of the once-a-second pass while it is under ev.adx_min)
  spk        parkinson_vol_per_sqrt_s(klines_1m, 5): the last 5 one-minute candles' high-low ranges, scaled onto the
             close-to-close size of all 240 (ev.parkinson_vol_enabled); the usual sig where it has no number
  srv, drv   regime_vol_drift_per_s(klines_5m, 300, 12, 1.5): the standard deviation of the five-minute returns the bot
             holds, pulled toward the last 12 when those run hotter, per square-root second; and the mean return per
             second (ev.regime_vol_drift_enabled); sig and 0 where it has no number
whole.py model_cells picks one of the three for a setting, as main.py does (Parkinson first, then the regime model).

For the rest of the bot (whole.py: long shots, flips, exits, the halt, the day stop) a cell also holds
  mom        spot now minus spot momentum_s ago (the underdog engine's momentum);  s1m  the plain volatility of the last
             300 1-minute closes (its sigma_1m)
  lq_u, lq_d shares in the top 5 ask prices as received by then (the long shots read the book of the moment)
  og, oo, oc the settlement price as Polymarket's price stream has it, for the long shots' chance: og the newest price
             less the strike; and in a window's last minute oo, the time-weighted mean of the stream's prices since
             60 s before the end less the strike, with oc the seconds of that stretch it covers
and the bot's once-a-second pass has cells of its own (window w: loff[w] to loff[w+1]; every name above with l_ in front,
plus l_bid_u, l_bid_d). The pass decides too: it enters a regular bet itself now and then, and flips and early exits
happen only there. Its times: the bot runs a pass the moment a window's first settlement price arrives and then every
loop_every_s, so pass j of a window is taken to be at that arrival plus j * loop_every_s.

For the whole bot's live side (live.py: the wallet) a day also holds the order book as POLYMARKET had it, by the
exchange's own clock and with sizes (window w: xoff[w] to xoff[w+1]):
  xt                seconds into the window at which the book changed (the exchange's time, not the bot's receive time)
  x_apu, x_asu      Up's lowest ask prices and the shares at each, best first (ask_levels of them); x_apd, x_asd: Down's
  x_bpu, x_bsu      Up's highest bid prices and sizes (bid_levels of them); x_bpd, x_bsd: Down's
An order the bot sends is matched against these: the book at the moment its turn comes at Polymarket, which is not the
book the bot had seen when it decided. Rows run to depth_tail_s after the window's end (an order sent in the last
seconds is matched after it).
And the market's recorded trades (window w: qoff[w] to qoff[w+1]), which fill what a sell of the bot's left resting:
  qt, qp, qs        when (the exchange's time, seconds into the window), at what price, how many shares
  qd, qu            the taker's side (1 a buyer, -1 a seller, 0 not known), and whether it is Up's book (else Down's)
They run to trade_tail_s after the window's end (the market trades on until it has its result).

From 2.1 a day also holds what four of the bot's own rules read:
  mtu, mtd          when each message of Up's (Down's) book feed reached the bot: every book row and every trade of that
                    token, seconds into the window, from msg_lead_s before it (window w: muoff[w] to muoff[w+1], and
                    mdoff). The bot's book of a token is as old as its last message: ev.max_book_age_s (3 s) and the
                    live copy's 1.5 s go by this
  b_apu, b_asu      Up's lowest maker_levels ask prices and sizes AS RECEIVED, at every change of the book (the rows of
                    bt); b_apd, b_asd: Down's. The maker's paper rule reads the sizes offered at or under its bid
  qr, qm            for each recorded trade: when the bot received it (seconds into the window) and Polymarket's own stamp
                    in ms (the same match shows on both outcomes with one stamp)
  jt, jp            (with the layout option jumps) Binance's trades by the exchange's clock, seconds from the day's start,
                    and their prices: the simulated Polymarket makes an order wait longer after a BTC jump
                    ([latency] busy_x), and measures the jump on these

From 2.4 a cell also holds
  src               what makes the moment: 1 a book message of this window's Up token, 2 of its Down token, 4 / 8 a trade
                    print of Up / Down, 16 anything else (Binance, a settlement price, another book the bot follows, an
                    event of the feed's). With the wallet's own orders in the book the bot is sent (reaction.footprint) a
                    recorded row can be no message at all: the exact lane then leaves out a moment nothing else makes
and the feed's own shape is in the layout: a recorded row that changes no price kept (feeds.book_levels, with book_as
"changes") is no message and makes no moment; feeds.book_coalesce_ms lets at most one book message per token through
per stretch; sizes are as the bot holds them (to the cent when the prepared data keeps them in 4 bytes).

It is a port, so it is close and not identical. The bot takes its candles from a message Binance sends every two
seconds and builds volatility, RSI, Heikin-Ashi and the basis in a once-a-second pass whose timing is its own (it
drifts, and differs from one start of the bot to the next). Here the pass is taken to be loop_lag_s old. So around the
second a candle changes, this layout and a given run of the bot can hold different candles for a moment, as two copies
of the bot started a second apart would. gpu_check.py and gpu_referee.py --inputs measure how close it comes."""
import json
import math
import os
import warnings

import numpy as np

import sys as _sys_ff; HR = _sys_ff.modules[__name__]
from sim_clock import day_of

EWMA_SPAN = 30
RSI_PERIOD = 14
BASIS_HALFLIFE_S = 30.0
TWAP_S = 60.0
PICK_TOLERANCE_S = 2.0
DEPTH_LEVELS = 5
HISTORY_MAX = 6000                                     # prices the bot's Binance stream remembers (ws_data.py _price_history)
HISTORY_S = 60.0                                       # ... and none older than this before its newest one
STALE_S = 5.0                                          # get_impulse gives no number when its newest price is older than this
WARM_S = 6 * 3600                                      # history before the day, for the averages to settle (300 1-minute closes and more)
VERSION = 42

# What can be changed about the layout (gpu_sweep.py --feature name=value). A different value is a different folder.
DEFAULTS = {
    "wake_binance": True,    # a Binance message is a moment: a trade, or a change of its best bid/ask when the prepared data
                             # has those and [feeds] binance_quotes is on (the bot: always, both)
    "wake_oracle": True,     # a settlement price from Polymarket's stream is a moment (the bot: always)
    "wake_book": False,      # a change of the window's order book is a moment (the bot: ev.book_wake_enabled, off as it comes)
    "book_wake_last_s": 61.0,  # (2.4: the bot's look window and a second, so that a message that arrives just before the window
                             # and is handled inside it is there; each setting's own window is applied in the walk)
                             # ... and it is one in a window's last seconds whatever that switch says: with any long shot on,
                             # the bot's long-shot look window (longshot.look_s, 60 as it comes) wakes its entry check on
                             # every message of a book it follows, a trade print as much as a book row (this window's, the
                             # other timeframe's, the next window's from when it follows it). 0 for a bot with all three
                             # long shots off
    "tick_gap_ms": 0.0,      # 0: every moment. N: at most one moment per N ms, the last of each (fewer cells, small misses)
    "step_ms": 0,            # 0: the moments above. N: a moment every N ms instead, whatever arrives (blind to shorter chances)
    "impulse_s": 8.0,        # the impulse gate's look-back (the bot's IMPULSE_LOOKBACK_S)
    "loop_lag_s": 0.5,       # the bot's once-a-second pass is this old when the bot looks, on average (strike, candles)
    "kline_every_s": 2.0,    # Binance sends a candle's update this often (on the whole seconds that divide by it), so the
                             # bot's volatility, RSI and Heikin-Ashi are as of the last one its pass saw ([feeds] kline_every_s)
    "end_guard_s": 5.0,      # no regular entry in the last seconds of a window (main.py evaluate_entry)
    "momentum_s": 10.0,      # the underdog engine's momentum look-back (the bot's underdog.momentum_lookback_s)
    "two_binance": True,     # 2.4: the bot keeps two connections to each Binance stream (its inputs.binance_both) and takes the
                             # first copy of every message; only matters when a connection has a path of its own ([feeds]
                             # address_ms, connection_ms, path_spread_ms)
    "two_books": True,       # 2.4: ... and two to Polymarket's book feed (inputs.book_both)
    "binance_first": "",     # 2.4: with one Binance connection, the address it uses (inputs.binance_first; "": the bot's own order)
    "top_feed": True,        # 2.4: the bot's book socket asks for Polymarket's custom features (its inputs.top_of_book): the
                             # feed's new_market messages come to it too, and wake it like any book message ([feeds]
                             # new_market_s). (A tick_size_change message comes to any socket that follows the token.)
    "chain_socket": False,   # 2.4: the bot keeps a socket to a Polygon node and reads the chain's price feed over it every
                             # 5 s (its chainlink.polygon_wss_url is set): each answer wakes its entry check, and the answer
                             # is its price while Polymarket's sockets have given it none ([chainlink]; hearing.chain_heard)
    "chain_logs": False,     # 2.4: ... and its subscription to the feed's logs matches them, so each new answer's log
                             # comes too (the 17 Dec bot's does not: its filter names another topic and address)
    "momentum_more": "",     # 2.2: other look-backs to lay out beside it, "5,20,30": a sweep over ud_momentum_s asks for the ones
                             # it needs by itself (cells mom_5, mom_20 ...; the exact lane takes the one its setting names)
    "rsi_period": 14.0,      # 2.3: the bot's RSI period (a number in its code: bot/config.py RSI_PERIOD, not in config.json; for a
                             # run of the bot with another one: bot.consts {"bot.config.settings.RSI_PERIOD" = 10})
    "ps_prices": 1.0,        # 2.3: the bot's price_stream.prices (and price_stream.enabled). 1: the stream's live price is its
                             # settlement price while fresh and Polymarket's average for a window's start is its strike once
                             # in; 0: its price is the live-data socket's alone and the strike is always its own
    "ps_tol_s": 2.0,         # 2.3: price_stream.pick_tolerance_s: how far past a window's edge a point's stamp may be to count
                             # as that edge's average
    "loop_every_s": 1.0,     # the bot's pass runs this often (trading.poll_interval_ms), from a window's first settlement price
    "ask_levels": 14,        # the wallet: ask prices kept per side of the exchange's book. A copy's limit is at most its 5-cent
                             # cap and its 8-cent sweep above the ask: 14 prices on a 1-cent tick. Small stakes never go that
                             # deep (6 is plenty for them, and the layout is a third smaller); the sweep's wallet_levels_out
                             # column counts the orders that wanted to go deeper than what is kept
    "bid_levels": 4,         # the wallet: bid prices kept per side (a sell takes the bids at its price or better)
    "depth_tail_s": 75.0,    # the wallet: the exchange's book is kept this long past a window's end (a resting sell can live to the result)
    "trade_tail_s": 75.0,    # the wallet: and so are the market's recorded trades
    "msg_lead_s": 12.0,      # 2.1: a token's messages are kept from this long before its window (its book's age in the first seconds)
    "maker_levels": 5,       # 2.1: ask prices kept per side of the book AS RECEIVED (the maker's paper rule: sizes at or under its bid)
    "jumps": False,          # 2.1: keep Binance's trades by the exchange's clock (jt, jp), for [latency] busy_x above 1
}
PER_WINDOW = ("starts", "slugs", "strike", "close", "ready", "wake", "win_bot", "win_mkt")
# 2.2, per window: how the bot comes by its strike and its closing number when a price it needs is not there (hearing.py)
#   k1       its first strike (Polymarket's 60-second average for the start, or its own: the live price it held)
#   kt2      seconds into the window from which Polymarket's average is the strike after the bot's own was (inf: no such change);
#            `strike` is the strike from then on (or all through)
#   own      1: k1 is the bot's own strike          kavg     Polymarket's average for the start (NaN: the bot never has it)
#   ta_open, ta_close   when (unix) the bot has Polymarket's average for the start and for the end (inf: never). With both it
#            books the window on them at once; without, 90 s past the end, on pclose against each bet's own strike
#   pclose   the settlement price the bot holds at its first pass past the end      mopen   Binance's candle open at the start
#   bp, bpoff   the passes before the window has a strike (seconds into it): they decide nothing and still look at the old bets
#   h_bv        (per day, beside h_ba) the 60-second average each of the price stream's prices came with
#   hbk         (39; per day) [[from, to], ...] the stretches the bot's book socket was open and served; no row: all through
#   h_bn, h_cn  (39; per day, beside h_ba / h_ca) 1 where the far end gave it in answer to something the bot sent, in the
#            very turn it got it (a point of a subscription's snapshot; a chain call's answer), over a connection with no
#            path of its own. mnu, mnd: the same beside mtu / mtd (the book a re-subscription brought). The bot takes
#            these up in the stretch of work that begins at that moment; a message waits until its work is over
#   h_ba, h_bp, h_bs / h_ra, h_rp, h_rs   (per day) every settlement price as the bot received it over the price stream / the
#            live-data socket: when it arrived (unix), the price, its own stamp. From 15 minutes before the day to 30 after it
#   sat      seconds into this window of the bot's first pass that has both averages of the window BEFORE (inf: it never has
#            them in this window); sfb: seconds into this window of its first pass (the one that first looks at the window
#            before: the fallback's wait counts from it); book_at: when (unix) the bot books THIS window's bets, with the
#            wait as it comes (90 s): what the screen takes when it does not walk the window after (inf: not in the data)
PER_WINDOW2 = ("k1", "kt2", "own", "kavg", "ta_open", "ta_close", "pclose", "mopen", "sat", "sfb", "book_at", "tick_u", "tick_d")
SETTLE_WAIT_S = 90.0                                   # bot/config.py AUTHORITATIVE_SETTLE_WAIT_S as it comes (the sweep's settle_wait_s)
PER_CELL = ("tsec", "x", "sig", "spot", "imp", "ask_u", "ask_d", "liq_u", "liq_d", "rsi", "hag", "har", "mom", "s1m", "og", "oo", "oc",
            "lq_u", "lq_d", "age_u", "age_d", "pa_u", "pa_d",
            "adx", "spk", "srv", "drv")                # 2.2: the bot's ADX and its two other volatility models (the head of this file)
PER_LOOP = ("l_tsec", "l_x", "l_sig", "l_spot", "l_imp", "l_ask_u", "l_ask_d", "l_liq_u", "l_liq_d", "l_rsi", "l_hag", "l_har", "l_mom",
            "l_s1m", "l_bid_u", "l_bid_d", "l_og", "l_oo", "l_oc",                               # (2.1: the price stream at each pass: long shots are checked there too)
            "l_adx", "l_spk", "l_srv", "l_drv")
MODEL_FIELDS = ("adx", "spk", "srv", "drv")


def mom_name(seconds):
    """The cell array that holds the momentum over this look-back when it is not the layout's own momentum_s."""
    return f"mom_{float(seconds):g}"


def more_moms(opts):
    """The other momentum look-backs a layout holds (its momentum_more), as numbers; the layout's own momentum_s is not one."""
    own = float(opts.get("momentum_s", DEFAULTS["momentum_s"]))
    out = []
    for x in str(opts.get("momentum_more") or "").replace(";", ",").split(","):
        x = x.strip()
        if x:
            v = float(x)
            if abs(v - own) > 1e-9 and v not in out:
                out.append(v)
    return sorted(out)
PER_BOOK = ("bt", "b_au", "b_ad", "b_bu", "b_bd")
PER_DEPTH = ("xt", "x_apu", "x_asu", "x_apd", "x_asd", "x_bpu", "x_bsu", "x_bpd", "x_bsd")    # the exchange's own book, with sizes
PER_TRADE = ("qt", "qp", "qs", "qd", "qu", "qr", "qm")                                       # the market's recorded trades
PER_SEEN = ("b_apu", "b_asu", "b_apd", "b_asd")                                              # the book as received, with sizes (rows of bt)
PRICES = ("ask_u", "ask_d", "b_au", "b_ad", "b_bu", "b_bd", "l_ask_u", "l_ask_d", "l_bid_u", "l_bid_d", "pa_u", "pa_d")
OTHER_UNSURE_S = 5.0                                   # (2.4) the OTHER timeframe's market: the bot finds it at its first pass's look-up
                                                       # after that market opens, not before (main.py fetch_other_tf_snapshot: the
                                                       # active market of that timeframe). Its messages of its first seconds are
                                                       # marked (nb 2): the walk takes them from its own look-up's answer on
NEXT_BOOK_LEAD_S = 58.0                                # the next window's book wakes the bot for sure from this long before it opens
NEXT_BOOK_EARLY_S = 60.0                               # ... and at the earliest from this long before (main.py NEXT_MARKET_PREFETCH_MS):
#   the bot looks the next market up at its first pass with under a minute left and follows its book from that lookup's answer,
#   a moment between the two. The moments that only that book makes in those two seconds are in the layout and marked (`nb`):
#   the exact lane takes them from when its own bot would follow that book; the screen takes them all
S1M_BARS = 300                                         # the underdog engine's volatility: indicators.realized_drift_vol(klines_1m, 300)


def _ewm(a, alpha):
    """x[i] = (1 - alpha) * x[i-1] + alpha * a[i], started at a[0]; NaN in a leaves x where it was."""
    import pandas as pd
    return pd.Series(a).ewm(alpha=alpha, adjust=False, ignore_na=True).mean().to_numpy()


def _ffill(a):
    idx = np.where(np.isfinite(a), np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = a[idx]
    out[~np.isfinite(a[idx])] = np.nan
    return out


def _streak(green):
    """Length of the run of equal values ending at each place."""
    n = len(green)
    change = np.r_[True, green[1:] != green[:-1]]
    last = np.maximum.accumulate(np.where(change, np.arange(n), 0))
    return np.arange(n) - last + 1


ADX_PERIOD = 14                                        # main.py: indicators.compute_adx(klines_5m, 14), from 29 candles on
KLINES_1M, KLINES_5M = 240, 200                        # the candles the bot keeps (main.py BinanceKlineStream limit=240 / 200)
PK_BARS = 5                                            # indicators.parkinson_vol_per_sqrt_s(klines_1m, short_bars=5)
RV_LONG, RV_SHORT, RV_HOT = 300, 12, 1.5               # indicators.regime_vol_drift_per_s(klines_5m, 300, 12, 1.5)


def adx_state(h, l, c, period=ADX_PERIOD):
    """bot/indicators.py compute_adx on the candles h, l, c (lists, oldest first), stopped after the last of them:
    (atr, +DM sum, -DM sum, adx or None). One more candle is then one more step (adx_step), which is how the forming
    candle of each second is added without walking the list again."""
    n = len(c)
    if n < period + 1:
        return None
    atr = sp = sm = 0.0
    tr, pdm, mdm = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm[i] = up if (up > dn and up > 0.0) else 0.0
        mdm[i] = dn if (dn > up and dn > 0.0) else 0.0
    atr, sp, sm = sum(tr[1:period + 1]), sum(pdm[1:period + 1]), sum(mdm[1:period + 1])
    dxs, adx = [], None
    for i in range(period, n):
        if i > period:
            atr, sp, sm = atr - atr / period + tr[i], sp - sp / period + pdm[i], sm - sm / period + mdm[i]
        pdi = (100.0 * sp / atr) if atr > 0.0 else 0.0
        mdi = (100.0 * sm / atr) if atr > 0.0 else 0.0
        den = pdi + mdi
        dx = (100.0 * abs(pdi - mdi) / den) if den > 0.0 else 0.0
        dxs.append(dx)
        if len(dxs) == period:
            adx = sum(dxs) / period
        elif len(dxs) > period and adx is not None:
            adx = (adx * (period - 1) + dx) / period
    return atr, sp, sm, adx


def adx_of(h, l, c, period=ADX_PERIOD):
    """The bot's compute_adx itself: None under 2 * period + 1 candles."""
    if len(c) < 2 * period + 1:
        return None
    st = adx_state(h, l, c, period)
    return None if st is None else st[3]


def _days(store, kind, names, t0, t1):
    out = {n: [] for n in names}
    d, last = day_of(t0), day_of(t1)
    guard = 0
    while guard < 4000:
        arr = getattr(store, kind)(d)
        if arr is not None:
            for n in names:
                out[n].append(np.asarray(arr[n]))
        if d >= last:
            break
        import datetime as dt
        d = (dt.datetime.strptime(d, "%Y-%m-%d") + dt.timedelta(days=1)).strftime("%Y-%m-%d")
        guard += 1
    return {n: (np.concatenate(v) if v else np.zeros(0)) for n, v in out.items()}


class Conns:
    """feeds["paths"] at work (2.4, tog_sim/paths.py): the bot's connections to each feed and each one's own path, and from
    them when the FIRST copy of a message reaches the bot. spec: {"seed", "spread_ms", "wander_s", "conns": {feed:
    [[path number, fixed lag in seconds, open from, open to], ...]}} (a path number of 0: a connection with no path of its
    own). A sweep's is worked out from the simulator's settings and the bot's own options (exact.paths_for), a replay's is
    read from the run's sockets.csv (exact.paths_of_run)."""

    def __init__(self, spec):
        from sim_clock import Path
        self.spec = spec or {}
        sp, wd, seed = float(self.spec.get("spread_ms", 0.0) or 0.0) / 1000.0, float(self.spec.get("wander_s", 1.0) or 1.0), self.spec.get("seed", 0)
        self.by = {name: [(Path(seed, name, str(n), float(lag), sp if str(n) not in ("0", "") else 0.0, wd), float(a), float(b)) for n, lag, a, b in conns]
                   for name, conns in (self.spec.get("conns") or {}).items()}

    def __bool__(self):
        return bool(self.by)

    def first(self, name, t):
        """When the first copy of each message recorded at t (rising) reaches the bot over its `name` connections. Where
        none was open the recorded moment stands (a feed that is down is not this function's business). The answer rises:
        a later message that arrives earlier, over a connection just opened, takes the earlier one's place."""
        import sim_clock as PT
        t = np.asarray(t, dtype=np.float64)
        conns = self.by.get(name)
        if not conns or not len(t):
            return t
        at = PT.first(conns, t)
        at = np.where(np.isfinite(at), at, t)
        if len(at) > 1:
            at = np.minimum.accumulate(at[::-1])[::-1]
        return at

    def extra(self, name):
        """f(a, t) for hearing.heard: what the `name` connection that was up from `a` adds to messages sent at t."""
        conns = self.by.get(name)
        if not conns:
            return None

        def f(a, t):
            pick = conns[0]
            for c in conns:
                if c[1] <= a + 1e-6 < c[2]:
                    pick = c
            return pick[0].extra_many(np.asarray(t, dtype=np.float64))
        return f


class _Shift:
    """A feed's offset that also knows the connections: `recorded times + shift` -> when the bot got them."""
    __array_ufunc__ = None

    def __init__(self, off, conns=None, name="book"):
        self.off, self.conns, self.name = float(off), conns, name

    def __radd__(self, arr):
        t = np.asarray(arr, dtype=np.float64) + self.off
        if self.conns and t.ndim == 1 and len(t):
            if len(t) > 1 and not np.all(t[1:] >= t[:-1]):      # (not in order: each by itself)
                order = np.argsort(t, kind="stable")
                out = np.empty(len(t))
                out[order] = self.conns.first(self.name, t[order])
                return out
            return self.conns.first(self.name, t)
        return t

    def __float__(self):
        return self.off


def paths_canon(spec):
    """feeds["paths"] in one fixed shape (what a layout's folder name is made from), or None when it adds nothing."""
    if not spec or not spec.get("conns"):
        return None
    sp = float(spec.get("spread_ms", 0.0) or 0.0)
    conns = {name: [[str(n), round(float(lag), 9), float(a), float(b)] for n, lag, a, b in rows] for name, rows in sorted(spec["conns"].items()) if rows}
    if sp <= 0 and all(lag == 0 for rows in conns.values() for _, lag, _, _ in rows):
        return None
    return {"seed": int(spec.get("seed", 0)), "spread_ms": sp, "wander_s": float(spec.get("wander_s", 1.0) or 1.0), "conns": conns}


def settlement_prices(store, s0, s1, feeds):
    """The recorded settlement prices of [s0 - 120, s1 + 120] as Polymarket sends them -> (each one's own stamp, when it is
    sent, the price, its 60-second average), in the order they are sent, in unix seconds. The average is the far end's
    number: the mean of the prices stamped in the 60 s up to the price's own stamp; what the bot missed does not change it.
    hearing.heard(...) turns these four into what reached the bot; hearing.Price and hearing.window_strike read that."""
    o = _days(store, "oracle", ("t_src", "t_rx", "px"), s0 - 120, s1 + 120)
    orx = o["t_rx"].astype(np.float64) / 1e6 + float(feeds.get("oracle_ms", 0.0)) / 1000.0
    oo = np.argsort(orx, kind="stable")
    orx, opx, osrc = orx[oo], o["px"].astype(np.float64)[oo], o["t_src"].astype(np.float64)[oo] / 1e6
    # (2.4) as the simulator's price stream makes it (services.OracleSource): the prices in the order they are sent, each
    # kept while its stamp (whole ms) is inside the window that ends at the newest one's; the mean of those, summed
    # exactly; and the number as the message words it (8 decimals), which is what the bot reads
    win_ms = float(feeds.get("twap_window_s", TWAP_S) or TWAP_S) * 1000.0
    ms = (np.asarray(o["t_src"], dtype=np.int64)[oo] // 1000).tolist()
    px_l = opx.tolist()
    oavg = np.empty(len(px_l))
    lo, fsum = 0, math.fsum
    for i, m in enumerate(ms):
        lim = m - win_ms
        while ms[lo] <= lim and lo < i:
            lo += 1
        oavg[i] = float("%.8f" % (fsum(px_l[lo:i + 1]) / (i + 1 - lo)))
    return osrc, orx, opx, oavg


class BinanceView:
    """The bot's Binance price at moments t, and its moves over look-backs as its price history gives them (ws_data.py).
    tt, tp: every price as the bot heard it (when, the price), in time order."""

    def __init__(self, tt, tp, t):
        self.tt, self.tp, self.t = tt, tp, np.asarray(t, dtype=np.float64)
        t = self.t
        i_now = np.searchsorted(tt, t, side="right") - 1
        self.spot = np.where(i_now >= 0, tp[np.clip(i_now, 0, None)], np.nan) if len(tt) else np.full(len(t), np.nan)
        if not len(tt):
            self.i_first = self.t_last = self.t_first = None
            return
        # (2.4) its price history holds the prices of the 60 s up to its NEWEST one (ws_data.py _process_trade): after a
        # silence an older price is gone, and the oldest it still holds stands in for it
        i_old = np.searchsorted(tt, tt[np.clip(i_now, 0, None)] - HISTORY_S, side="left")
        self.i_first = np.clip(np.maximum(i_old, i_now - (HISTORY_MAX - 1)), 0, None)
        self.t_last, self.t_first = tt[np.clip(i_now, 0, None)], tt[self.i_first]

    def back(self, secs, strict=False):
        """spot now less spot `secs` ago, as the bot's price history gives it. strict: get_impulse (no number when its
        newest price is over 5 s old, or its history under a second long)."""
        tt, tp, t = self.tt, self.tp, self.t
        if not len(tt):
            return np.full(len(t), np.nan)
        i_lag = np.searchsorted(tt, t - secs, side="right") - 1
        i_lag = np.maximum(i_lag, self.i_first)               # it keeps its last 6000 prices: in a very busy spell that is under 8 s
        d = self.spot - tp[np.clip(i_lag, 0, None)]           # before the first price: the first one, as the bot
        if strict:
            d = np.where((t - self.t_last > STALE_S) | (t - self.t_first < min(1.0, secs * 0.5)), np.nan, d)
        return d


class StreamView:
    """Polymarket's price stream as the bot's list of it: the prices by their own stamps, with the running integral of
    the step line. src, rx, px: each price's own stamp, when the bot received it, the price."""

    def __init__(self, src, rx, px):
        o_ord = np.argsort(src, kind="stable")
        self.o_s, self.o_p = np.asarray(src, dtype=np.float64)[o_ord], np.asarray(px, dtype=np.float64)[o_ord]
        self.o_r = np.maximum.accumulate(np.asarray(rx, dtype=np.float64)[o_ord]) if len(o_ord) else np.asarray(rx, dtype=np.float64)
        self.o_int = np.r_[0.0, np.cumsum(self.o_p[:-1] * np.diff(self.o_s))] if len(self.o_s) else np.zeros(0)     # from the first stamp to stamp k

    def at(self, t, end, k_strike):
        """og, oo, oc at moments t of a window that ends at `end` (bot/longshot.py time_weighted_mean over the prices the
        stream has sent by then: each price holds from its own stamp until the next one's)."""
        o_s, o_r, o_p, o_int = self.o_s, self.o_r, self.o_p, self.o_int
        t = np.asarray(t, dtype=np.float64)
        nan = np.full(len(t), np.nan)
        if not len(o_s) or not np.isfinite(k_strike) or not len(t):
            return nan, nan, np.zeros(len(t))
        j = np.searchsorted(o_r, t, side="right") - 1         # the newest price received by t
        jj = np.clip(j, 0, None)
        fresh = (j >= 0) & (t - o_r[jj] <= 10.0)              # ... counts if it arrived in the last 10 s (the bot's POLY_WS_MAX_AGE_MS)
        a = end - TWAP_S
        ia = int(np.searchsorted(o_s, a, side="right")) - 1   # the price in force at a
        if ia >= 0:
            ie = np.minimum(ia, jj)                           # ... among those received
            base, t0 = o_int[ie] + o_p[ie] * (a - o_s[ie]), a
        else:
            base, t0 = 0.0, float(o_s[0])                     # nothing before a: the line starts at the first stamp
        area = o_int[jj] - base + o_p[jj] * (t - o_s[jj])
        cov = np.where((t >= a) & (j >= 0), np.maximum(t - t0, 0.0), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            obs = np.where(cov > 0, area / cov, np.nan)
        return np.where(fresh, o_p[jj], np.nan) - k_strike, obs - k_strike, cov


CANDLE_WARM_S = 17 * 3600                              # the bot keeps 200 five-minute candles: 16 h 40 min of them
KLINE_OPEN_S = 0.1108437                               # the 17 Dec bot's candle sockets open this long after it starts in a simulator
                                                       # run with the costs as they come (a run's own record has its own)


def trade_jitter(keys_us, feeds):
    """(2.4) feeds.jitter_ms as the simulator throws it for Binance's trades: each trade's own extra delay in seconds, by
    its time stamp and the run's seed (dice.py). feeds["jitter"] = [ms, seed] (exact.py puts it there); none: zeros."""
    j = feeds.get("jitter") if isinstance(feeds, dict) else None
    if not j or not float(j[0]) > 0:
        return 0.0
    import sim_clock as dice
    return dice.uniform(keys_us, int(j[1]), dice.BINANCE_TRADES) * (float(j[0]) / 1000.0)


K5_LAST = 12                                           # (2.4) how many of the five-minute list's last candles are kept at every change (k5r)
K5_CHECK = None                                        # (for checks: set to a list to get the whole list at every 97th change)


def candle_events(store, day_start, s1, feeds, opts, conns=None, hear=None):
    """(2.4) The bot's two candle lists over a day, message by message (botcandles.py), and what its pass reads off each
    after every change. The lists are run from CANDLE_WARM_S before the day (every candle the bot holds at the day's
    first window was then made by the messages, as the bot's own are); the numbers are kept from 15 minutes before it.
    feeds: kline_every_s, kline_phase_ms, kline_close_ms, kline_close_on (the simulator's [candles]); kline_run_from
    (candles.phase = "run": where the pushes count from); kline_seed_at (when the bot STARTED: its lists were empty then
    and it asked Binance for them; not given, or before the warm-up: it has had them all along); rest (what a REST read
    takes: seconds, or [ms, sd_ms, seed], botcandles.read_fn).
    -> a dict: k1t, k1v: when the one-minute list changed (the bot's own time) and [volatility, RSI, green streak, red
    streak, plain volatility, Parkinson's] after each; k5t, k5v: the five-minute list with [its volatility, green
    streak, red streak, ADX, the regime model's volatility, its drift]; kbf: when the bot asked Binance for a whole list
    again; mo5, mo1: [when, open time (s), open] each time the open of a candle that starts a five-minute stretch
    changed in the five-minute / the one-minute list (the bot's model_open)."""
    import sys as _sys_ff; BC = _sys_ff.modules[__name__]
    none = {"k1t": np.zeros(0), "k1v": np.zeros((0, 6)), "k5t": np.zeros(0), "k5v": np.zeros((0, 6)), "kbf": np.zeros(0),
            "mo5": np.zeros((0, 3)), "mo1": np.zeros((0, 3)), "k5r": np.zeros((0, 3 * K5_LAST)), "k5fi": np.zeros(0),
            "k5f": np.zeros((0, 0, 3))}
    key = "t_rx" if feeds.get("use_receive_time", True) else "t_ex"
    b = _days(store, "binance", tuple(dict.fromkeys((key, "t_ex", "px"))), float(day_start) - CANDLE_WARM_S - 60.0, s1)
    if not len(b[key]):
        return none
    off = float(feeds.get("binance_ms", 0.0)) / 1000.0
    arr = np.maximum.accumulate(np.asarray(b[key], dtype=np.float64) / 1e6 + off + trade_jitter(b[key], feeds))      # as the simulator's trade source hands them over
    ex_ms = np.asarray(b["t_ex"], dtype=np.int64) // 1000
    px = np.asarray(b["px"], dtype=np.float64)
    every = max(0.25, float(feeds.get("kline_every_s", opts.get("kline_every_s", 2.0)) or 2.0))
    ph = float(feeds.get("kline_phase_ms", 0.0) or 0.0) / 1000.0
    run_from = feeds.get("kline_run_from")
    ticks = BC.ticks_of(float(arr[0]), float(s1), every, ph, run_from)
    if not len(ticks):
        return none
    close_s = float(feeds.get("kline_close_ms", 0.0) or 0.0) / 1000.0
    on_trade = str(feeds.get("kline_close_on", "push")) == "trade"
    read_s = feeds.get("rest") if feeds.get("rest") is not None else float(feeds.get("rest_s", 0.04) or 0.04)
    seed_at = feeds.get("kline_seed_at")
    start, t_seed = ("bot", float(seed_at)) if (seed_at is not None and float(seed_at) > float(arr[0])) else ("forever", float(arr[0]))
    # a bot that starts opens its candle sockets a moment later (KLINE_OPEN_S; a run's record has its own: kline_open_s): a
    # candle message sent before that reached nobody
    open_at = t_seed + float(feeds.get("kline_open_s", KLINE_OPEN_S)) if start == "bot" else None
    rsi_n = int(round(max(2.0, float(opts.get("rsi_period", RSI_PERIOD)))))
    out, asks = dict(none), []
    for step_s, name, tag in ((60, "kline_1m", "1"), (300, "kline_5m", "5")):
        sm = BC.Stream(arr, ex_ms, px, step_s * 1000, ticks, close_s, on_trade, run_from=run_from)

        def rest(upto, step_s=step_s, sm=sm):          # Binance's REST answer as the simulator gives it: the finished candles of the
            rows = [(r["openTime"], r["open"], r["high"], r["low"], r["close"]) for r in store.candles(step_s, upto, BC.LIMITS[step_s])]
            f_ = sm.forming(upto)                      # recording, then the one in the making
            if f_ is not None and (not rows or rows[-1][0] < f_[0]):
                rows.append(f_)
            return rows
        work = (lambda lst: BC.one_minute(lst, rsi_n)) if step_s == 60 else BC.five_minute
        raw5, full5, seen5 = [], [], [None]
        if step_s == 300:                              # (2.4) ... and the five-minute list itself, as the sizing kit's switch reads it
            def work(lst, raw5=raw5, full5=full5, seen5=seen5):
                n_ = len(lst.T)
                if seen5[0] is not lst.T:              # the list as a whole: the first time, and whenever Binance's REST answer replaced it
                    seen5[0] = lst.T
                    full5.append((len(raw5), np.array([lst.T, lst.O, lst.C], dtype=np.float64).T.copy()))
                k_ = min(K5_LAST, n_)
                r_ = np.full(3 * K5_LAST, np.nan)
                if k_:
                    r_[:3 * k_] = np.array([lst.T[n_ - k_:], lst.O[n_ - k_:], lst.C[n_ - k_:]], dtype=np.float64).T.ravel()
                raw5.append(r_)
                if K5_CHECK is not None and len(raw5) % 97 == 0:      # (for checks: the whole list as it stands, to hold klines5 to)
                    K5_CHECK.append((len(raw5) - 1, np.array([lst.T, lst.O, lst.C], dtype=np.float64).T.copy()))
                return BC.five_minute(lst)
        arrive = (lambda tt, name=name: conns.first(name, tt)) if (conns and conns.by.get(name)) else None
        up = (hear or {}).get(name)
        if up is None and open_at is not None:
            up = [[open_at, float("inf")]]
        tt_, rows, asked, opens = BC.events(sm.messages(), step_s, rest, t_seed, work, read_s=read_s, arrive=arrive,
                                            up=up, start=start, work_from=float(day_start) - 900.0, grid_ms=300_000)
        out["k" + tag + "t"], out["k" + tag + "v"] = tt_, np.asarray(rows, dtype=np.float64).reshape(len(rows), 6)
        if step_s == 300:
            out["k5r"] = np.asarray(raw5, dtype=np.float64).reshape(len(raw5), 3 * K5_LAST)
            most = max([len(a_) for _, a_ in full5] or [0])
            out["k5fi"] = np.asarray([i_ for i_, _ in full5], dtype=np.float64)
            k5f = np.full((len(full5), most, 3), np.nan)
            for j_, (_, a_) in enumerate(full5):
                k5f[j_, :len(a_)] = a_
            out["k5f"] = k5f
        asks += asked
        out["mo" + tag] = (np.asarray([(t_, b_ / 1000.0, o_) for t_, b_, o_ in opens if t_ >= float(day_start) - 3600.0], dtype=np.float64).reshape(-1, 3))
    out["kbf"] = np.sort(np.asarray(asks, dtype=np.float64))
    return out


def candles_at(ser, t):
    """What the bot's pass would read off its candle lists at moments t (rising or not): a dict of sig, rsi, hag, har,
    hag1, hag5, har1, har5, s1m, adx, spk, srv, drv, as the lists stood after the last message that had reached it."""
    t = np.asarray(t, dtype=np.float64)
    k1t, k1, k5t, k5 = ser["k1t"], ser["k1v"], ser["k5t"], ser["k5v"]
    nan = np.full(len(t), np.nan)
    if not len(k1t) or not len(k5t):
        z = np.zeros(len(t))
        return {"sig": nan, "rsi": nan, "hag": z, "har": z, "hag1": z, "hag5": z, "har1": z, "har5": z, "s1m": nan, "adx": nan, "spk": nan,
                "srv": nan, "drv": z}
    i1 = np.searchsorted(k1t, t, side="right") - 1
    i5 = np.searchsorted(k5t, t, side="right") - 1
    a, b5 = k1[np.clip(i1, 0, None)], k5[np.clip(i5, 0, None)]
    ok1, ok5 = (i1 >= 0)[:, None], (i5 >= 0)[:, None]
    a, b5 = np.where(ok1, a, np.nan), np.where(ok5, b5, np.nan)
    # the usual volatility: off the one-minute list, off the five-minute one where that gives none (main.py: `or`)
    sig = np.where(np.isfinite(a[:, 0]) & (a[:, 0] > 0), a[:, 0], b5[:, 0])
    hag1, har1, hag5, har5 = (np.nan_to_num(x) for x in (a[:, 2], a[:, 3], b5[:, 1], b5[:, 2]))
    spk, srv = a[:, 5], b5[:, 4]
    return {"sig": sig, "rsi": a[:, 1], "hag": np.maximum(hag1, hag5), "har": np.maximum(har1, har5), "hag1": hag1, "hag5": hag5,
            "har1": har1, "har5": har5, "s1m": a[:, 4], "adx": b5[:, 3],
            # where a model has no number the bot falls back on its usual volatility (and no drift)
            "spk": np.where(np.isfinite(spk) & (spk > 0), spk, sig), "srv": np.where(np.isfinite(srv) & (srv > 0), srv, sig),
            "drv": np.where(np.isfinite(srv) & (srv > 0), np.nan_to_num(b5[:, 5]), 0.0)}


def second_series(store, s0, s1, feeds, opts):
    """Per whole second b in [s0, s1]: what the bot's once-a-second loop would hold at that moment (trades before b)."""
    n = int(s1 - s0)
    assert n % 300 == 0 and s0 % 300 == 0
    key = "t_rx" if feeds.get("use_receive_time", True) else "t_ex"
    b = _days(store, "binance", tuple(dict.fromkeys((key, "t_ex", "px"))), s0 - 60, s1)
    # (as the simulator's trade source hands them over: each at its own moment, with its own extra when feeds.jitter_ms is
    # on (2.4: trade_jitter), and never before the one before it)
    t = np.maximum.accumulate(b[key].astype(np.float64) / 1e6 + float(feeds.get("binance_ms", 0.0)) / 1000.0 + trade_jitter(b[key], feeds)) \
        if len(b[key]) else np.zeros(0)
    px = b["px"].astype(np.float64)
    order = np.argsort(t, kind="stable")
    # candles are Binance's: each trade belongs to the minute of its own (exchange) time, whenever it reached us
    by_ex = np.argsort(b["t_ex"], kind="stable")
    tk, pk = b["t_ex"][by_ex].astype(np.float64) / 1e6, px[by_ex]
    t, px = t[order], px[order]
    conns = Conns(paths_canon(feeds.get("paths")))            # (2.4) each connection its own path: the first copy's arrival
    t_sent = t
    if conns:
        t = conns.first("trade", t)
    # (2.4) Binance's sockets not up all through (feeds["hear"]: "trade", "quote"): the bot's price is what it HEARD. A
    # trade or a quote sent while no socket of its kind was up never reached it. (The candles below are Binance's own.)
    hear_b = HR.cut(feeds.get("hear"), s0 - 120.0, s1 + 120.0) or {}
    if hear_b.get("trade"):
        keep_ = heard_mask(hear_b["trade"], t_sent, t)
        t, px = t[keep_], px[keep_]
    # (2.4) the bot's candle lists, message by message, and what its pass reads off them (botcandles.py)
    kc_ = candle_events(store, s0 + WARM_S, s1, feeds, opts, conns, hear_b)
    # the bot's Binance price is the newest of two streams: trades, and the middle of the best bid and ask (bookTicker).
    # Both move its price and both wake its entry check. At one instant the trades are handed over first, as the simulator does.
    if feeds.get("binance_quotes", True):
        q = _days(store, "binance_q", ("t_rx", "bid", "ask"), s0 - 60, s1)
        if len(q["t_rx"]):
            tq = q["t_rx"].astype(np.float64) / 1e6 + float(feeds.get("binance_ms", 0.0)) / 1000.0
            mid = (np.round(q["bid"].astype(np.float64), 2) + np.round(q["ask"].astype(np.float64), 2)) / 2.0
            oq = np.argsort(tq, kind="stable")
            tq, mid = tq[oq], mid[oq]
            tq_sent = tq
            if conns:
                tq = conns.first("quote", tq)
            if hear_b.get("quote"):
                keep_ = heard_mask(hear_b["quote"], tq_sent, tq)
                tq, mid = tq[keep_], mid[keep_]
            both_t, both_p = np.r_[t, tq], np.r_[px, mid]
            o2 = np.lexsort((np.r_[np.zeros(len(t)), np.ones(len(tq))], both_t))
            t, px = both_t[o2], both_p[o2]
    bnd = np.searchsorted(tk, s0 + np.arange(n + 1), side="left")
    cnt = np.diff(bnd)
    ne = cnt > 0
    first, last, mx, mn = (np.full(n, np.nan) for _ in range(4))
    if ne.any():
        seg = pk[:bnd[-1]]
        starts = bnd[:-1][ne]
        first[ne], last[ne] = seg[starts], seg[bnd[1:][ne] - 1]
        mx[ne], mn[ne] = np.maximum.reduceat(seg, starts), np.minimum.reduceat(seg, starts)
    M = n // 60
    f2, l2, mx2, mn2 = first.reshape(M, 60), last.reshape(M, 60), mx.reshape(M, 60), mn.reshape(M, 60)
    has = np.cumsum(np.isfinite(l2), axis=1) > 0                              # the minute has a trade by then
    hi_run, lo_run = np.fmax.accumulate(mx2, axis=1), np.fmin.accumulate(mn2, axis=1)
    cl_run = _ffill_rows(l2)
    j0 = np.argmax(np.isfinite(f2), axis=1)
    o_m = f2[np.arange(M), j0]                                                # NaN when the minute has no trade
    # --- finished 1-minute candles (a minute without a trade repeats the close before it)
    C = _ffill(cl_run[:, 59].copy())
    empty = ~np.isfinite(o_m)
    Cprev = np.r_[np.nan, C[:-1]]
    O = np.where(empty, Cprev, o_m)
    H = np.where(empty, Cprev, hi_run[:, 59])
    L = np.where(empty, Cprev, lo_run[:, 59])
    # (2.4) [candles] phase_ms: Binance's candle pushes sit that far after the whole seconds, so a push holds the forming
    # candle with the trades up to second + phase. The forming candle below is then kept as of those moments: column j of
    # minute m is the minute's trades before 60m + j + phase (the finished candles above are whole minutes either way).
    k_ph = float(feeds.get("kline_phase_ms", 0.0) or 0.0) / 1000.0
    k_ph -= math.floor(k_ph)                                                  # (whole seconds of it move the index: features.build)
    if k_ph > 0:
        edges = (s0 + 60.0 * np.arange(M))[:, None] + np.r_[0.0, k_ph + np.arange(60)][None, :]      # 61 pieces a minute; the last
        st_ = np.searchsorted(tk, edges.reshape(-1), side="left")            # one (after 59 s + phase) is no push's
        en_ = np.r_[st_[1:], np.searchsorted(tk, s0 + 60.0 * M, side="left")]
        nz_ = en_ > st_
        last_p, mx_p, mn_p = (np.full(M * 61, np.nan) for _ in range(3))
        if nz_.any():
            seg_ = pk[:en_[-1]]
            last_p[nz_] = seg_[en_[nz_] - 1]
            mx_p[nz_], mn_p[nz_] = np.maximum.reduceat(seg_, st_[nz_]), np.minimum.reduceat(seg_, st_[nz_])
        l2, mx2, mn2 = (a.reshape(M, 61)[:, :60] for a in (last_p, mx_p, mn_p))
        has = np.cumsum(np.isfinite(l2), axis=1) > 0
        hi_run, lo_run = np.fmax.accumulate(mx2, axis=1), np.fmin.accumulate(mn2, axis=1)
        cl_run = _ffill_rows(l2)
    alpha = 2.0 / (EWMA_SPAN + 1.0)
    r = np.log(C / Cprev)
    var_done = _ewm(np.where(np.isfinite(r), r * r, np.nan), alpha)
    d = C - Cprev
    rsi_n = max(2.0, float(opts.get("rsi_period", RSI_PERIOD)))              # (2.3) the bot's settings.RSI_PERIOD
    eu_done = _ewm(np.where(np.isfinite(d), np.maximum(d, 0.0), np.nan), 1.0 / rsi_n)
    ed_done = _ewm(np.where(np.isfinite(d), np.maximum(-d, 0.0), np.nan), 1.0 / rsi_n)
    # the plain volatility of the last S1M_BARS closes (the forming candle's included once it has a trade): running sums
    rz = np.where(np.isfinite(r), r, 0.0)
    c1, c2, cn = np.r_[0.0, np.cumsum(rz)], np.r_[0.0, np.cumsum(rz * rz)], np.r_[0, np.cumsum(np.isfinite(r))]
    hc = (O + H + L + C) / 4.0
    ho = _ewm(np.r_[np.nan, hc[:-1]], 0.5)
    g_done = hc >= ho
    st_done = _streak(g_done)
    prev = lambda a: np.r_[np.nan, a[:-1].astype(np.float64)][:, None]       # the value after the minute before, per row
    # --- the forming 1-minute candle, second by second
    c_f = np.where(has, cl_run, Cprev[:, None])
    r_f = np.where(has, np.log(cl_run / Cprev[:, None]), np.nan)
    var_f = np.where(has & np.isfinite(r_f), (1 - alpha) * prev(var_done) + alpha * r_f * r_f, prev(var_done))
    sigma = np.sqrt(np.maximum(var_f, 0.0) / 60.0)
    mi = np.arange(M)

    def _std(lo, extra):                                # finished minutes lo..m-1, plus the forming minute's return where it has one
        a1, a2, an = (c1[mi] - c1[lo])[:, None], (c2[mi] - c2[lo])[:, None], (cn[mi] - cn[lo])[:, None].astype(np.float64)
        e = np.where(extra & np.isfinite(r_f), r_f, 0.0)
        k_ = an + (extra & np.isfinite(r_f))
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = (a1 + e) / k_
            v = (a2 + e * e) / k_ - mu * mu
        return np.where(k_ >= 10, np.sqrt(np.maximum(v, 0.0)), np.nan)
    sig1m = np.where(has, _std(np.maximum(mi - (S1M_BARS - 2), 0), has), _std(np.maximum(mi - (S1M_BARS - 1), 0), has))
    d_f = np.where(has, cl_run - Cprev[:, None], np.nan)
    k = (rsi_n - 1.0) / rsi_n
    eu_f = np.where(has, k * prev(eu_done) + np.maximum(d_f, 0.0) / rsi_n, prev(eu_done))
    ed_f = np.where(has, k * prev(ed_done) + np.maximum(-d_f, 0.0) / rsi_n, prev(ed_done))
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(ed_f > 0, 100.0 - 100.0 / (1.0 + eu_f / ed_f), 100.0)
    rsi = np.where(np.isfinite(eu_f) & np.isfinite(ed_f), rsi, np.nan)
    ho_f = 0.5 * prev(ho) + 0.5 * prev(hc)
    g_f = np.where(has, (o_m[:, None] + hi_run + lo_run + cl_run) / 4.0 >= ho_f, prev(g_done) > 0.5)
    pg, ps = prev(g_done) > 0.5, np.nan_to_num(prev(st_done))
    st_f = np.where(has, np.where(g_f == pg, ps + 1, 1), ps)
    # --- 5-minute candles: finished, and the forming one
    Q = M // 5
    O5m, H5m, L5m, C5m = (a.reshape(Q, 5) for a in (O, H, L, C))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # the very first rows have no price yet
        O5, H5, L5, C5 = O5m[:, 0], np.nanmax(H5m, axis=1), np.nanmin(L5m, axis=1), C5m[:, 4]
    hc5 = (O5 + H5 + L5 + C5) / 4.0
    ho5 = _ewm(np.r_[np.nan, hc5[:-1]], 0.5)
    g5_done = hc5 >= ho5
    st5_done = _streak(g5_done)
    q_of = np.arange(M) // 5
    r_of = np.arange(M) % 5
    Hbefore = np.c_[np.full(Q, np.nan), np.fmax.accumulate(H5m, axis=1)[:, :4]].reshape(M)     # finished minutes of the bucket so far
    Lbefore = np.c_[np.full(Q, np.nan), np.fmin.accumulate(L5m, axis=1)[:, :4]].reshape(M)
    O5f = np.where(r_of == 0, O, O5[q_of])[:, None]
    H5f = np.fmax(Hbefore[:, None], np.where(has, hi_run, np.nan))
    L5f = np.fmin(Lbefore[:, None], np.where(has, lo_run, np.nan))
    started = has | (r_of > 0)[:, None]                                       # the 5-minute candle exists by then
    p5 = lambda a: np.r_[np.nan, a[:-1].astype(float)][q_of][:, None]
    ho5_f = 0.5 * p5(ho5) + 0.5 * p5(hc5)
    g5_f = np.where(started, (O5f + H5f + L5f + c_f) / 4.0 >= ho5_f, p5(g5_done) > 0.5)
    pg5, ps5 = p5(g5_done) > 0.5, np.nan_to_num(p5(st5_done))
    st5_f = np.where(started, np.where(g5_f == pg5, ps5 + 1, 1), ps5)
    hag = np.maximum(np.where(g_f, st_f, 0), np.where(g5_f, st5_f, 0))
    har = np.maximum(np.where(~g_f, st_f, 0), np.where(~g5_f, st5_f, 0))
    # (2.4) the two halves by themselves: the one-minute and the five-minute candles come over a connection each, and when
    # the two have paths of their own the bot's pass may hold one stream's newer message and the other's older one
    hag1, hag5 = np.where(g_f, st_f, 0), np.where(g5_f, st5_f, 0)
    har1, har5 = np.where(~g_f, st_f, 0), np.where(~g5_f, st5_f, 0)
    # --- (2.2) the bot's other volatility models and its ADX, on the candles the bot keeps (240 one-minute, 200 five-minute,
    # the forming one last). The five-minute candles from before this series come from the recording's own candles, as the
    # bot's first read of them does.
    four_ln2 = 4.0 * math.log(2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Parkinson: the last 5 one-minute candles' high-low ranges, scaled onto the close-to-close size of all 240
        a_done = np.where((H >= L) & (L > 0), np.log(H / L) ** 2 / four_ln2, np.nan)
        a_f = np.where(has & (hi_run >= lo_run) & (lo_run > 0), np.log(hi_run / lo_run) ** 2 / four_ln2, np.nan)
        A1, An = np.r_[0.0, np.cumsum(np.nan_to_num(a_done))], np.r_[0, np.cumsum(np.isfinite(a_done))]
        r2 = np.where(np.isfinite(r), r * r, 0.0)
        R2, Rn = np.r_[0.0, np.cumsum(r2)], np.r_[0, np.cumsum(np.isfinite(r))]
        Cn = np.r_[0, np.cumsum(np.isfinite(C))]                               # finished candles so far (the bot's list has no more)

        def win(cum, n_done):                           # the sum over the last n_done finished minutes before minute m, per minute
            lo = np.maximum(mi - n_done, 0)
            return (cum[mi] - cum[lo])[:, None]
        have = np.where(has, 1, 0)                      # the forming candle is in its list (else: one more finished one)
        pick = lambda cum, n_with, n_without: np.where(has, win(cum, n_with), win(cum, n_without))
        s_short = pick(A1, PK_BARS - 1, PK_BARS) + np.nan_to_num(a_f)
        n_short = pick(An, PK_BARS - 1, PK_BARS) + np.isfinite(a_f)
        s_all = pick(A1, KLINES_1M - 1, KLINES_1M) + np.nan_to_num(a_f)
        n_all = pick(An, KLINES_1M - 1, KLINES_1M) + np.isfinite(a_f)
        # returns between the closes the bot holds: 240 closes are 239 returns; the oldest return of a full list is left out
        rr_f = np.where(has & np.isfinite(r_f), r_f * r_f, 0.0)
        q_sum = pick(R2, KLINES_1M - 2, KLINES_1M - 1) + rr_f
        q_n = pick(Rn, KLINES_1M - 2, KLINES_1M - 1) + (has & np.isfinite(r_f))
        n_cand = np.minimum(pick(Cn, KLINES_1M - 1, KLINES_1M) + have, KLINES_1M)       # candles in its list
        pk_short = np.where(n_short > 0, np.sqrt(s_short / np.maximum(n_short, 1)), np.nan)
        pk_all = np.where(n_all > 0, np.sqrt(s_all / np.maximum(n_all, 1)), np.nan)
        c2c = np.where(q_n >= 10, np.sqrt(q_sum / np.maximum(q_n, 1)), np.nan)
        scale = np.where((pk_all > 0) & (q_n + 1 >= 12) & (q_n >= 10) & (c2c > 0), np.clip(c2c / pk_all, 0.5, 2.0), 1.0)
        spk = np.where((pk_short > 0) & (n_cand >= max(3, PK_BARS)), pk_short * scale / math.sqrt(60.0), np.nan)
    # five-minute candles as the bot holds them: those before this series from the recording's candles, then this series' own
    pre = [x for x in store.candles(300, s0, KLINES_5M + 2) if x["openTime"] < s0 * 1000.0]
    ok5 = np.isfinite(C5) & np.isfinite(H5) & np.isfinite(L5)
    first5 = int(np.argmax(ok5)) if ok5.any() else Q                           # (before the recording's first trade there is no candle)
    Hx = np.r_[[x["high"] for x in pre] if first5 == 0 else [], H5[first5:]].astype(np.float64)
    Lx = np.r_[[x["low"] for x in pre] if first5 == 0 else [], L5[first5:]].astype(np.float64)
    Cx = np.r_[[x["close"] for x in pre] if first5 == 0 else [], C5[first5:]].astype(np.float64)
    P5 = (len(pre) if first5 == 0 else 0) - first5                             # bucket q of the series is candle q + P5 of this list
    hx, lx, cx = Hx.tolist(), Lx.tolist(), Cx.tolist()
    q0 = max(0, int((s0 + WARM_S - 300.0 - s0) // 300) - 1)                    # the buckets the day's windows can ask about
    adx_done, st_atr, st_sp, st_sm, st_adx = (np.full(Q, np.nan) for _ in range(5))
    for q in range(q0, Q):
        e = q + P5                                                             # candles before bucket q: [.., e)
        if e < 1:
            continue
        lo_a, lo_b = max(0, e - KLINES_5M), max(0, e - (KLINES_5M - 1))
        v = adx_of(hx[lo_a:e], lx[lo_a:e], cx[lo_a:e])                         # the forming candle not there yet: 200 finished ones
        adx_done[q] = np.nan if v is None else v
        if e - lo_b + 1 >= 2 * ADX_PERIOD + 1:                                 # with the forming candle: 199 finished ones and one more step
            stt = adx_state(hx[lo_b:e], lx[lo_b:e], cx[lo_b:e])
            if stt is not None and stt[3] is not None:
                st_atr[q], st_sp[q], st_sm[q], st_adx[q] = stt
    hp, lp, cp = (np.r_[np.nan, a[:-1]] for a in (H5, L5, C5))                 # the finished candle before each bucket
    if P5 > 0 and Q > 0:
        hp[0], lp[0], cp[0] = Hx[P5 - 1], Lx[P5 - 1], Cx[P5 - 1]
    g = lambda a: a[q_of][:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tr_f = np.fmax(H5f - L5f, np.fmax(np.abs(H5f - g(cp)), np.abs(L5f - g(cp))))
        up_f, dn_f = H5f - g(hp), g(lp) - L5f
        pdm_f = np.where((up_f > dn_f) & (up_f > 0.0), up_f, 0.0)
        mdm_f = np.where((dn_f > up_f) & (dn_f > 0.0), dn_f, 0.0)
        atr2 = g(st_atr) - g(st_atr) / ADX_PERIOD + tr_f
        sp2, sm2 = g(st_sp) - g(st_sp) / ADX_PERIOD + pdm_f, g(st_sm) - g(st_sm) / ADX_PERIOD + mdm_f
        pdi, mdi = np.where(atr2 > 0, 100.0 * sp2 / atr2, 0.0), np.where(atr2 > 0, 100.0 * sm2 / atr2, 0.0)
        dx_f = np.where(pdi + mdi > 0, 100.0 * np.abs(pdi - mdi) / (pdi + mdi), 0.0)
        adx_with = np.where(np.isfinite(g(st_adx)) & np.isfinite(tr_f), (g(st_adx) * (ADX_PERIOD - 1) + dx_f) / ADX_PERIOD, np.nan)
        adx = np.where(started, adx_with, g(adx_done))
        # the regime model: every five-minute close the bot holds (200: 199 returns), and the last 13 (12 returns)
        r5x = np.r_[np.nan, np.log(Cx[1:] / Cx[:-1])] if len(Cx) else np.zeros(0)       # the return INTO each candle of the list
        ok_r = np.isfinite(r5x)
        X1, X2, Xn = (np.r_[0.0, np.cumsum(np.where(ok_r, r5x, 0.0))], np.r_[0.0, np.cumsum(np.where(ok_r, r5x * r5x, 0.0))],
                      np.r_[0, np.cumsum(ok_r)])
        e_of = np.clip(np.arange(Q) + P5, 0, len(Cx))                          # per bucket: how many candles of the list are before it

        def win5(cum, n_ret):                           # the sum over the last n_ret returns into finished candles before bucket q
            lo_ = np.clip(e_of - n_ret, 0, None)
            return (cum[e_of] - cum[lo_])[q_of][:, None]
        r5_f = np.where(started, np.log(c_f / g(cp)), np.nan)
        ok_f = started & np.isfinite(r5_f)

        def stats(n_with, n_without):                   # mean and standard deviation of the returns the bot's list gives
            a1 = np.where(started, win5(X1, n_with), win5(X1, n_without)) + np.where(ok_f, r5_f, 0.0)
            a2 = np.where(started, win5(X2, n_with), win5(X2, n_without)) + np.where(ok_f, r5_f * r5_f, 0.0)
            k_ = np.where(started, win5(Xn, n_with), win5(Xn, n_without)) + ok_f
            mu = a1 / np.maximum(k_, 1)
            sd = np.sqrt(np.maximum(a2 / np.maximum(k_, 1) - mu * mu, 0.0))
            return mu, sd, k_
        n5 = min(RV_LONG, KLINES_5M)                    # realized_drift_vol(candles_5m, 300): of the 200 it holds
        mu_l, sd_l, k_l = stats(n5 - 2, n5 - 1)
        _, sd_s, k_s = stats(RV_SHORT - 1, RV_SHORT)
        long_ok = (k_l + 1 >= 20) & (k_l >= 10) & (sd_l > 0)
        short_ok = (k_s + 1 >= 6) & (k_s >= 5)
        ratio = sd_s / sd_l
        w = np.clip((ratio - 1.0) / max(1e-6, RV_HOT - 1.0), 0.0, 1.0)
        sd_eff = np.where(short_ok & (sd_s > sd_l), w * sd_s + (1.0 - w) * sd_l, sd_l)
        srv = np.where(long_ok & (sd_eff > 0), sd_eff / math.sqrt(300.0), np.nan)
        drv = np.where(long_ok & (sd_eff > 0), mu_l / 300.0, 0.0)
    # where a model has no number the bot falls back on its usual volatility (and no drift): main.py, the sigma_s lines
    spk_raw, srv_raw = spk, srv
    spk, srv = np.where(np.isfinite(spk), spk, sigma), np.where(np.isfinite(srv), srv, sigma)
    cand1, cand5 = (O, H, L, C, has, o_m, hi_run, lo_run, cl_run), (Hx, Lx, Cx, P5, H5f, L5f, c_f, started)   # (the candles themselves: gpu_check.py)
    # --- spot, the settlement price and the basis, once a second
    bs = np.searchsorted(t, s0 + np.arange(n + 1), side="left") - 1          # the last Binance price before each whole second
    spot = np.where(bs >= 0, px[np.clip(bs, 0, None)], np.nan)
    # what reached the bot (hearing.py): everything, unless a price socket was down for a while (feeds["hear"])
    osrc, orx, opx, oavg = settlement_prices(store, s0, s1, feeds)
    hear_px = HR.prices_only(HR.cut(feeds.get("hear"), s0 - 120.0, s1 + 120.0))      # (2.4: the book feed's stretches are build_day's)
    H = HR.heard(osrc, orx, opx, oavg, hear_px,
                 extra={"bolt": conns.extra("bolt"), "rtds": conns.extra("rtds")} if conns else None)
    # (2.4) the chain's price feed as the bot's chain socket gave it (feeds["chain"]: exact.feeds_for / feeds_of_run)
    H["c_a"], H["c_p"], H["c_n"] = HR.chain_heard(feeds.get("chain"), osrc, opx, s0 - 120.0, s1 + 120.0, conns.extra("chain") if conns else None,
                                                  marks=True)
    price = HR.Price(H, prices=float(opts.get("ps_prices", 1.0)) > 0)
    ora, fresh, _ = price.at(s0 + np.arange(n + 1), side="left")              # the price it holds just before each whole second
    raw = spot - ora
    raw = np.where(np.abs(raw) > 0.02 * ora, np.nan, raw)                     # the bot's guard against a corrupt feed
    sec_ = s0 + np.arange(n + 1)                                              # (past the recording's last price is not a gap the bot lived through)
    plain_basis = (bool(np.all(fresh[np.isfinite(ora) & (sec_ <= (float(H["b_a"][-1]) if len(H["b_a"]) else -1.0))]))
                   and (feeds.get("hear") is None or (hear_px is None and (feeds.get("hear") or {}).get("book") is not None)))
    if plain_basis:                                                           # a fresh price at every pass: the plain average
        basis = _ewm(raw, 1.0 - math.exp(-math.log(2.0) / BASIS_HALFLIFE_S))
    else:                                                                     # the bot's own rule, second by second
        basis = _basis_bot(raw, fresh)
    pad = lambda a: np.r_[np.nan, a.reshape(-1).astype(np.float64)]           # index b: the state at whole second s0 + b
    if k_ph > 0:                                                              # (2.4) ... at s0 + b + the candle pushes' phase
        pad = lambda a: np.r_[a.reshape(-1).astype(np.float64), np.nan]
    return {"s0": s0, "n": n, "sigma": pad(sigma), "rsi": pad(rsi), "hag": pad(hag), "har": pad(har),
            "hag1": pad(hag1), "hag5": pad(hag5), "har1": pad(har1), "har5": pad(har5), "sig1m": pad(sig1m), "spot": spot, "basis": basis,
            "adx": pad(adx), "spk": pad(spk), "srv": pad(srv), "drv": pad(drv), "spk_raw": pad(spk_raw), "srv_raw": pad(srv_raw),
            "c1": cand1, "c5": cand5,
            "bin_t": t, "bin_px": px, "candle_t": tk, "candle_px": pk, "ora_src": H["b_s"], "ora_rx": H["b_a"], "ora_px": H["b_p"],
            **kc_,
            "ora_avg": H["b_v"], "ora_all": price.arrivals(), "price": price, "H": H, "o5": O5, "o1": O, "basis_bot": not plain_basis,
            "ps_tol_s": float(opts.get("ps_tol_s", PICK_TOLERANCE_S))}


def _basis_bot(raw, fresh, halflife=BASIS_HALFLIFE_S, max_age=HR.BASIS_MAX_AGE_S):
    """bot/indicators.py BasisTracker, pass by pass (one a second): it is updated only with a fresh settlement price, by
    the time since its last update; not updated for max_age it is "not ready" (NaN here: the bot's model then compares
    Binance's price with Binance's own candle open) and starts again from the next fresh price."""
    out = np.full(len(raw), np.nan)
    val, last = None, -1e18
    a1 = 1.0 - math.exp(-math.log(2.0) / halflife)
    for b in range(len(raw)):
        r = raw[b]
        if fresh[b] and r == r:
            if val is None or (b - last) > max_age:
                val = float(r)
            else:
                dt = b - last
                alpha = a1 if dt == 1 else 1.0 - math.exp(-math.log(2.0) * dt / halflife)
                val = (1.0 - alpha) * val + alpha * float(r)
            last = b
        if val is not None and (b - last) <= max_age:
            out[b] = val
    return out


def _ffill_rows(a):
    idx = np.where(np.isfinite(a), np.arange(a.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(a, idx, axis=1)
    out[~np.isfinite(out)] = np.nan
    return out


def _levels(p, s, k):
    """The first k real levels of each row (a price, with a size above 0), best first -> (prices, sizes) as 8-byte
    numbers (the recorded numbers themselves: a size is met to the last digit Polymarket gave it), NaN and 0 after the
    last real one. The simulated exchange skips the same empty levels (store.py book)."""
    n = len(p)
    out_p, out_s = np.full((n, k), np.nan, dtype=np.float64), np.zeros((n, k), dtype=np.float64)
    p, s = np.asarray(p, dtype=np.float64), np.asarray(s, dtype=np.float64)
    if not n or not k or p.ndim != 2 or not p.shape[1]:
        return out_p, out_s
    ok = np.isfinite(p) & (s > 0)
    order = np.argsort(~ok, axis=1, kind="stable")[:, :k]
    kk = np.take_along_axis(ok, order, axis=1)
    m = order.shape[1]
    out_p[:, :m] = np.where(kk, np.take_along_axis(p, order, axis=1), np.nan)
    out_s[:, :m] = np.where(kk, np.take_along_axis(s, order, axis=1), 0.0)
    return out_p, out_s


class HeardSide:
    """(2.4) One token's recorded book and trades as the bot HEARD them over a book feed that was not up all through (the
    same names as store.Side). dump: which rows are the book a (re)subscription brought, not a recorded message."""
    __slots__ = ("bt_ex", "bt_rx", "bp", "bs", "ap", "as_", "tt_ex", "tt_rx", "tp", "ts", "td", "n", "levels", "dump", "rows", "prints")


def book_up(feeds, t0, t1):
    """feeds["hear"]["book"] for [t0, t1]: the stretches [[from, to], ...] in which a book socket of the bot's was open and
    served (`from`: when its subscription took effect), or None when one was up all through it."""
    cut = HR.cut(feeds.get("hear"), t0, t1)
    return None if not cut else (cut.get("book") or None)


def heard_mask(up, sent, got):
    """Which messages the bot heard: sent after a stretch's start (what was sent before a subscription took effect is not
    for it) and with it by the stretch's end (what is still on its way when the socket is let go of never arrives)."""
    keep = np.zeros(len(sent), dtype=bool)
    for a, b in up:
        keep |= (sent > a) & (got <= b)
    return keep


def heard_side(sd, up, key, tkey, off, lo=-np.inf, hi=np.inf):
    """A store.Side -> what the bot heard of it (HeardSide). up: book_up(...). key, tkey: the time columns the layout goes
    by ("bt_rx" / "tt_rx", or the exchange's own); off: the feed's offset (a number, or _Shift with the connections).
    lo, hi: the bot follows this token's book between these moments at the widest (a subscription outside them brings
    no book of it).
      a recorded row or trade   heard when it was sent while a socket was up (heard_mask)
      a (re)subscription        brings the book in force at that moment: one more row, at that moment, holding the last
                                recorded row sent by then (Polymarket sends the whole book to a socket that asks); the bot
                                has heard nothing of the trades in between, and never will
    The rows stay in the order the bot got them. With no stretch that touches this token's rows the Side itself comes back."""
    if sd is None or not sd.n or not up:
        return sd
    off_f = float(off)
    rec = np.asarray(getattr(sd, key), dtype=np.float64) / 1e6
    sent, got = rec + off_f, rec + off
    keep = heard_mask(up, sent, got)
    rows, when, dump = [np.flatnonzero(keep)], [np.asarray(getattr(sd, key))[keep]], [np.zeros(int(keep.sum()), dtype=bool)]
    for a, _ in up:
        if a <= HR.EVER or a < sent[0] or a < lo or a > hi:
            continue                                       # (before its first row there is no book to bring)
        r = int(np.searchsorted(sent, a, side="right")) - 1
        rows.append(np.array([r]))
        when.append(np.array([int(round((a - off_f) * 1e6))], dtype=np.asarray(getattr(sd, key)).dtype))
        dump.append(np.ones(1, dtype=bool))
    tk = None
    if len(sd.tp):
        trec = np.asarray(getattr(sd, tkey), dtype=np.float64) / 1e6
        tk = heard_mask(up, trec + off_f, trec + off)
    if keep.all() and len(rows) == 1 and (tk is None or tk.all()):
        return sd
    rows, when, dump = np.concatenate(rows), np.concatenate(when), np.concatenate(dump)
    order = np.lexsort((~dump, when))                      # (at one instant: the book a subscription brought comes first)
    rows, when, dump = rows[order], when[order], dump[order]
    h = HeardSide()
    h.bt_ex = h.bt_rx = when
    h.bp, h.bs, h.ap, h.as_ = np.asarray(sd.bp)[rows], np.asarray(sd.bs)[rows], np.asarray(sd.ap)[rows], np.asarray(sd.as_)[rows]
    h.n, h.levels, h.dump = len(rows), sd.levels, dump
    h.rows = rows                                          # (which recorded row each one is: its own stamp, for ownbook.py)
    h.prints = None if tk is None or tk.all() else np.flatnonzero(tk)      # ... and which recorded trade prints were heard
    if tk is not None:
        h.tt_ex, h.tt_rx = np.asarray(sd.tt_ex)[tk], np.asarray(sd.tt_rx)[tk]
        h.tp, h.ts, h.td = np.asarray(sd.tp)[tk], np.asarray(sd.ts)[tk], np.asarray(sd.td)[tk]
    else:
        h.tt_ex, h.tt_rx, h.tp, h.ts, h.td = sd.tt_ex, sd.tt_rx, sd.tp, sd.ts, sd.td
    return h


def coalesced(sd, key, off_f, gap):
    """(2.4) feeds.book_coalesce_ms: at most one book message per token every `gap` seconds: of the rows the feed would send
    inside one such stretch only the last goes out (services.MarketSource). -> a store.Side with those rows (trades as
    they are); the Side itself when no row falls away."""
    if sd is None or not sd.n or gap <= 0 or sd.n < 2:
        return sd
    tb = np.asarray(getattr(sd, key), dtype=np.float64) / 1e6 + off_f
    bucket = np.floor(tb / gap)
    keep = np.r_[bucket[1:] != bucket[:-1], True]
    if keep.all():
        return sd
    from fetch_data import Side
    return Side.made(sd, np.asarray(sd.bt_ex)[keep], np.asarray(sd.bt_rx)[keep], np.asarray(sd.bp)[keep], np.asarray(sd.bs)[keep],
                     np.asarray(sd.ap)[keep], np.asarray(sd.as_)[keep])


def heard_sizes(a, exact):
    """Sizes as the bot holds them: as recorded when the prepared data keeps them in 8 bytes (the feed words them in full),
    else to the cent (the feed words a 4-byte size with two decimals)."""
    return np.asarray(a, dtype=np.float64) if exact else np.round(np.asarray(a, dtype=np.float64), 2)


_DIFFS = {}                                                # (id of a book's ask prices, levels) -> its changed rows
DIFF_CHUNK = 4096


def _book_diff(sd, L):
    """Rows whose top L levels differ from the row before. Worked out once per book, a few thousand rows at a time."""
    key = (id(sd.ap), L)
    hit = _DIFFS.get(key)
    if hit is not None and hit[0]() is sd.ap:
        return hit[1]
    n = len(sd.ap)
    diff = np.zeros(n, dtype=bool)
    for a in range(0, n - 1, DIFF_CHUNK):
        b = min(n, a + DIFF_CHUNK + 1)                      # one row of overlap
        for P, Z in ((sd.bp, sd.bs), (sd.ap, sd.as_)):
            P, Z = np.asarray(P[a:b, :L], dtype=np.float64), np.asarray(Z[a:b, :L], dtype=np.float64)
            ok = (P == P) & (Z > 0)
            P, Z = np.where(ok, P, np.nan), np.where(ok, Z, 0.0)
            same = ((P[1:] == P[:-1]) | ((P[1:] != P[1:]) & (P[:-1] != P[:-1]))) & (Z[1:] == Z[:-1])
            diff[a + 1:b] |= ~same.all(axis=1)
    _DIFFS[key] = (weakref.ref(sd.ap, lambda _, key=key: _DIFFS.pop(key, None)), diff)
    return diff


def _sent_rows(sd, t_rows, book_off, tkey, want):
    """Which of a token's recorded book rows reach the bot as a message, the way the replay sends them (services.py, feeds.book_as
    "changes"): the first row; a row that follows a trade (Polymarket sends the whole book after a trade); else a row in which
    a price kept (feeds.book_levels; 0: every level the data has) has another size than in the row before. (2.4) And the book
    a (re)subscription brought (HeardSide.dump): a message whatever it holds. -> a mask over the rows."""
    n = len(t_rows)
    if not n:
        return np.zeros(0, dtype=bool)
    L = max(1, min(want, sd.levels or 1) if want > 0 else (sd.levels or 1))
    diff = _book_diff(sd, L).copy()
    if len(sd.tp):
        t_tr = np.sort(np.asarray(getattr(sd, tkey), dtype=np.float64) / 1e6 + book_off)
        seen_by = np.searchsorted(t_tr, t_rows, side="right")
        diff[1:] |= seen_by[1:] > seen_by[:-1]
    diff[0] = True
    d = getattr(sd, "dump", None)
    if d is not None:
        diff |= d
    return diff


def held_asks(sd, t_rows, book_off, tkey, sent, tops, key_ask=None):
    """(41) A token's best ask as the BOT'S CLIENT holds it after each of its heard book rows (bot/ws_data.py: the field
    best_ask of its book). Where the row has asks: the lowest. Where the ask side is EMPTY it depends on the message that
    brought the row, as Polymarket words them (services.py):
      a whole book (the first row, a row that follows a trade print, the book a subscription brought)   -> none (NaN):
            the bot's pass then asks Polymarket's REST service for that token's price (main.py fetch_snapshot_for_market)
      a price_change message (any other row that changes a level kept)   -> 1.0: each entry carries "best_ask":"1"
      a best_bid_ask message (sockets with the custom features: `tops`), which follows a row's message whenever the top is
            not what the last such message said (never the book a subscription brought)   -> 1.0
      a row that is no message   -> what it held before
    sent: which rows are messages (_sent_rows; None: every row is a whole book, feeds.book_as "books")."""
    a = np.round(np.asarray(sd.ap[:, 0], dtype=np.float64), 4)
    n = len(a)
    with np.errstate(invalid="ignore"):
        emp = ~((a == a) & (np.asarray(sd.as_[:, 0], dtype=np.float64) > 0))
    if not n or not emp.any():
        return a
    whole = np.zeros(n, dtype=bool)
    whole[0] = True
    if sent is None:
        whole[:] = True
    elif len(sd.tp):
        t_tr = np.sort(np.asarray(getattr(sd, tkey), dtype=np.float64) / 1e6 + book_off)
        seen_by = np.searchsorted(t_tr, t_rows, side="right")
        whole[1:] |= seen_by[1:] > seen_by[:-1]
    d = getattr(sd, "dump", None)
    dump = np.zeros(n, dtype=bool) if d is None else np.asarray(d, dtype=bool)
    is_msg = np.ones(n, dtype=bool) if sent is None else np.asarray(sent, dtype=bool)
    changed = np.zeros(n, dtype=bool)                      # a best_bid_ask message follows this row's message
    if tops:
        with np.errstate(invalid="ignore"):
            b0 = np.asarray(sd.bp[:, 0], dtype=np.float64) if sd.levels else np.full(n, np.nan)
            bb = np.where((b0 == b0) & (np.asarray(sd.bs[:, 0], dtype=np.float64) > 0), b0, 0.0) if sd.levels else np.zeros(n)
        ba = np.where(emp, 1.0, np.asarray(sd.ap[:, 0], dtype=np.float64))
        idx = np.flatnonzero(is_msg & ~dump)
        if len(idx):
            ch = np.ones(len(idx), dtype=bool)
            ch[1:] = (bb[idx][1:] != bb[idx][:-1]) | (ba[idx][1:] != ba[idx][:-1])
            changed[idx] = ch
    out = a.copy()
    for r in np.flatnonzero(emp).tolist():
        if not is_msg[r]:
            out[r] = out[r - 1] if r > 0 else np.nan
        elif dump[r]:
            out[r] = np.nan
        elif whole[r]:
            out[r] = 1.0 if changed[r] else np.nan
        else:
            out[r] = 1.0
    return out


def twap_at(ser, boundary):
    """(value, when the bot receives it) of the 60-second average for a window boundary: the first point of the bot's
    price-stream list stamped at or after it, if within the pick tolerance (the average itself is Polymarket's number
    for that point: the mean of the prices stamped in the 60 s up to its stamp)."""
    v, t = ser["price"].average(boundary, float(ser.get("ps_tol_s", PICK_TOLERANCE_S)))
    return (None, None) if v is None else (v, t)


def _book_times(store, slug, key, off, t_from, t_to, tkey=None, tick=False, get=None, sent=None):
    """Arrival times of a market's messages in [t_from, t_to), one array per side: its book changes, and with tkey its
    trade prints too (the bot's socket handler wakes its entry check on either). tick (2.4): and the tick_size_change
    message of each side, the moment its book is first past the tick limits. get (2.4): the market's data as the bot
    heard it (build_day: a book feed that was not up all through). sent (2.4): feeds.book_levels when the feed sends
    changes (a recorded row that changes no price kept is no message: _sent_rows); None: every row is one."""
    z = (get or store.market_data)(slug)
    out = []
    for side in ((z["u"], z["d"]) if z is not None else ()):
        if side.n:
            tb = np.asarray(getattr(side, key), dtype=np.float64) / 1e6 + off
            if sent is not None:
                tb = tb[_sent_rows(side, tb, off, tkey or ("tt_rx" if key == "bt_rx" else "tt_ex"), int(sent))]
            if tkey is not None and len(side.tp):
                tb = np.sort(np.concatenate([tb, np.asarray(getattr(side, tkey), dtype=np.float64) / 1e6 + off]))
            out.append(tb[(tb >= t_from) & (tb < t_to)])
            if tick:
                out.append(_tick_time(side, key, off, t_from, t_to))
    return out


def _tick_time(side, key, off, t_from, t_to):
    """(2.4) When a side's tick_size_change message reaches the bot, if in [t_from, t_to): a one-element array, or none."""
    from fetch_data import first_small_tick
    t = first_small_tick(side, key == "bt_rx")
    if not np.isfinite(t):
        return np.zeros(0)
    at = np.array([t]) + off
    return at[(at >= t_from) & (at < t_to)]


def _new_markets(store, key, off, t_from, t_to, lead_s):
    """(2.4) When each new_market message of the data's markets reaches a book socket with the custom features, in
    [t_from, t_to): lead_s before the market's start, or (lead_s < 0) at its first recorded book row. Sorted."""
    out = []
    for tf_ in sorted(store.by_tf):
        for m in store.by_tf[tf_]:
            if m.start < t_from - 7200.0 or m.start > t_to + 7200.0:
                continue
            if lead_s > 0:
                out.append(m.start - lead_s)
                continue
            firsts = [t / 1e6 for t in store.first_times(m.slug, key)]
            if firsts:
                out.append(float((np.array([min(firsts)]) + off)[0]))
    out = np.sort(np.asarray(out, dtype=np.float64))
    return out[(out >= t_from) & (out < t_to)]


def moments(m, bin_t, oracle_t, book_ts, opts, more=()):
    """The times (UNIX seconds, rising, distinct) at which the bot looks at its entry in window m. `more`: arrival
    times of the other books the bot follows (the other timeframe's market, the next window's), already cut to
    the span in which they wake it."""
    if float(opts["step_ms"]) > 0:
        step = float(opts["step_ms"]) / 1000.0
        return m.start + np.arange(int(round((m.end - m.start) / step))) * step
    parts = []
    if opts["wake_binance"]:
        parts.append(bin_t[np.searchsorted(bin_t, m.start, side="left"):np.searchsorted(bin_t, m.end, side="left")])
    if opts["wake_oracle"]:
        parts.append(oracle_t[np.searchsorted(oracle_t, m.start, side="left"):np.searchsorted(oracle_t, m.end, side="left")])
    since = m.start if opts["wake_book"] else m.end - float(opts["book_wake_last_s"])
    if since < m.end:
        parts += [tb[(tb >= since) & (tb < m.end)] for tb in book_ts] + list(more)
    t = np.unique(np.concatenate(parts)) if parts else np.zeros(0)
    gap = float(opts["tick_gap_ms"]) / 1000.0
    if gap > 0 and len(t) > 1:                              # the last moment of each tick_gap_ms
        bucket = np.floor((t - m.start) / gap)
        t = t[np.r_[bucket[1:] != bucket[:-1], True]]
    return t


def build_day(store, tf, day_start, feeds, opts):
    """One day's windows -> arrays (see the top of the file). Returns None when the day has no window."""
    opts = dict(DEFAULTS, **(opts or {}))
    ms = [m for m in store.by_tf.get(tf, []) if day_start <= m.start < day_start + 86400]
    if not ms:
        return None
    s0 = float(day_start - WARM_S)
    ser = second_series(store, s0, float(day_start + 86400 + 300), feeds, opts)
    tt, tp = ser["bin_t"], ser["bin_px"]
    if not len(tt):
        return None
    W = len(ms)
    book_off = float(feeds.get("book_ms", 0.0)) / 1000.0
    conns_ = Conns(paths_canon(feeds.get("paths")))
    if conns_ and conns_.by.get("book"):                      # (2.4) "+ book_off" then also means: over the bot's first connection to get it
        book_off = _Shift(book_off, conns_, "book")
    bkey = "bt_rx" if feeds.get("use_receive_time", True) else "bt_ex"
    # (2.4) the market channel's other events that wake the bot's entry check like a book message ([feeds] tick_events,
    # new_market_s; the layout's top_feed: the bot's socket asks for the custom features)
    ev_tick = bool(feeds.get("tick_events", True))
    ev_lead = float(feeds.get("new_market_s", -1.0) or 0.0)
    ev_new = (_new_markets(store, bkey, book_off, float(day_start) - 600.0, float(day_start) + 86400.0 + 600.0, ev_lead)
              if (ev_lead != 0 and opts.get("top_feed", True)) else np.zeros(0))
    # (2.4) a book feed that was not up all through (feeds["hear"]["book"], hearing.py): the bot's view of every book is
    # what it HEARD (heard_side); what its orders meet at the exchange stays the recording itself
    up_b = book_up(feeds, float(day_start) - WARM_S - 120.0, float(day_start) + 86400.0 + 300.0 + 120.0)
    heard_ = {}
    # (2.4) the feed's own shape: at most one book message per token every book_coalesce_ms; a recorded row that changes
    # no price kept (book_levels) is no message when the feed sends changes (book_as): it wakes nothing
    gap_c = float(feeds.get("book_coalesce_ms", 0.0) or 0.0) / 1000.0
    sent_lv = None if str(feeds.get("book_as", "changes")) == "books" else int(feeds.get("book_levels", 0) or 0)
    want_lv = int(feeds.get("book_levels", 0) or 0)

    def kept_lv(side):
        """How many of a side's recorded levels a book message carries (services.MarketSource.levels): the bot's book holds those."""
        return max(1, min(want_lv, side.levels or 1) if want_lv > 0 else (side.levels or 1))

    def hz(slug):
        """A market's data as the bot heard it."""
        z_ = store.market_data(slug)
        if z_ is None or (up_b is None and gap_c <= 0):
            return z_
        if slug not in heard_:
            mk = store.by_slug.get(slug)
            lo_, hi_ = (float(mk.start) - NEXT_BOOK_EARLY_S - 1.0, float(mk.end)) if mk is not None else (-np.inf, np.inf)
            zz = {o: coalesced(z_[o], bkey, float(book_off), gap_c) for o in ("u", "d")}
            if up_b is not None:
                zz = {o: heard_side(zz[o], up_b, bkey, tkey, book_off, lo_, hi_) for o in ("u", "d")}
            heard_[slug] = zz
            while len(heard_) > 12:
                del heard_[next(iter(heard_))]
        return heard_[slug]
    if up_b is not None and len(ev_new):                  # (a new_market message sent while no socket was up is never heard)
        ev_new = ev_new[heard_mask(up_b, ev_new, ev_new)]
    strike, close, ready = np.full(W, np.nan), np.full(W, np.nan), np.full(W, np.inf)
    cells, books, loops = {k: [] for k in PER_CELL}, {k: [] for k in PER_BOOK}, {k: [] for k in PER_LOOP}
    moms = more_moms(opts)                                    # 2.2: the momentum over other look-backs, beside the layout's own
    for sec_ in moms:
        cells[mom_name(sec_)], loops["l_" + mom_name(sec_)] = [], []
    no_ask = [0, 0, 0]                                        # (40) the day's book rows with no ask on Up's book, on Down's; all its rows
    nbs = []                                                  # per moment: 1 where only the next window's book makes it (NEXT_BOOK_EARLY_S)
    srcs = []                                                 # per moment: what makes it (2.4; see below)
    exact_all = True                                          # the prepared data keeps sizes in 8 bytes (the feed words them in full)
    depth, xoff = {k: [] for k in PER_DEPTH}, [0]
    trades, qoff = {k: [] for k in PER_TRADE}, [0]
    seen = {k: [] for k in PER_SEEN}
    msgs, muoff, mdoff = {"mtu": [], "mtd": [], "ktu": [], "ktd": [], "mnu": [], "mnd": []}, [0], [0]
    kuoff, kdoff = [0], [0]
    km, lead = max(1, int(opts["maker_levels"])), max(0.0, float(opts["msg_lead_s"]))
    tkey = "tt_rx" if feeds.get("use_receive_time", True) else "tt_ex"
    ka, kb, tail = max(1, int(opts["ask_levels"])), max(1, int(opts["bid_levels"])), max(0.0, float(opts["depth_tail_s"]))
    qtail = max(0.0, float(opts["trade_tail_s"]))
    off, boff, loff = [0], [0], [0]
    wake = np.full(W, np.nan)                                 # when the window's first settlement price arrives: the bot runs a pass at once
    # the price stream's prices by their own stamps (as the bot's list of them), with the running integral of the step line
    stream = StreamView(ser["ora_src"], ser["ora_rx"], ser["ora_px"]).at

    # 2.2: how the bot comes by each window's strike and its closing number (hearing.py window_strike), per window
    price, step = ser["price"], max(0.05, float(opts["loop_every_s"]))
    hard = bool(ser.get("basis_bot"))                         # the price sockets had a stretch without a fresh price
    k1, kt2, own_k, kavg = np.full(W, np.nan), np.full(W, np.inf), np.zeros(W, dtype=np.int8), np.full(W, np.nan)
    ta_open, ta_close, pclose, mopen = np.full(W, np.inf), np.full(W, np.inf), np.full(W, np.nan), np.full(W, np.nan)
    sat, sfb, book_at = np.full(W, np.inf), np.full(W, np.inf), np.full(W, np.inf)
    # (2.4) when each token's tick becomes 0.001 (the top of its book first past Polymarket's limits, as the feed has it:
    # services.tick_of), seconds from the window's start; inf: never. What exchange.tick_check goes by at the door.
    tick_u, tick_d = np.full(W, np.inf), np.full(W, np.inf)
    bps, bpoff = [], [0]
    for w, m in enumerate(ms):
        ws = HR.window_strike(price, float(m.start), float(m.end), step, float(opts.get("ps_tol_s", PICK_TOLERANCE_S)))
        if np.isfinite(ws["t1"]):
            strike[w] = ws["k2"] if np.isfinite(ws["t2"]) else ws["k1"]
            ready[w], wake[w] = ws["t1"] - m.start + float(opts["loop_lag_s"]), ws["t1"]
        k1[w], kt2[w], own_k[w], kavg[w], ta_open[w] = ws["k1"], ws["t2"] - m.start, int(ws["own"]), ws["k_avg"], ws["t_avg"]
        v, tv = twap_at(ser, m.end)
        if v is not None:
            close[w], ta_close[w] = v, max(tv, float(m.end))
        pclose[w] = price.one(float(m.end) + HR.OPEN_PASS_S)[0]              # the price the bot holds at its first pass past the end
        q5 = int((m.start - s0) // 300)                       # Binance's candle open the bot's model compares with when its basis is not ready
        mopen[w] = ser["o5"][q5] if 0 <= q5 < len(ser["o5"]) and np.isfinite(ser["o5"][q5]) else np.nan
        bps.append(np.asarray(ws["bare"], dtype=np.float64) - m.start)
        bpoff.append(bpoff[-1] + len(ws["bare"]))
        plain_w = (not ws["own"]) and not np.isfinite(ws["t2"])            # Polymarket's average was its strike from the first (or it has none)
        z_raw = store.market_data(m.slug)                     # the recording: the exchange's own book and trades
        z = hz(m.slug)                                        # (2.4) ... and what the bot heard of it
        if z_raw is not None and z_raw["u"].n and np.asarray(z_raw["u"].as_).dtype != np.float64:
            exact_all = False
        if z_raw is not None and ev_tick:
            from fetch_data import first_small_tick
            tick_u[w] = first_small_tick(z_raw["u"], bkey == "bt_rx") + float(book_off) - m.start
            tick_d[w] = first_small_tick(z_raw["d"], bkey == "bt_rx") + float(book_off) - m.start
        sides = []
        for side in ((z["u"], z["d"]) if z is not None else (None, None)):
            if side is None or not side.n:
                sides.append((np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)))
                continue
            tb = np.asarray(getattr(side, bkey), dtype=np.float64) / 1e6 + book_off
            exact_ = np.asarray(side.as_).dtype == np.float64
            sent_ = None if sent_lv is None else _sent_rows(side, tb, book_off, tkey, sent_lv)
            sides.append((tb, held_asks(side, tb, book_off, tkey, sent_, bool(opts.get("top_feed", True))),      # (41: as the bot's client holds it)
                          # (2.4: of the levels a book message carries, feeds.book_levels: the bot's book holds no others)
                          np.nansum(heard_sizes(side.as_[:, :min(DEPTH_LEVELS, kept_lv(side))], exact_), axis=1),
                          np.round(np.asarray(side.bp[:, 0], dtype=np.float64), 4) if side.levels else np.full(len(tb), np.nan),
                          # (2.4) which of its rows are messages (the others change nothing the bot keeps: they wake nothing)
                          np.ones(len(tb), dtype=bool) if sent_ is None else sent_))
        more, early = [], []                                  # the other books the bot follows while this window runs
        early2 = []                                           # (2.4) ... the other timeframe's market in its first seconds (OTHER_UNSURE_S)
        late3 = []                                            # (42) ... and after them
        since = m.start if opts["wake_book"] else m.end - float(opts["book_wake_last_s"])
        if since < m.end:
            if feeds.get("other_timeframe", True):
                for o in store.by_tf.get(5 if tf == 15 else 15, []):
                    if o.start < m.end and o.end > since:
                        lo_o = max(since, float(o.start))     # (2.4) never before it opens
                        # (42) every moment that only this market's book makes is marked: 2 in its first seconds, 3 after
                        # (a sweep on its own follows the market from its own look-up's answer, however late that is)
                        if o.start >= m.start and o.start + OTHER_UNSURE_S > lo_o:
                            sure_o = min(float(m.end), o.start + OTHER_UNSURE_S)
                            early2 += _book_times(store, o.slug, bkey, book_off, lo_o, sure_o, tkey, get=hz, sent=sent_lv)
                            late3 += _book_times(store, o.slug, bkey, book_off, sure_o, m.end, tkey, ev_tick, get=hz, sent=sent_lv)
                        else:
                            late3 += _book_times(store, o.slug, bkey, book_off, lo_o, m.end, tkey, ev_tick, get=hz, sent=sent_lv)
            if w + 1 < len(ms) and ms[w + 1].start == m.end:  # the next window's, which the bot follows from shortly before it opens:
                # the first pass with under a minute left looks the market up, and its answer subscribes to its book
                more += _book_times(store, ms[w + 1].slug, bkey, book_off, max(since, m.end - NEXT_BOOK_LEAD_S), m.end, tkey, ev_tick, get=hz,
                                    sent=sent_lv)
                early = _book_times(store, ms[w + 1].slug, bkey, book_off, max(since, m.end - NEXT_BOOK_EARLY_S), m.end - NEXT_BOOK_LEAD_S, tkey,
                                    get=hz, sent=sent_lv)
            if len(ev_new):                                   # (2.4) the feed's new_market messages wake it like any book message
                more.append(ev_new[(ev_new >= since) & (ev_new < m.end)])
        # this window's own two tokens wake it on every message: a book row, and a trade print (which has a moment of its own
        # when no book row came with it)
        own_rows = [sd[0][sd[4]] for sd in sides]             # (each side's rows that are messages)
        own_prints = [(np.asarray(getattr(sd0, tkey), dtype=np.float64) / 1e6 + book_off) if (sd0 is not None and sd0.n and len(sd0.tp)) else np.zeros(0)
                      for sd0 in ((z["u"], z["d"]) if z is not None else (None, None))]
        own = own_rows + [x for x in own_prints if len(x)]
        if z is not None and ev_tick:                         # (2.4) ... and on each side's tick_size_change message
            own = own + [_tick_time(sd0, bkey, book_off, m.start, m.end) for sd0 in (z["u"], z["d"]) if sd0.n]
        t_sure = moments(m, tt, ser["ora_all"], own, opts, more)
        t = moments(m, tt, ser["ora_all"], own, opts, more + early + early2 + late3) if any(len(x) for x in early + early2 + late3) else t_sure
        nb_mark = (~np.isin(t, t_sure)).astype(np.int8)       # moments only the next window's book makes, before the bot surely follows it
        if any(len(x) for x in late3):                        # (42) ... 3: only the other timeframe's market makes it, after its first seconds
            only3 = (nb_mark > 0) & np.isin(t, np.concatenate([x for x in late3 if len(x)]))
            for lst_ in (early, early2):
                if any(len(x) for x in lst_):
                    only3 &= ~np.isin(t, np.concatenate([x for x in lst_ if len(x)]))
            nb_mark[only3] = 3
        if any(len(x) for x in early2):                       # (2.4) ... 2: only the other timeframe's market makes it, in its first seconds
            only2 = (nb_mark > 0) & np.isin(t, np.concatenate([x for x in early2 if len(x)]))
            if any(len(x) for x in early):
                only2 &= ~np.isin(t, np.concatenate([x for x in early if len(x)]))
            nb_mark[only2] = 2
        # (2.4) what makes each moment: 1 a book message of this window's Up token, 2 of its Down token, 4 / 8 a trade print of
        # Up / Down, 32 (37) a message of another book the bot follows (the other timeframe's, the next window's), 16 anything
        # else (Binance, a settlement price, an event of the feed's). A moment with no 16 in it is one only the books make: it
        # wakes the bot's entry check only inside its long-shot look window (whole.py: each setting's own).
        # With the wallet's own orders in the book the bot is sent (reaction.footprint) a recorded row can be no message at
        # all, and the exact lane then leaves a moment out that nothing else makes (whole.py)
        if float(opts["step_ms"]) > 0 or float(opts["tick_gap_ms"]) > 0:
            src = np.full(len(t), 16, dtype=np.int8)          # (a grid of its own, or the last moment of a stretch: never left out)
        else:
            src = np.zeros(len(t), dtype=np.int8)
            for bit, arr in ((1, own_rows[0]), (2, own_rows[1]), (4, own_prints[0]), (8, own_prints[1])):
                if len(arr):
                    src |= (np.isin(t, arr[(arr >= since) & (arr < m.end)]) * bit).astype(np.int8)
            rest = []
            if opts["wake_binance"]:
                rest.append(tt[np.searchsorted(tt, m.start, side="left"):np.searchsorted(tt, m.end, side="left")])
            if opts["wake_oracle"]:
                rest.append(ser["ora_all"][np.searchsorted(ser["ora_all"], m.start, side="left"):np.searchsorted(ser["ora_all"], m.end, side="left")])
            others_ = [np.asarray(x, dtype=np.float64) for x in (list(more) + list(early) + list(early2) + list(late3)) if len(x)]
            if others_:
                src |= (np.isin(t, np.concatenate(others_)) * 32).astype(np.int8)
            if z is not None and ev_tick:
                rest += [_tick_time(sd0, bkey, book_off, m.start, m.end) for sd0 in (z["u"], z["d"]) if sd0.n]
            if rest:
                src |= (np.isin(t, np.concatenate(rest)) * 16).astype(np.int8)

        def as_of(sd, when, col):                             # the side's value as received by each of `when`
            if not len(sd[0]):
                return np.full(len(when), np.nan)
            i = np.searchsorted(sd[0], when, side="right") - 1
            return np.where(i >= 0, sd[col][np.clip(i, 0, None)], np.nan)

        def at(t, seen_lag, t_pass):                          # what the bot holds at moments t (its pass seen_lag old, last run at t_pass)
            bv = BinanceView(tt, tp, t)
            spot, back = bv.spot, bv.back
            b = np.clip(np.floor(t).astype(np.int64) - int(s0), 0, ser["n"])   # the bot's once-a-second pass before this moment
            # (2.4) its candles: the two lists as the last candle message that had reached its pass left them, and the bot's
            # own sums over them (botcandles.py; up to 2.3: running sums over the trades by their own times)
            kc = candles_at(ser, t - seen_lag)
            basis = ser["basis"][b]
            okb = np.isfinite(basis)
            adj = spot - np.where(okb, basis, 0.0)
            # the strike in force: the window's, or (2.2) the bot's own strike until Polymarket's average takes over
            den = strike[w] if not np.isfinite(ws["t2"]) else np.where(t >= ws["t2"] - 1e-9, ws["k2"], ws["k1"])
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log(np.where(adj > 0, adj, spot) / den)
                if hard and not okb.all():                    # (2.2) its basis is not ready: Binance's price against Binance's candle open
                    x = np.where(okb, x, np.log(spot / mopen[w]))
            return {"tsec": t - m.start, "x": x, "sig": kc["sig"], "spot": spot, "imp": back(float(opts["impulse_s"]), True),
                    "ask_u": as_of(sides[0], t, 1), "ask_d": as_of(sides[1], t, 1), "liq_u": as_of(sides[0], t_pass, 2),
                    "liq_d": as_of(sides[1], t_pass, 2), "rsi": kc["rsi"], "hag": kc["hag"], "har": kc["har"],
                    "mom": back(float(opts["momentum_s"])), "s1m": kc["s1m"],
                    "pa_u": as_of(sides[0], t_pass, 1), "pa_d": as_of(sides[1], t_pass, 1),     # 2.1: the asks its last pass saw
                    # 2.2: its ADX and its two other volatility models, off the same lists
                    "adx": kc["adx"], "spk": kc["spk"], "srv": kc["srv"], "drv": kc["drv"],
                    **{mom_name(sec_): back(sec_) for sec_ in moms}}
        # the pass before each moment (a moment at the very instant of a pass comes first: the pass takes its time)
        last_pass = (wake[w] + (np.ceil((t - wake[w]) / step - 1e-9) - 1.0) * step) if np.isfinite(wake[w]) else t
        c = at(t, float(opts["loop_lag_s"]), np.where(t > wake[w], last_pass, t) if np.isfinite(wake[w]) else t)
        c["lq_u"], c["lq_d"] = as_of(sides[0], t, 2), as_of(sides[1], t, 2)
        c["og"], c["oo"], c["oc"] = stream(t, float(m.end), kavg[w])
        if not plain_w:                                       # (2.2) before the bot has Polymarket's average there is no chance on its numbers
            late = t < ta_open[w]
            c["og"], c["oo"], c["oc"] = np.where(late, np.nan, c["og"]), np.where(late, np.nan, c["oo"]), np.where(late, 0.0, c["oc"])
        # 2.1: how old the bot's book of each token is at each moment: seconds since that token's last message of any kind
        # (a book row, a trade) reached it. The bot leaves a book alone that is older than ev.max_book_age_s.
        tm_all, tn_all = [], []
        for sd0 in ((z["u"], z["d"]) if z is not None else (None, None)):
            if sd0 is None or not sd0.n:
                tm_all.append(np.zeros(0))
                tn_all.append(np.zeros(0, dtype=bool))
                continue
            t_rows = np.asarray(getattr(sd0, bkey), dtype=np.float64) / 1e6 + book_off
            # (39) the book a (re)subscription brought over a connection with no path of its own: the far end's answer to the
            # subscription, taken up in the stretch that begins at that moment (the price stream's snapshot likewise: h_bn)
            dm_ = getattr(sd0, "dump", None)
            dm_ = (np.asarray(dm_, dtype=bool) if (dm_ is not None and not getattr(book_off, "conns", None)) else np.zeros(len(t_rows), dtype=bool))
            if sent_lv is not None:                           # (2.4: a row that changes nothing the bot keeps is no message)
                keep_r = _sent_rows(sd0, t_rows, book_off, tkey, sent_lv)
                t_rows, dm_ = t_rows[keep_r], dm_[keep_r]
            t_tr = np.asarray(getattr(sd0, tkey), dtype=np.float64) / 1e6 + book_off if len(sd0.tp) else np.zeros(0)
            t_cat, n_cat = np.concatenate([t_rows, t_tr]), np.concatenate([dm_, np.zeros(len(t_tr), dtype=bool)])
            o_cat = np.argsort(t_cat, kind="stable")
            tm_all.append(t_cat[o_cat])
            tn_all.append(n_cat[o_cat])

        def age(tm, when):
            if not len(tm):
                return np.full(len(when), np.inf)
            i = np.searchsorted(tm, when, side="right") - 1
            return np.where(i >= 0, when - tm[np.clip(i, 0, None)], np.inf)
        c["age_u"], c["age_d"] = age(tm_all[0], t), age(tm_all[1], t)
        for k in PER_CELL + tuple(mom_name(sec_) for sec_ in moms):
            cells[k].append(c[k])
        nbs.append(nb_mark.astype(np.int8))
        srcs.append(src)
        off.append(off[-1] + len(t))
        # --- the bot's own pass: at the window's first settlement price, then every loop_every_s
        tl = (wake[w] + np.arange(int(max(0.0, (m.end - wake[w]) / step)) + 1) * step) if np.isfinite(wake[w]) else np.zeros(0)
        tl = tl[(tl >= m.start) & (tl < m.end)]
        c = at(tl, 0.0, tl)
        c["bid_u"], c["bid_d"] = as_of(sides[0], tl, 3), as_of(sides[1], tl, 3)
        c["og"], c["oo"], c["oc"] = stream(tl, float(m.end), kavg[w])
        if not plain_w:
            late = tl < ta_open[w]
            c["og"], c["oo"], c["oc"] = np.where(late, np.nan, c["og"]), np.where(late, np.nan, c["oo"]), np.where(late, 0.0, c["oc"])
        for k in PER_LOOP + tuple("l_" + mom_name(sec_) for sec_ in moms):
            loops[k].append(c[k[2:]])
        loff.append(loff[-1] + len(tl))
        # 2.2: when this window's passes book the window before (the lane walks it pass by pass; these are for the screen)
        ps_all = np.sort(np.concatenate([bps[-1], tl - m.start]))
        if len(ps_all):
            sfb[w] = ps_all[0]
            # the window before: Polymarket's average for ITS start (the day's first window: looked up; else kept above), and
            # for its end, which is this window's start
            if w > 0 and ms[w - 1].end == m.start:
                t_prev = ta_open[w - 1]
            else:
                v_, t_ = twap_at(ser, float(m.start) - (float(m.end) - float(m.start)))
                t_prev = np.inf if v_ is None else t_
            ta = max(t_prev, ta_open[w]) - m.start
            i_ = int(np.searchsorted(ps_all, ta - 1e-9, side="left")) if np.isfinite(ta) else len(ps_all)
            if i_ < len(ps_all):
                sat[w] = ps_all[i_]
            if w > 0 and ms[w - 1].end == m.start:
                i_ = int(np.searchsorted(ps_all, sfb[w] + SETTLE_WAIT_S - 1e-6, side="left"))
                book_at[w - 1] = m.start + min(sat[w], ps_all[i_] if i_ < len(ps_all) else np.inf)
        tb = np.unique(np.concatenate([[float(m.start)]] + [sd[0][(sd[0] > m.start) & (sd[0] < m.end)] for sd in sides]))
        books["bt"].append(tb - m.start)
        books["b_au"].append(as_of(sides[0], tb, 1))
        books["b_ad"].append(as_of(sides[1], tb, 1))
        for k_, sd_ in enumerate(sides):                      # (40) rows at which the bot's book of a token shows no ask: no_ask below
            if len(sd_[0]):
                with np.errstate(invalid="ignore"):
                    a_ = books["b_au" if k_ == 0 else "b_ad"][-1]     # (41: NaN, or the 1.0 its client holds for an empty side)
                    no_ask[k_] += int(((tb >= sd_[0][0]) & (~(a_ > 0) | (a_ >= 1.0 - 1e-9))).sum())
        no_ask[2] += len(tb)
        books["b_bu"].append(as_of(sides[0], tb, 3))
        books["b_bd"].append(as_of(sides[1], tb, 3))
        boff.append(boff[-1] + len(tb))
        # --- 2.1: the same rows with sizes at the lowest asks, as received; and when each token's messages arrived
        for o, sd0, tm, tn in (("u", z["u"] if z is not None else None, tm_all[0], tn_all[0]),
                               ("d", z["d"] if z is not None else None, tm_all[1], tn_all[1])):
            if sd0 is None or not sd0.n:
                pa, sa = _levels(np.zeros((len(tb), 0)), np.zeros((len(tb), 0)), km)
                tm, tn = np.zeros(0), np.zeros(0, dtype=bool)
            else:
                t_rows = np.asarray(getattr(sd0, bkey), dtype=np.float64) / 1e6 + book_off
                i = np.searchsorted(t_rows, tb, side="right") - 1
                pa, sa = _levels(np.asarray(sd0.ap)[np.clip(i, 0, None)][:, :kept_lv(sd0)], np.asarray(sd0.as_)[np.clip(i, 0, None)][:, :kept_lv(sd0)], km)
                sa = heard_sizes(sa, np.asarray(sd0.as_).dtype == np.float64)
                pa[i < 0], sa[i < 0] = np.nan, 0.0
                in_ = (tm >= m.start - lead) & (tm < m.end)
                tm, tn = tm[in_] - m.start, tn[in_]
            seen["b_ap" + o].append(pa)
            seen["b_as" + o].append(sa)
            msgs["mt" + o].append(tm)
            msgs["mn" + o].append(tn)
            (muoff if o == "u" else mdoff).append((muoff if o == "u" else mdoff)[-1] + len(tm))
            # 2.1: when a BOOK message of this token reached the bot (a strategy's on_book is called then). As Polymarket
            # sends it (feeds.book_as "changes"): a recorded row goes out when it changes a price kept, and whole after a trade.
            if sd0 is None or not sd0.n:
                kt = np.zeros(0)
            else:
                kt = t_rows[_sent_rows(sd0, t_rows, book_off, tkey, int(feeds.get("book_levels", 0) or 0))]
                kt = kt[(kt >= m.start) & (kt < m.end)] - m.start
            msgs["kt" + o].append(kt)
            (kuoff if o == "u" else kdoff).append((kuoff if o == "u" else kdoff)[-1] + len(kt))
        # --- the exchange's own book, by its own clock: what an order of the bot's is matched against
        raw = [(z_raw[o] if (z_raw is not None and z_raw[o].n) else None) for o in ("u", "d")]
        ex = [(np.asarray(sd.bt_ex, dtype=np.float64) / 1e6 if sd is not None else np.zeros(0)) for sd in raw]
        tx = np.unique(np.concatenate([[float(m.start)]] + [e[(e > m.start) & (e < m.end + tail)] for e in ex]))
        depth["xt"].append(tx - m.start)
        for o, sd, e in (("u", raw[0], ex[0]), ("d", raw[1], ex[1])):
            if sd is None:
                pa, sa = _levels(np.zeros((len(tx), 0)), np.zeros((len(tx), 0)), ka)
                pb, sb = _levels(np.zeros((len(tx), 0)), np.zeros((len(tx), 0)), kb)
            else:
                i = np.searchsorted(e, tx, side="right") - 1          # the row in force at each of these moments
                ii = np.clip(i, 0, None)
                pa, sa = _levels(np.asarray(sd.ap)[ii], np.asarray(sd.as_)[ii], ka)
                pb, sb = (_levels(np.asarray(sd.bp)[ii], np.asarray(sd.bs)[ii], kb) if sd.levels
                          else _levels(np.zeros((len(tx), 0)), np.zeros((len(tx), 0)), kb))
                pa[i < 0], sa[i < 0], pb[i < 0], sb[i < 0] = np.nan, 0.0, np.nan, 0.0
            depth["x_ap" + o].append(pa)
            depth["x_as" + o].append(sa)
            depth["x_bp" + o].append(pb)
            depth["x_bs" + o].append(sb)
        xoff.append(xoff[-1] + len(tx))
        # --- the market's recorded trades, both books in one list by time (a stable order: Up's before Down's at one instant)
        parts = []
        for o, sd in (("u", raw[0]), ("d", raw[1])):
            if sd is None or not len(sd.tp):
                continue
            tq = np.asarray(sd.tt_ex, dtype=np.float64) / 1e6
            keep = (tq > m.start) & (tq <= m.end + qtail)
            t_got = np.asarray(getattr(sd, tkey), dtype=np.float64) / 1e6 + book_off
            if up_b is not None:                              # (2.4) a trade print sent while no book socket was up: never received
                t_got = np.where(heard_mask(up_b, np.asarray(getattr(sd, tkey), dtype=np.float64) / 1e6 + float(book_off), t_got), t_got, np.inf)
            parts.append((tq[keep] - m.start, np.asarray(sd.tp, dtype=np.float64)[keep], np.asarray(sd.ts, dtype=np.float64)[keep],
                          np.asarray(sd.td, dtype=np.int8)[keep], np.full(int(keep.sum()), o == "u"),
                          t_got[keep] - m.start,                                                                    # when the bot received it
                          (np.asarray(sd.tt_ex, dtype=np.int64) // 1000)[keep].astype(np.float64)))                # Polymarket's own stamp, ms
        if parts:
            cat = [np.concatenate([pt[i] for pt in parts]) for i in range(7)]
            order = np.argsort(cat[0], kind="stable")
            cat = [c[order] for c in cat]
        else:
            cat = [np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int8), np.zeros(0, dtype=bool),
                   np.zeros(0), np.zeros(0)]
        for k, c in zip(PER_TRADE, cat):
            trades[k].append(c)
        qoff.append(qoff[-1] + len(cat[0]))
    out = {"starts": np.array([m.start for m in ms], dtype=np.float64), "slugs": np.array([m.slug for m in ms]), "strike": strike,
           "close": close, "ready": ready, "wake": wake - np.array([m.start for m in ms], dtype=np.float64),
           "off": np.array(off, dtype=np.int64), "boff": np.array(boff, dtype=np.int64), "loff": np.array(loff, dtype=np.int64),
           "xoff": np.array(xoff, dtype=np.int64), "qoff": np.array(qoff, dtype=np.int64),
           "muoff": np.array(muoff, dtype=np.int64), "mdoff": np.array(mdoff, dtype=np.int64),
           "kuoff": np.array(kuoff, dtype=np.int64), "kdoff": np.array(kdoff, dtype=np.int64)}
    for k in ("mtu", "mtd", "ktu", "ktd"):
        out[k] = (np.concatenate(msgs[k]) if msgs[k] else np.zeros(0)).astype(np.float64)
    for k in ("mnu", "mnd"):                                  # (39) beside mtu / mtd: 1 for the book a (re)subscription brought at once
        out[k] = (np.concatenate(msgs[k]) if msgs[k] else np.zeros(0)).astype(np.int8)
    out["nb"] = (np.concatenate(nbs) if nbs else np.zeros(0)).astype(np.int8)
    for k_ in ("k1t", "k1v", "k5t", "k5v", "kbf", "mo5", "mo1", "k5r", "k5fi", "k5f"):     # (2.4) the bot's candle lists: when each changed and its numbers
        out[k_] = np.asarray(ser[k_], dtype=np.float64)              # after; its asks for a whole list; the opens its model_open reads
    # (2.4) Binance's price as the bot heard it (trades and quotes, the first copy of each): the exact lane reads the bot's
    # price, impulse and momentum off it at its own passes' moments
    keep_ = (tt >= float(day_start) - 900.0) & (tt <= float(day_start) + 86400.0 + 900.0)
    out["bn_t"], out["bn_p"] = np.asarray(tt[keep_], dtype=np.float64), np.asarray(tp[keep_], dtype=np.float64)
    out["src"] = (np.concatenate(srcs) if srcs else np.zeros(0)).astype(np.int8)
    for k, v in seen.items():
        out[k] = (np.concatenate(v) if v else np.zeros((0, km))).astype(np.float64)
    if km > 5:                                                # (2.4) maker_levels asks for "as many as": no wider than the deepest book of
        wide = 5                                              # the day (a sweep with the sizing kit's live order by the book asks for 50)
        for k in ("b_apu", "b_apd"):
            if out[k].ndim == 2 and len(out[k]):
                has = np.flatnonzero(np.isfinite(out[k]).any(axis=0))
                wide = max(wide, int(has[-1]) + 1 if len(has) else 0)
        for k in seen:
            if out[k].ndim == 2:
                out[k] = np.ascontiguousarray(out[k][:, :wide])
    if opts["jumps"]:                                         # Binance's trades by the exchange's own clock, for the busy wait
        b = store.binance(day_of(day_start))
        nxt = store.binance(day_of(day_start + 86400)) if store.has_day("binance", day_of(day_start + 86400)) else None
        tj = [np.asarray(x["t_ex"], dtype=np.float64) / 1e6 - day_start for x in (b, nxt) if x is not None]
        pj = [np.asarray(x["px"], dtype=np.float64) for x in (b, nxt) if x is not None]
        tj, pj = (np.concatenate(tj), np.concatenate(pj)) if tj else (np.zeros(0), np.zeros(0))
        keep = tj < 86400.0 + 600.0                           # (a window that ends at midnight is matched a little after it)
        out["jt"], out["jp"] = tj[keep], pj[keep]
    # the bot's own booking of each window: on Polymarket's two averages when it has both, else (2.2: the settlement
    # fallback) on the price it holds just past the end against its strike; -1: it has no strike, the window is not traded
    pair = np.isfinite(close) & np.isfinite(kavg)
    out["win_bot"] = np.where(pair, (close >= kavg).astype(np.int8),
                              np.where(np.isfinite(strike) & np.isfinite(pclose), (pclose >= strike).astype(np.int8), -1)).astype(np.int8)
    out.update(k1=k1, kt2=kt2, own=own_k, kavg=kavg, ta_open=ta_open, ta_close=ta_close, pclose=pclose, mopen=mopen,
               sat=sat, sfb=sfb, book_at=book_at, tick_u=tick_u, tick_d=tick_d,
               bp=(np.concatenate(bps) if bps else np.zeros(0)).astype(np.float64), bpoff=np.array(bpoff, dtype=np.int64))
    Hh, lo_t, hi_t = ser["H"], float(day_start) - 900.0, float(day_start) + 86400.0 + 1800.0
    kb_, kr_ = (Hh["b_a"] >= lo_t) & (Hh["b_a"] <= hi_t), (Hh["r_a"] >= lo_t) & (Hh["r_a"] <= hi_t)
    out.update(h_ba=Hh["b_a"][kb_], h_bp=Hh["b_p"][kb_], h_ra=Hh["r_a"][kr_], h_rp=Hh["r_p"][kr_],     # the prices as the bot received them
               h_bs=Hh["b_s"][kb_], h_rs=Hh["r_s"][kr_],                                               # ... and each one's own stamp
               h_bv=Hh["b_v"][kb_])        # (36) ... and the 60-second average each of the price stream's came with (a window's price to
                                           # beat before the day's first window: what the bot's passes of its warm-up hand the sizing kit)
    kc_ = (Hh["c_a"] >= lo_t) & (Hh["c_a"] <= hi_t)           # (2.4) ... and the chain's answers as its chain socket gave them
    out.update(h_ca=Hh["c_a"][kc_], h_cp=Hh["c_p"][kc_])
    # (39) which of them the far end gave in answer to something the bot sent, in the very turn it got it (a subscription's
    # snapshot of the price stream, a chain call's answer; a connection with no path of its own): the bot takes those up in
    # the stretch of work that begins at that moment, where a message waits for the bot's work to be over (whole.py _price_of)
    out.update(h_bn=np.asarray(Hh["b_n"], dtype=bool)[kb_].astype(np.int8), h_cn=np.asarray(Hh["c_n"], dtype=bool)[kc_].astype(np.int8))
    # (39) the stretches the bot's book socket was open and served ([[from, to], ...] unix; none: all through): a market it
    # starts to follow while the socket is down has no book on it until the socket is back, and the bot asks Polymarket's
    # REST for that market's prices and books at every pass until then (main.py fetch_snapshot_for_market; whole.py _has_book)
    out["hbk"] = np.asarray(up_b if up_b is not None else np.zeros((0, 2)), dtype=np.float64).reshape(-1, 2)
    # (41) the OTHER timeframe's markets (the bot's pass prices them too): the stretches in which its client holds no best ask
    # of a token (kind 1: the pass asks Polymarket for that token's price) or no level of it at all (kind 2: for its book
    # too): rows [from, to, token (0 Up, 1 Down), kind, the market's start], unix seconds as the bot hears its book
    ona = []
    if feeds.get("other_timeframe", True):
        for o in store.by_tf.get(5 if tf == 15 else 15, []):
            if o.end <= day_start - WARM_S or o.start >= day_start + 86400.0 + 300.0:
                continue
            zo = hz(o.slug)
            for k_, side in enumerate((zo["u"], zo["d"]) if zo is not None else ()):
                if side is None or not side.n:
                    continue
                tb_ = np.asarray(getattr(side, bkey), dtype=np.float64) / 1e6 + book_off
                sent_o = None if sent_lv is None else _sent_rows(side, tb_, book_off, tkey, sent_lv)
                a_ = held_asks(side, tb_, book_off, tkey, sent_o, bool(opts.get("top_feed", True)))
                with np.errstate(invalid="ignore"):
                    none_ = ~(a_ > 0)
                    b0_ = np.asarray(side.bp[:, 0], dtype=np.float64) if side.levels else np.full(len(tb_), np.nan)
                    bare_ = ~((a_ > 0) & (a_ < 1.0 - 1e-9)) & ~((b0_ > 0) & (np.asarray(side.bs[:, 0], dtype=np.float64) > 0) if side.levels
                                                               else np.zeros(len(tb_), dtype=bool))
                for kind_, m_ in ((1.0, none_), (2.0, bare_)):
                    if not m_.any():
                        continue
                    edge = np.diff(np.r_[False, m_, False].astype(np.int8))
                    for i0_, i1_ in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
                        ona.append((float(tb_[i0_]), float(tb_[i1_]) if i1_ < len(tb_) else float(o.end) + 60.0, float(k_), kind_, float(o.start)))
    out["ona"] = np.asarray(sorted(ona), dtype=np.float64).reshape(-1, 5)
    if hard:                                                  # per second from the day's start: is the bot's basis ready
        i0_ = int(day_start - s0)
        out["bready"] = np.isfinite(ser["basis"][i0_:i0_ + 86400 + 301]).astype(np.int8)
    out["win_mkt"] = np.array([1 if m.winner == "UP" else 0 if m.winner == "DOWN" else -1 for m in ms], dtype=np.int8)
    for k, v in list(cells.items()) + list(books.items()) + list(loops.items()):
        v = np.concatenate(v) if v else np.zeros(0)
        out[k] = v.astype(np.float64 if k in ("tsec", "bt", "l_tsec") else np.int8 if k in ("hag", "har", "l_hag", "l_har") else np.float32)
    for k, v in depth.items():
        width = 1 if k == "xt" else (ka if k[2] == "a" else kb)
        v = np.concatenate(v) if v else (np.zeros(0) if k == "xt" else np.zeros((0, width)))
        out[k] = v.astype(np.float64)                         # the exchange's book: the recorded numbers themselves
    for k, kind in zip(PER_TRADE, (np.float64, np.float64, np.float64, np.int8, bool, np.float64, np.float64)):
        out[k] = (np.concatenate(trades[k]) if trades[k] else np.zeros(0)).astype(kind)
    kbf_ = np.asarray(ser["kbf"], dtype=np.float64)          # (2.4) the bot's asks for a whole candle list while the day's windows ran
    n_bf = int(((kbf_ >= float(ms[0].start) - 10.0) & (kbf_ <= float(ms[-1].end) + 5.0)).sum())
    out["meta"] = np.array(json.dumps({"tf": tf, "opts": opts, "version": VERSION, "cells": int(off[-1]), "book_rows": int(boff[-1]),
                                       "kline_backfills": n_bf,
                                       # (40) rows at which a token's book, as the bot holds it, has NO ask (Up, Down; all rows).
                                       # The bot then asks /price for that token at every pass and takes the answer for its ask
                                       # (main.py fetch_snapshot_for_market); the lanes give such a pass no ask for it
                                       "no_ask": [int(x) for x in no_ask],
                                       "depth_rows": int(xoff[-1]), "trade_rows": int(qoff[-1]),
                                       "feeds": {kk: feeds.get(kk) for kk in ("binance_ms", "book_ms", "oracle_ms", "use_receive_time", "binance_quotes")},
                                       "hear": HR.canon(feeds.get("hear")), "paths": paths_canon(feeds.get("paths")),
                                       "exact_sizes": bool(exact_all),
                                       "no_strike": int(np.sum(~np.isfinite(strike))), "own_strike": int(np.sum(own_k)),
                                       "no_pair": int(np.sum(~(np.isfinite(close) & np.isfinite(kavg))))}))
    return out


def from_tables(t, tf=15):
    """A day in this layout from your own tables: every array of PER_CELL as [windows, moments] (each window the same
    number of moments), plus per window `starts`, and when you have them `slugs`, `ready`, `win_bot`, `win_mkt`. The
    asks at each moment stand in for the book's changes. For trying the decision on numbers of your own."""
    W, T = np.asarray(t["x"]).shape
    t = dict(t)
    for k, v in (("mom", t.get("imp")), ("s1m", np.asarray(t["sig"]) * math.sqrt(60.0)), ("og", np.full((W, T), np.nan)),
                 ("oo", np.full((W, T), np.nan)), ("oc", np.zeros((W, T))), ("lq_u", t.get("liq_u")), ("lq_d", t.get("liq_d")),
                 ("age_u", np.zeros((W, T))), ("age_d", np.zeros((W, T))), ("pa_u", t.get("ask_u")), ("pa_d", t.get("ask_d")),
                 ("adx", np.full((W, T), np.nan)), ("spk", t.get("sig")), ("srv", t.get("sig")), ("drv", np.zeros((W, T)))):
        t.setdefault(k, v)                                    # the names the rest of the bot reads: stand-ins when you have none
    out = {k: np.asarray(t[k]).reshape(-1) for k in PER_CELL}
    starts = np.asarray(t["starts"], dtype=np.float64)
    won = np.asarray(t.get("win_bot", np.zeros(W)), dtype=np.int8)
    out.update(starts=starts, slugs=np.asarray(t.get("slugs", [f"w{i}" for i in range(W)])), ready=np.asarray(t.get("ready", np.zeros(W)), dtype=np.float64),
               win_bot=won, win_mkt=np.asarray(t.get("win_mkt", won), dtype=np.int8), strike=np.asarray(t.get("strike", np.full(W, np.nan))),
               close=np.asarray(t.get("close", np.full(W, np.nan))), off=np.arange(W + 1, dtype=np.int64) * T, boff=np.arange(W + 1, dtype=np.int64) * T,
               bt=out["tsec"], b_au=out["ask_u"], b_ad=out["ask_d"], meta={"tf": tf, "opts": dict(DEFAULTS), "version": VERSION, "cells": W * T})
    bid = lambda k: np.asarray(t[k]).reshape(-1) if k in t else np.full(W * T, np.nan)
    out.update(b_bu=bid("bid_u"), b_bd=bid("bid_d"), wake=np.asarray(t.get("wake", np.zeros(W)), dtype=np.float64))
    # the bot's own pass: the last moment at or before each whole second, standing in for it
    sec = np.arange(int(tf * 60), dtype=np.float64)
    ts = np.asarray(t["tsec"], dtype=np.float64)
    idx = np.stack([np.clip(np.searchsorted(ts[w], sec, side="right") - 1, 0, T - 1) for w in range(W)])
    for k in PER_LOOP:
        src = k[2:]
        v = np.asarray(t[src]) if src in t else np.full((W, T), np.nan)
        out[k] = np.take_along_axis(v, idx, axis=1).reshape(-1) if src != "tsec" else np.tile(sec, W)
    out["loff"] = np.arange(W + 1, dtype=np.int64) * len(sec)
    # the exchange's book: one price a side at each moment (the ask with the top-5 shares behind it, the bid with any size)
    col = lambda a: np.asarray(a, dtype=np.float64).reshape(-1, 1)
    out.update(xt=out["tsec"], xoff=np.arange(W + 1, dtype=np.int64) * T, x_apu=col(out["ask_u"]), x_apd=col(out["ask_d"]),
               x_asu=col(out["lq_u"]), x_asd=col(out["lq_d"]), x_bpu=col(out["b_bu"]), x_bpd=col(out["b_bd"]),
               x_bsu=col(np.where(np.isfinite(out["b_bu"]), 1e9, 0.0)), x_bsd=col(np.where(np.isfinite(out["b_bd"]), 1e9, 0.0)))
    out.update(qt=np.zeros(0), qp=np.zeros(0), qs=np.zeros(0), qd=np.zeros(0, dtype=np.int8),
               qu=np.zeros(0, dtype=bool), qr=np.zeros(0), qm=np.zeros(0), qoff=np.zeros(W + 1, dtype=np.int64))    # no recorded trades
    # 2.1: every moment counts as a message of both tokens (their books are never old); the asks as received: one price a side
    out.update(mtu=out["tsec"], mtd=out["tsec"], muoff=np.arange(W + 1, dtype=np.int64) * T, mdoff=np.arange(W + 1, dtype=np.int64) * T,
               b_apu=col(out["ask_u"]), b_apd=col(out["ask_d"]), b_asu=col(out["lq_u"]), b_asd=col(out["lq_d"]))
    return out


def select(f, keep):
    """A loaded day with only the windows where keep is true."""
    keep = np.asarray(keep, dtype=bool)
    if keep.all():
        return f
    n, nb, nl = np.diff(f["off"]), np.diff(f["boff"]), np.diff(f["loff"])
    in_cell, in_book, in_loop = np.repeat(keep, n), np.repeat(keep, nb), np.repeat(keep, nl)
    out = dict(f)
    out["all_starts"] = f.get("all_starts", f["starts"])    # every window the recording has that day (whole.py: is there a market after the last one walked)
    for k in PER_WINDOW + tuple(k for k in PER_WINDOW2 if k in f):
        out[k] = f[k][keep]
    if "bpoff" in f:
        nbp = np.diff(f["bpoff"])
        out["bp"] = f["bp"][np.repeat(keep, nbp)]
        out["bpoff"] = np.r_[0, np.cumsum(nbp[keep])].astype(np.int64)
    for k in PER_CELL + tuple(k for k in f if k.startswith("mom_")):
        out[k] = f[k][in_cell]
    if "nb" in f:
        out["nb"] = f["nb"][in_cell]
    if "src" in f:
        out["src"] = f["src"][in_cell]
    for k in PER_BOOK + tuple(k for k in PER_SEEN if k in f):
        out[k] = f[k][in_book]
    for k, o in (("mnu", "muoff"), ("mnd", "mdoff")):
        if k in f and o in f:
            out[k] = f[k][np.repeat(keep, np.diff(f[o]))]
    for k, o in (("mtu", "muoff"), ("mtd", "mdoff"), ("ktu", "kuoff"), ("ktd", "kdoff")):
        if o in f:
            nm = np.diff(f[o])
            out[k] = f[k][np.repeat(keep, nm)]
            out[o] = np.r_[0, np.cumsum(nm[keep])].astype(np.int64)
    for k in PER_LOOP + tuple(k for k in f if k.startswith("l_mom_")):
        out[k] = f[k][in_loop]
    out["off"] = np.r_[0, np.cumsum(n[keep])].astype(np.int64)
    out["boff"] = np.r_[0, np.cumsum(nb[keep])].astype(np.int64)
    out["loff"] = np.r_[0, np.cumsum(nl[keep])].astype(np.int64)
    if "xoff" in f:
        nx = np.diff(f["xoff"])
        in_x = np.repeat(keep, nx)
        for k in PER_DEPTH:
            out[k] = f[k][in_x]
        out["xoff"] = np.r_[0, np.cumsum(nx[keep])].astype(np.int64)
    if "qoff" in f:
        nq = np.diff(f["qoff"])
        in_q = np.repeat(keep, nq)
        for k in PER_TRADE:
            out[k] = f[k][in_q]
        out["qoff"] = np.r_[0, np.cumsum(nq[keep])].astype(np.int64)
    return out


def folder(data, tf, opts, feeds):
    opts = dict(DEFAULTS, **(opts or {}))
    tag = f"{tf}m_" + (f"{int(opts['step_ms'])}ms" if float(opts["step_ms"]) > 0 else "moments")
    # (the three options that say which connections the bot keeps act through feeds["paths"] alone: exact.paths_for)
    # ... and the two that say it has a chain socket act through feeds["chain"] alone
    extra = {k: opts[k] for k in DEFAULTS if k not in ("step_ms", "two_binance", "two_books", "binance_first", "chain_socket", "chain_logs")
             and opts[k] != DEFAULTS[k]}
    if feeds.get("chain"):                              # 2.4: built with what the bot's chain socket gave it
        extra["chain"] = {k: v for k, v in sorted(feeds["chain"].items())}
    extra.update({k: feeds.get(k) for k in ("binance_ms", "book_ms", "oracle_ms") if feeds.get(k)})
    if not feeds.get("binance_quotes", True):
        extra["binance_quotes"] = False
    if not feeds.get("use_receive_time", True):
        extra["use_receive_time"] = False
    if HR.canon(feeds.get("hear")):                     # 2.2: built under what the bot heard of the price sockets (hearing.py)
        extra["hear"] = HR.canon(feeds.get("hear"))
    if paths_canon(feeds.get("paths")):                 # 2.4: built with each connection on its own path (paths.py)
        extra["paths"] = paths_canon(feeds.get("paths"))
    if float(feeds.get("kline_phase_ms", 0.0) or 0.0):  # 2.4: the candle pushes sit this far after the clock's multiples
        extra["kline_phase_ms"] = float(feeds["kline_phase_ms"])
    for k_ in ("kline_close_ms", "kline_close_on", "kline_run_from", "rest_s", "kline_seed_at", "kline_open_s"):   # 2.4: the rest of what shapes the bot's
        if feeds.get(k_):                                                                            # candle lists
            extra[k_] = feeds[k_]
    if rest_canon(feeds.get("rest")) is not None:
        extra["rest"] = rest_canon(feeds.get("rest"))
    if abs(float(feeds.get("twap_window_s", TWAP_S) or TWAP_S) - TWAP_S) > 1e-9:     # 2.4: the price stream's average, over another stretch
        extra["twap_window_s"] = float(feeds["twap_window_s"])
    if feeds.get("jitter") and float(feeds["jitter"][0]) > 0:                        # 2.4: feeds.jitter_ms, thrown as the simulator throws it
        extra["jitter"] = [float(feeds["jitter"][0]), int(feeds["jitter"][1])]
    if float(feeds.get("kline_every_s", opts["kline_every_s"]) or 2.0) != float(opts["kline_every_s"]):
        extra["kline_every_feed"] = float(feeds["kline_every_s"])
    if not feeds.get("tick_events", True):              # 2.4: the feed's other events that wake the bot
        extra["tick_events"] = False
    if float(feeds.get("new_market_s", -1.0) or 0.0) != -1.0:
        extra["new_market_s"] = float(feeds.get("new_market_s", -1.0) or 0.0)
    from fetch_data import one_book_of
    if one_book_of(feeds):                              # 2.2: each market's two recordings read as one book (store.one_book)
        extra["one_book"] = True
    if int(feeds.get("book_levels", 0) or 0) > 0:       # 2.4: the feed's own shape: which rows are messages at all
        extra["book_levels"] = int(feeds["book_levels"])
    if str(feeds.get("book_as", "changes")) == "books":
        extra["book_as"] = "books"
    if float(feeds.get("book_coalesce_ms", 0.0) or 0.0) > 0:
        extra["book_coalesce_ms"] = float(feeds["book_coalesce_ms"])
    if extra:
        import hashlib
        tag += "_" + hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()[:8]
    return os.path.join(data, "features", tag)


def _save_day(path, arrays):
    """An .npz with light compression (level 1): much quicker to write than savez_compressed, np.load reads it the same."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for name, arr in arrays.items():
            with z.open(name + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)


def _one(args):
    data, tf, day_start, feeds, opts, out = args
    from fetch_data import Store, one_book_of
    path = os.path.join(out, day_of(day_start) + ".npz")
    try:
        f = build_day(Store(data, one_book=one_book_of(feeds)), tf, day_start, feeds, opts)
        if f is None:
            return day_of(day_start), (0, 0), None
        os.makedirs(out, exist_ok=True)
        _save_day(path + ".tmp.npz", f)
        os.replace(path + ".tmp.npz", path)
        return day_of(day_start), (len(f["starts"]), int(f["off"][-1])), None
    except Exception as e:
        return day_of(day_start), (0, 0), f"{type(e).__name__}: {e}"


def _made(path):
    """True when the day's file is there and this version of the module made it."""
    if not os.path.exists(path):
        return False
    try:
        return json.loads(str(np.load(path, allow_pickle=False)["meta"])).get("version") == VERSION
    except Exception:
        return False


def rest_canon(rest):
    """feeds["rest"] ([ms, sd_ms, seed]: what a REST read takes, botcandles.read_fn) in one spelling; None: the layout's own
    40 ms. Without a spread the seed says nothing and is left out."""
    if rest is None:
        return None
    ms, sd = float(rest[0]), float(rest[1])
    if sd <= 0:
        return None if abs(ms - 40.0) < 1e-9 else [ms, 0.0, 0]
    return [ms, sd, int(rest[2])]


def day_feeds(feeds, d0):
    """The feed settings one day's layout is built under: those that touch it. feeds["hear"] (the stretches the bot's
    sockets were up) only when a stretch falls in the day or its warm-up; feeds["kline_seed_at"] (when the bot started)
    only when that is inside the day's candle warm-up (earlier: the bot has had its lists all along); feeds["rest"] (a
    REST read's own time) is left out here: build() puts it back for a day in which the bot asked Binance for a whole
    candle list again, the one thing it changes."""
    hear = HR.canon(feeds.get("hear"))
    fd = {k: v for k, v in feeds.items() if k not in ("hear", "kline_seed_at", "kline_open_s", "rest")}
    if hear and HR.cut(hear, d0 - CANDLE_WARM_S - 120.0, d0 + 86400.0 + 300.0 + 120.0) is not None:
        fd["hear"] = hear
    seed_at = feeds.get("kline_seed_at")
    if seed_at is not None and float(seed_at) > d0 - CANDLE_WARM_S - 60.0 and float(seed_at) < d0 + 86400.0 + 300.0:
        fd["kline_seed_at"] = float(seed_at)
        if feeds.get("kline_open_s") is not None and abs(float(feeds["kline_open_s"]) - KLINE_OPEN_S) > 1e-9:
            fd["kline_open_s"] = float(feeds["kline_open_s"])
    return fd


def no_ask_rows(folder_, days):
    """(2.4) Over these days of a layout: [book rows at which Up's book shows no ask, Down's, all book rows] (each day's
    meta no_ask). A count of what the lanes do not follow: at such a row your bot asks Polymarket's /price."""
    out = [0, 0, 0]
    for day in days:
        try:
            na = json.loads(str(np.load(os.path.join(folder_, day + ".npz"), allow_pickle=False)["meta"])).get("no_ask") or [0, 0, 0]
        except Exception:
            continue
        out = [a + int(b) for a, b in zip(out, na)]
    return out


def _backfills(path):
    try:
        return int(json.loads(str(np.load(path, allow_pickle=False)["meta"])).get("kline_backfills", 0))
    except Exception:
        return 0


def _fit_workers(want):
    """No more workers than free memory holds (POB_GB_PER_WORKER, 6 GB unless set)."""
    try:
        if os.name == "nt":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
                    "total", "avail", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")]
            m = _Mem(length=ctypes.sizeof(_Mem))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return max(1, want)
            free_gb = m.avail / 2 ** 30
        else:
            with open("/proc/meminfo") as fh:
                free_gb = next(int(x.split()[1]) for x in fh if x.startswith("MemAvailable")) / 1048576.0
    except (OSError, StopIteration, AttributeError):
        return max(1, want)
    return max(1, min(want, int(free_gb // float(os.environ.get("POB_GB_PER_WORKER", "6")))))


def build(data, tf, t_from, t_to, feeds, opts=None, workers=1, again=False, say=print, progress_cb=None):
    """Features for every day that has a window in [t_from, t_to). Days already made are kept. Returns the folder.
    A day is built under the feed settings that touch it (day_feeds), in the folder those name, and linked into the
    folder of the whole set: a day no outage touches is the plain layout's day; a day the bot's start is long before is
    the day of a bot that has run all along; a day without a REST read of a candle list does not depend on what a
    read takes (or on the seed its spread is drawn from)."""
    import threading
    import time as _time

    out = folder(data, tf, opts, feeds)
    full = dict(DEFAULTS, **(opts or {}))
    rest = rest_canon(feeds.get("rest"))

    def _say(msg):
        say(msg)
        if hasattr(_sys_ff.stdout, "flush"):
            try:
                _sys_ff.stdout.flush()
            except Exception:
                pass

    failed = []

    def run(jobs, phase="features"):
        if not jobs:
            return
        total_j = len(jobs)
        t0 = _time.monotonic()
        done_j = [0]
        stop_hb = threading.Event()

        def _hb():
            while not stop_hb.wait(15.0):
                el = _time.monotonic() - t0
                msg = f"  [{phase}] Still building... {done_j[0]}/{total_j} done ({el:.0f}s elapsed)"
                _say(msg)
                if progress_cb is not None:
                    try:
                        progress_cb(done_j[0], total_j, msg)
                    except Exception:
                        pass

        hb_thread = threading.Thread(target=_hb, daemon=True)
        hb_thread.start()
        try:
            if total_j >= 1:
                import multiprocessing as mp
                from concurrent.futures import ProcessPoolExecutor, as_completed
                from concurrent.futures.process import BrokenProcessPool
                n_work = _fit_workers(min(workers, total_j))
                _say(f"  [{phase}] Starting {total_j} jobs (workers={n_work}, asked for {workers}) ...")
                # one process per day, so each day's memory is given back; a killed process raises instead of hanging
                with ProcessPoolExecutor(n_work, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
                    for fut in as_completed([pool.submit(_one, j) for j in jobs]):
                        try:
                            day, n, err = fut.result()
                        except BrokenProcessPool:
                            raise RuntimeError(
                                f"A feature-building process was killed after {done_j[0]}/{total_j} days, most likely out of "
                                "memory. Finished days are saved. Run again with fewer workers or a higher POB_GB_PER_WORKER.")
                        if err:
                            failed.append(f"{day}: {err}")
                        done_j[0] += 1
                        el = _time.monotonic() - t0
                        msg = (
                            f"  [{phase} {done_j[0]}/{total_j}] {day}: "
                            + (f"{n[0]} windows, {n[1]:,} moments" if not err else f"FAILED ({err})")
                            + f" ({el:.1f}s)"
                        )
                        _say(msg)
                        if progress_cb is not None:
                            try:
                                progress_cb(done_j[0], total_j, msg)
                            except Exception:
                                pass
        finally:
            stop_hb.set()
            hb_thread.join(timeout=1.0)

    plan, jobs = [], []
    d0 = int(t_from // 86400) * 86400
    while d0 < t_to:
        name = day_of(d0) + ".npz"
        fd = day_feeds(feeds, d0)
        o1 = folder(data, tf, opts, fd)
        if again or not _made(os.path.join(o1, name)):
            jobs.append((data, tf, d0, fd, full, o1))
        plan.append((d0, name, fd, o1))
        d0 += 86400
    cached_n = len(plan) - len(jobs)
    _say(f"  [features] Plan: {len(plan)} days total ({cached_n} cached, {len(jobs)} to build)")
    run(jobs, phase="features")
    jobs, links = [], []
    for d0, name, fd, o1 in plan:                         # a day with a REST read of a candle list: under the read's own time
        final = o1
        if rest is not None and _backfills(os.path.join(o1, name)) > 0:
            fd2 = dict(fd, rest=rest)
            final = folder(data, tf, opts, fd2)
            if again or not _made(os.path.join(final, name)):
                jobs.append((data, tf, d0, fd2, full, final))
        if os.path.abspath(final) != os.path.abspath(out):
            links.append((name, final))
    if jobs:
        _say(f"  [features] Building {len(jobs)} backfill-adjusted day(s) ...")
        run(jobs, phase="features-rest")
    for name, final in links:
        src, dst = os.path.abspath(os.path.join(final, name)), os.path.join(out, name)
        if os.path.exists(src):
            os.makedirs(out, exist_ok=True)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
    if failed:
        raise RuntimeError("Feature build failed for " + str(len(failed)) + " day(s): " + "; ".join(failed[:5]))
    return out


def load_day(folder_, day):
    p = os.path.join(folder_, day + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    f = {k: z[k] for k in z.files}
    f["meta"] = json.loads(str(f["meta"]))
    f["folder"] = os.path.abspath(folder_)              # where it was read from: <prepared data>/features/<name> (live.py reads the
                                                        # recording's full book from <prepared data>/pm when an order goes past the levels kept here)
    if f["meta"].get("version") != VERSION:
        raise RuntimeError(f"{p} was made by another version of features.py: make it again (gpu_sweep.py --again)")
    for k in PRICES:                                    # prices are kept as 4-byte numbers on disk; here they are whole ticks again, so
        if k in f:                                      # an ask of 0.30 is at a 0.30 limit, as it is for the bot (0.30 kept in 4 bytes reads 0.30000001)
            f[k] = np.round(f[k].astype(np.float64), 4)
    return f


def parse_opts(pairs):
    """['wake_book=true', 'tick_gap_ms=5'] -> {name: value}, each checked against DEFAULTS."""
    out = {}
    for text in pairs or []:
        k, _, v = text.partition("=")
        k, v = k.strip(), v.strip()
        if k not in DEFAULTS:
            raise ValueError(f"--feature {k}: no such option (there are: {', '.join(DEFAULTS)})")
        d = DEFAULTS[k]
        out[k] = (v.lower() in ("1", "true", "yes", "on")) if isinstance(d, bool) else v if isinstance(d, str) else type(d)(float(v))
    return out


def against_decisions(path, folder_, tf, bars=6, where="evaluate_entry", model="usual", drift=None, cells=None):
    """A run's decisions.csv (the simulator's record.decisions_csv: what the bot's decision was handed at every look)
    against this layout's cells: each look at an entry is paired with the cell at or just before it, and each input is
    compared. Returns shares between 0 and 1 and a few gaps; `worst` lists the look with the largest gap in the chance.
    2.2: where: "evaluate_entry" (the event-driven check, against the event cells) or "update_loop" (the once-a-second
    pass's own decision, against the pass cells). model: the volatility model the run's bot had on: "usual", "parkinson"
    (the cells' spk) or "regime" (srv). drift: is the regime model's drift in the chance (None: as the 17 Dec bot has it:
    in the pass's, not in the event-driven check's). The bot's ADX (the record's adx column) is compared where it has one.
    cells: "event" pairs the pass's looks with the event cells too (the layout's own pass cells stand a whole second apart
    from the window's first price; the bot's passes drift off that grid, and the event cells are a tenth of a second apart)."""
    import csv
    names = ("time", "chance_up", "ask_up", "ask_down", "seconds_left", "rsi", "exhausted_green", "exhausted_red", "impulse", "spot", "sigma", "adx")
    cols = {k: [] for k in names}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["where"] != where or r.get("seconds_left") in ("", "None", None):
                continue                               # (the pass also decides for the other timeframe's page: that call names no time left)
            for k in names:
                cols[k].append(float(r[k]) if r.get(k) not in ("", "None", None) else np.nan)
    a = {k: np.array(v, dtype=np.float64) for k, v in cols.items()}
    n, w = len(a["time"]), tf * 60.0
    out = {"looks": n, "where": where, "model": model}
    if not n:
        return out
    start = np.floor(a["time"] / w) * w
    pre = "l_" if (where == "update_loop" and cells != "event") else ""
    off = "loff" if pre else "off"
    sig_name = {"usual": "sig", "parkinson": "spk", "regime": "srv"}[model]
    keys = ("tsec", "x", "sig", "spot", "imp", "ask_u", "ask_d", "rsi", "hag", "har", "adx", "drv", "spk", "srv")
    cell = {k: np.full(n, np.nan) for k in keys}
    for day in sorted({day_of(float(v)) for v in np.unique(start)}):
        f = load_day(folder_, day)
        if f is None:
            continue
        for wi, ws in enumerate(f["starts"]):
            m = np.flatnonzero(start == ws)
            lo, hi = int(f[off][wi]), int(f[off][wi + 1])
            if not len(m) or hi <= lo:
                continue
            i = np.searchsorted(f[pre + "tsec"][lo:hi], a["time"][m] - ws + 1e-7, side="right") - 1
            for k in keys:
                cell[k][m[i >= 0]] = f[pre + k][lo:hi][i[i >= 0]]
    have = np.isfinite(cell["tsec"]) & np.isfinite(cell["x"]) & np.isfinite(a["chance_up"])
    out["with_a_cell"] = float(have.mean())
    if not have.any():
        return out
    c = {k: v[have] for k, v in cell.items()}
    b = {k: v[have] for k, v in a.items()}
    left = np.maximum(w - c["tsec"], 0.5)
    sig = c[sig_name]
    use_drift = (where == "update_loop") if drift is None else bool(drift)
    erfc = np.vectorize(math.erfc)

    def chance(with_drift):
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where((c["drv"] != 0.0) & with_drift & (model == "regime"), (c["drv"] - 0.5 * sig * sig) * left, 0.0)
            return 0.5 * erfc(-((c["x"] + mu) / (sig * np.sqrt(left))) / math.sqrt(2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = chance(use_drift)
        sig_gap = np.abs(sig / b["sigma"] - 1.0)
    share = lambda ok: float(np.mean(ok))
    gap = np.abs(p - b["chance_up"])
    out.update(
        cell_within_1ms=share(np.abs(b["time"] - start[have] - c["tsec"]) <= 0.001),
        spot_same=share(np.abs(c["spot"] - b["spot"]) <= 0.006),
        asks_same=share((np.abs(c["ask_u"] - b["ask_up"]) <= 0.0005) & (np.abs(c["ask_d"] - b["ask_down"]) <= 0.0005)),
        impulse_same=share(np.abs(c["imp"] - b["impulse"]) <= 0.011),
        seconds_left_same=share(np.abs((w - c["tsec"]) - b["seconds_left"]) <= 0.002),
        sigma_within_1pct=share(sig_gap <= 0.01), sigma_gap_median=float(np.nanmedian(sig_gap)),
        rsi_within_1=share(~(np.abs(c["rsi"] - b["rsi"]) > 1.0)),
        exhausted_same=share(((c["hag"] >= bars) == (b["exhausted_green"] > 0)) & ((c["har"] >= bars) == (b["exhausted_red"] > 0))),
        chance_within_half_point=share(gap <= 0.005), chance_within_2_points=share(gap <= 0.02),
        chance_gap_median=float(np.nanmedian(gap)), chance_gap_99_in_100_under=float(np.nanpercentile(gap, 99)))
    if model == "regime":                              # the same looks with the drift the other way round: which one is the bot's
        other = np.abs(chance(not use_drift) - b["chance_up"])
        out.update(chance_gap_median_other_way=float(np.nanmedian(other)), chance_gap_mean=float(np.nanmean(gap)),
                   chance_gap_mean_other_way=float(np.nanmean(other)), drift_in_chance=bool(use_drift))
    has_adx = np.isfinite(b["adx"])
    out["with_adx"] = int(has_adx.sum())               # looks whose decision was handed an ADX at all
    if has_adx.any():
        ag = np.abs(c["adx"][has_adx] - b["adx"][has_adx])
        out.update(adx_within_tenth=share(ag <= 0.1), adx_gap_median=float(np.nanmedian(ag)), adx_same=share(ag <= 1e-3),
                   adx_bot_median=float(np.nanmedian(b["adx"][has_adx])))
    j = int(np.nanargmax(gap))
    out["worst"] = {"time": float(b["time"][j]), "bot_chance": float(b["chance_up"][j]), "sweep_chance": float(p[j]), "bot_sigma": float(b["sigma"][j]),
                    "sweep_sigma": float(sig[j]), "bot_spot": float(b["spot"][j]), "sweep_spot": float(c["spot"][j])}
    return out
