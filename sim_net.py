"""Stand-in network clients (aiohttp, httpx, requests, urllib, websockets)."""
"""Stand-ins for the network libraries the bot uses, so its own code runs unchanged and nothing leaves the machine.

  aiohttp.ClientSession   websockets (Binance, Polymarket's book, its price sockets) and the odd request
  httpx.Client / AsyncClient   every REST read (Gamma, the CLOB, Binance, Telegram)
  requests                the keep-warm fallback and anything else that uses it
Each hands the request to services.Services, waits the simulated round trip, and gives back a real response object of that
library. A websocket gets a handler from services.open_socket() that feeds it recorded messages on the simulated clock.
"""
import asyncio
import collections
import json
import math
from urllib.parse import parse_qsl, urlsplit

import aiohttp
import httpx

try:
    import orjson

    def _dumps(o):
        return orjson.dumps(o).decode()
except ImportError:                                   # pragma: no cover
    def _dumps(o):
        return json.dumps(o, separators=(",", ":"))

TEXT = aiohttp.WSMsgType.TEXT
CLOSED = aiohttp.WSMsgType.CLOSED
ERROR = aiohttp.WSMsgType.ERROR
WSMessage = aiohttp.WSMessage


class _Frame:
    """(2.4) A frame that is no message: a ping or a pong. It travels like a message and the bot never sees it: its
    socket library reads it (aiohttp: inside receive(), and only there)."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return "<" + self.name + ">"


PING, PONG = _Frame("ping"), _Frame("pong")
CURRENT = [None]                                       # the simulation whose stand-ins are in place (None: no run is on)


class Lost(Exception):
    """A request that never reached the far end (each stand-in turns it into its own library's connection error)."""


class NoAnswer(Exception):
    """A request the far end never answered inside the client's own timeout (-> the library's timeout error)."""


def own_of(sim, method, host, path, q, body):
    """An awaitable for a request whose whole trip the far end models itself (an order to Polymarket's CLOB over
    HTTP, an action to Hyperliquid): it gives (status, payload) when the answer is back. None for every other request."""
    own = getattr(sim.services, "own", None)
    return None if own is None else own(method, host, path, q, body)


async def own_trip(aw, timeout):
    """Wait for it as the client would: up to its own timeout. Returns (status, payload); raises Lost / NoAnswer."""
    try:
        status, payload = await (asyncio.wait_for(asyncio.ensure_future(aw), float(timeout)) if timeout else aw)
    except asyncio.TimeoutError:
        raise NoAnswer()
    if status == 0:
        raise Lost((payload or {}).get("transport_error", "connection failed") if isinstance(payload, dict) else "connection failed")
    if status is not None and status < 0:
        raise NoAnswer()
    return status, payload


def trip(sim, method, host, path, q, body, proxied, wait=None):
    """(2.4) One request of the bot's own that a service answers, as steps on the clock: a generator that yields the seconds
    to wait at each step and returns (status, payload). wait: how long the CLIENT waits for the answer, in seconds from
    the moment it sends (its library's own read timeout; None: for ever). Past it the trip ends with NoAnswer, wherever
    the request then is: not yet there, held back by a rate limit (it is never let in), or answered too late (the
    service has looked; the record keeps what it saw)."""
    out, back, via = legs(sim, host, proxied)
    if wait is not None and out >= wait:
        yield wait
        raise NoAnswer()
    yield out
    status, payload, hold = meet(sim, method, host, path, via)
    if status is None:
        if hold > 0:
            if wait is not None and out + hold >= wait:
                yield wait - out
                raise NoAnswer()
            yield hold
        status, payload = sim.services.http(method, host, path, q, body)
    else:
        hold = 0.0
    note_read(sim, method, host, path, q, out, hold, back, status)
    if wait is not None and out + hold + back >= wait:
        yield wait - out - hold
        raise NoAnswer()
    yield back
    return status, payload


async def trip_async(sim, method, host, path, q, body, proxied, wait=None):
    g = trip(sim, method, host, path, q, body, proxied, wait)
    try:
        while True:
            await asyncio.sleep(next(g))
    except StopIteration as e:
        return e.value


def trip_sync(sim, method, host, path, q, body, proxied, wait=None):
    g = trip(sim, method, host, path, q, body, proxied, wait)
    try:
        while True:
            sim.bridge.sleep(next(g))
    except StopIteration as e:
        return e.value


def _read_wait(t):
    """How long a client of httpx or requests waits for an answer, from its timeout as its library hands it on: the READ
    part (httpx: {"connect", "read", "write", "pool"}; requests: a number or (connect, read)). None: for ever."""
    if t is None:
        return None
    if isinstance(t, (int, float)):
        return float(t) if t > 0 else None
    if isinstance(t, (tuple, list)):
        v = t[1] if len(t) > 1 else t[0]
        return float(v) if v else None
    if isinstance(t, dict):
        return float(t["read"]) if t.get("read") else None
    v = getattr(t, "read", None)
    return float(v) if v else None


def _aio_wait(sim, per_request, session):
    """How long an aiohttp client waits, and which of its errors ends the wait: (seconds or None, "total" | "sock_read").
    The request's own timeout stands in the session's place when it has one; a session made with none has aiohttp's own
    (total 300 s). total: counted to a moment of the loop's clock, and one of more than 5 s ends on a whole second of
    that clock (aiohttp's calculate_timeout_when; [think] loop_phase_s says where those fall). sock_read: the longest
    wait for the answer's bytes."""
    t = per_request if per_request is not None else session
    if t is None:
        total, sock = 300.0, None
    elif isinstance(t, (int, float)):
        total, sock = (float(t) if t > 0 else None), None
    else:
        total, sock = getattr(t, "total", None), getattr(t, "sock_read", None)
    best, kind = None, "total"
    if total:
        now = sim.clock.now
        when = now + float(total)
        if float(total) > 5.0:
            ph = float(getattr(sim, "loop_phase", 0.0) or 0.0)
            when = math.ceil(when - ph - 1e-6) + ph
        best = when - now
    if sock and (best is None or float(sock) < best):
        best, kind = float(sock), "sock_read"
    return best, kind


def _timeout_of(t, default=None):
    """A client's timeout in seconds from whatever its library calls it."""
    if t is None:
        return default
    if isinstance(t, (int, float)):
        return float(t) if t > 0 else default
    if isinstance(t, (tuple, list)):                   # requests: (connect, read)
        vals = [float(x) for x in t if x]
        return sum(vals) if vals else default
    if isinstance(t, dict):                            # httpx: {"connect": .., "read": .., "write": .., "pool": ..}
        return float(t["read"]) if t.get("read") else default
    for name in ("total", "sock_read", "read"):        # aiohttp.ClientTimeout, httpx.Timeout
        v = getattr(t, name, None)
        if v:
            return float(v)
    return default


def _req_info(url, method="GET"):
    """What aiohttp's own errors want to know of the request (so that str(error) works as it does for real)."""
    import multidict
    import yarl
    u = yarl.URL(str(url))
    return aiohttp.RequestInfo(u, method, multidict.CIMultiDictProxy(multidict.CIMultiDict()), u)


def legs(sim, address, asked):
    """(seconds out, seconds back, through a proxy) of one request: half the round trip each way, and the proxy's own
    time when it goes through one ([proxy]). asked: the bot handed the call a proxy."""
    half = sim.round_trip("rest_ms") / 2.0
    px = sim.world.proxy
    if not px.via(asked, address):
        return half, half, False
    now = sim.clock.now
    return half + px.leg("out_ms", now), half + px.leg("back_ms", now), True


def note_read(sim, method, host, path, q, out, hold, back, status):
    """reads.csv (record.reads_csv): a request of the bot's own (not its order client's: those are written by the order
    client's stand-in) that a service answered: what it was, when it left, when the service looked, when the answer was
    back, and the status. A market looked up by its slug is "market:<slug>"; anything else "<METHOD> <host><path>"."""
    if not sim.cfg["record"].get("reads_csv"):
        return
    now = sim.clock.now
    slug = (q or {}).get("slug") if isinstance(q, dict) else None
    what = f"market:{slug}" if (slug and path == "/markets") else f"{method} {host}{path}"
    about = ""
    if isinstance(q, dict) and q.get("token_id") and path in ("/price", "/book", "/midpoint", "/spread"):
        # (2.2) which market and outcome it asked about, the side as it was sent, who asked: "<slug>:up:SELL:price_fix.py"
        try:
            m, side_ = sim.store.by_token.get(str(q.get("token_id")), (None, None))
            if m is not None:                          # ... and the file of the bot's routine that asked ("price_fix.py", "main.py")
                task = asyncio.current_task()
                code = getattr(task.get_coro(), "cr_code", None) if task is not None else None
                who = str(code.co_filename).replace("\\", "/").rsplit("/", 1)[-1] if code is not None else ""
                about = (f"{m.slug}:{'up' if side_ == 'u' else 'down'}:{str(q.get('side', '') or '')[:8]}:"
                         f"{who if who.endswith('.py') else ''}").replace(",", ";")
        except Exception:
            about = ""
    sim.reads.append((what.replace(",", ";"), now - max(0.0, hold or 0.0) - out, now, now + back, str(status), about))


def meet(sim, method, host, path, via):
    """What a request meets when it gets there: (status, payload, 0) to answer it with (a lost proxy, an outage, a rate
    limit), or (None, None, seconds it is held back before it is let in)."""
    w, now = sim.world, sim.clock.now
    if via and w.proxy.lost(now):
        return 502, {"error": "Bad Gateway (the proxy)"}, 0.0
    return w.request(method, host, path, now)


def split_url(url, params=None):
    u = urlsplit(str(url))
    q = dict(parse_qsl(u.query, keep_blank_values=True))
    if params:
        try:
            q.update({str(k): str(v) for k, v in dict(params).items()})
        except Exception:
            pass
    return (u.hostname or "").lower(), u.path or "/", q


class SimWS:
    """What `async with session.ws_connect(url) as ws` gives the bot."""

    def __init__(self, sim, url):
        self.sim = sim
        self.url = str(url)
        self._q = collections.deque()
        self._waiter = None
        self.closed = False
        self.close_code = None
        self.handler = None
        self.sent = 0
        self.later = None                              # feeds.address_ms: this socket's messages come that much later
        self.wants_top = False                         # it asked Polymarket for best_bid_ask messages
        self.default_timeout = None                    # ws_connect(receive_timeout=...)
        self.wire = getattr(sim, "wire", None) or [0, 0, 0]   # [handed to a socket, read by the bot, sent to a closed socket]
        self.dead = False                              # a stalled far end ([outages] ..._stall): open, and nothing comes any more
        # (2.4) frames that are no messages. heartbeat: ws_connect(heartbeat=H), aiohttp's own ping and pong watch
        self.heartbeat = None
        self._hb_at, self._hb_beat, self._pong_beat = 0.0, None, None
        self._loop = None                              # the loop it is read on (the bot's, or a second loop in a thread of its own)
        self.frames = [0, 0, 0]                        # [its own pings sent, their pongs read, the far end's pings read]
        self.unread, self.unread_since = 0, 0.0        # the far end's pings that have no pong yet (services._ping), and since when
        self.auto_frames = False                       # the websockets library: its own task reads pings and pongs
        self.later = None
        self._exc = None
        if hasattr(sim, "all_ws"):
            sim.all_ws.append(self)                    # every socket the bot ever opened: what was left unread is counted at the end

    # --- the simulator's side
    def _when(self, wait):
        """aiohttp's calculate_timeout_when: a wait of more than 5 s ends on a whole second of the loop's clock. The
        loop's clock is the machine's monotonic clock: where its whole seconds fall against the wall clock's is
        [think] loop_phase_s."""
        t = self.sim.clock.now + wait
        if wait > 5.0:
            ph = self.sim.loop_phase
            return math.ceil(t - ph - 1e-6) + ph
        return t

    def _on_loop(self, fn):
        """One of the socket library's own timers is due. It runs on the loop the socket is read on: at once when that
        loop is free; when a callback of it is at work (a second loop in a thread, inside a blocking call) once it comes
        round; never when that loop hung (think.stuck_s). The simulator's own loop is free whenever this is called
        (services.Beat: the bot's work before it has been counted)."""
        lp = self._loop
        if lp is None or lp is self.sim.loop:
            if not getattr(self.sim, "frozen", False):
                fn()
        elif getattr(lp, "frozen", False) or lp.is_closed():
            pass
        elif lp.at_work():
            lp.when_free(fn)
        else:
            fn()
        return False

    def hb_reset(self):
        """aiohttp's _reset_heartbeat (client_ws.py): when the socket opens, and after EVERY frame its receive() has
        read, a pong too. The next ping goes out `heartbeat` seconds later (its timer is left running and set again
        when it fires early, as aiohttp does it)."""
        pb = self._pong_beat
        if pb is not None:
            pb.cancel()
            self._pong_beat = None
        self._hb_at = self._when(self.heartbeat)
        if self._hb_beat is None and not self.closed:
            self._hb_beat = self.sim.services.after(self._hb_at, self._on_loop, self._hb_send)

    def _hb_send(self):
        """aiohttp's _send_heartbeat: a ping goes out, and the pong has half a heartbeat."""
        self._hb_beat = None
        if self.closed:
            return
        sim = self.sim
        if sim.clock.now < self._hb_at - 1e-7:         # (a frame came meanwhile: the timer is set again)
            self._hb_beat = sim.services.after(self._hb_at, self._on_loop, self._hb_send)
            return
        self._pong_beat = sim.services.after(self._when(self.heartbeat / 2.0), self._on_loop, self._hb_lost)
        self.frames[0] += 1
        sim.services.frames["pings_the_bots_sockets_sent"] += 1
        sim.world.conn.said(self, "")                  # (a ping is a frame the bot sent: Binance counts it)
        if not self.dead and not self.closed and self.handler is not None:      # a far end that is there answers it
            sim.services.frame(self, PONG, getattr(self, "reply_s", 0.0))

    def _hb_lost(self):
        """aiohttp's _pong_not_received: the connection is closed (code 1006). A receive() that is waiting gets an ERROR
        message with aiohttp's ServerTimeoutError; one that comes later gets CLOSED."""
        self._pong_beat = None
        if self.closed:
            return
        sim, H = self.sim, float(self.heartbeat)
        self.closed, self.close_code = True, 1006
        self._exc = aiohttp.ServerTimeoutError(f"No PONG received after {H / 2.0} seconds")
        sim.world.dropped["no pong: the bot's own heartbeat closed it"] += 1
        if not getattr(self, "why_ended", ""):
            self.why_ended = "the bot's heartbeat closed it"
        h = self.handler
        if h is not None:
            sim.services.note_socket(h.name, "gave_up", f"no pong in {H / 2.0:g} s (heartbeat {H:g})", self)
            sim.world.conn.closed(self)
            h.on_close(self)
        w = self._waiter
        if w is not None and not w.done():
            self._waiter = None
            w.set_result(WSMessage(ERROR, self._exc, None))

    def _control(self, x):
        """The bot's socket has read a ping or a pong (the stand-in's receive(), as aiohttp's; the websockets library's
        own task). A ping is answered: the far end has its pong."""
        if x is PING:
            self.frames[2] += 1
            self.unread = 0
            self.sim.world.conn.said(self, "")         # (the pong is a frame the bot sent)
        else:
            self.frames[1] += 1
        if self.heartbeat:
            self.hb_reset()

    def went_dead(self):
        """(2.4) The far end has gone silent for good ([outages] ..._stall). A socket opened with aiohttp's heartbeat
        notices by itself: its next ping gets no pong (_hb_lost), 20 to 32 s after the last frame it read for a
        heartbeat of 20 (15 to 24 s for 15). One of the websockets library notices by its keepalive (below). A socket
        with neither is not closed by this: only the bot's own watch can notice it."""
        return None

    def went_dead_keepalive(self):
        """(2.4) The same for a socket of the websockets library (websockets.connect: ping_interval and ping_timeout, 20 s each
        as it comes) or of websocket-client's run_forever (its own two numbers): a ping every ping_interval from the
        moment the socket opened, whatever else arrives, and the connection is failed (code 1011, "keepalive ping
        timeout") when a ping has no pong after ping_timeout. No rounding. With no ping_timeout nothing closes it."""
        ka = getattr(self, "keepalive", None)
        if not ka or self.closed:
            return
        every, within, t_open = ka
        if not every or every <= 0 or within is None:
            return
        now = self.sim.clock.now
        p = t_open + math.ceil(max(0.0, now - t_open) / every - 1e-12) * every
        self.sim.services.after(p + max(0.0, float(within)), self._on_loop, self._keepalive_lost)

    def _keepalive_lost(self):
        if self.closed or not self.dead:
            return
        sim = self.sim
        sim.world.dropped["no pong: the bot's own heartbeat closed it"] += 1
        h = self.handler
        if h is not None:
            sim.services.note_socket(h.name, "gave_up", f"no pong in {float(self.keepalive[1]):g} s (keepalive)", self)
        self.keepalive_failed = True                   # (websocket-client: its read loop raises its own timeout error)
        self.drop(1011)
        if h is not None:
            sim.world.conn.closed(self)
            h.on_close(self)

    def feed(self, text):
        if self.dead:
            self.sim.world.silenced += 1
            return
        if text is PING or text is PONG:               # (2.4) no message: the socket library reads it
            if self.closed:
                return
            if self.auto_frames:                       # (the websockets library: its own task, whatever the bot does)
                return self._control(text)
            w = self._waiter
            if w is not None and not w.done():
                self._waiter = None
                w.set_result(text)
            else:
                self._q.append(text)
            return
        w = self._waiter
        if w is not None and not w.done():
            self._waiter = None
            self.wire[0] += 1
            self.wire[1] += 1
            w.set_result(WSMessage(TEXT, text, None))
        elif not self.closed:
            self.wire[0] += 1
            self._q.append(text)
        else:
            self.wire[2] += 1

    def feed_obj(self, obj):
        self.feed(_dumps(obj))

    def drop(self, code=1006):
        """The far end closes the connection."""
        if self.closed:
            return
        self.closed, self.close_code = True, code
        w = self._waiter
        if w is not None and not w.done():
            self._waiter = None
            w.set_result(WSMessage(CLOSED, code, None))

    # --- the bot's side
    async def receive(self, timeout=None):
        """As aiohttp's receive(): the next message. A ping or a pong is read here and never handed on (a ping is
        answered); after it the wait starts again, and so does `timeout` (aiohttp times each read of a frame by
        itself: a far end that pings keeps a quiet socket from timing out). Every frame read sets the heartbeat back."""
        timeout = timeout or self.default_timeout
        while True:
            q = self._q
            if q:
                x = q.popleft()
                if x.__class__ is _Frame:
                    self._control(x)
                    continue
                self.wire[1] += 1
                if self.heartbeat:
                    self.hb_reset()
                return WSMessage(TEXT, x, None)
            if self.closed:
                return WSMessage(CLOSED, self.close_code, None)
            try:                                       # (2.4) the loop this socket is read on: the bot's, or a second loop of its own
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = self.sim.loop
            self._waiter = fut = loop.create_future()
            if not timeout or timeout <= 0:
                try:
                    m = await fut
                except BaseException:
                    self._lost_wait(fut)
                    raise
            else:
                timer = loop.call_later(timeout, self._timed_out, fut)   # as aiohttp: no frame in `timeout` seconds raises
                try:
                    m = await fut
                except BaseException:
                    self._lost_wait(fut)
                    raise
                finally:
                    timer.cancel()
            if m.__class__ is _Frame:
                self._control(m)
                continue
            if self.heartbeat and m.type is TEXT:
                self.hb_reset()
            return m

    def _lost_wait(self, fut):
        """The read was cancelled just as a ping or a pong came for it: the frame is read all the same."""
        if fut.done() and not fut.cancelled() and fut.exception() is None and fut.result().__class__ is _Frame:
            self._control(fut.result())

    def _timed_out(self, fut):
        if not fut.done():
            if self._waiter is fut:
                self._waiter = None
            fut.set_exception(asyncio.TimeoutError())

    async def receive_str(self, timeout=None):
        m = await self.receive(timeout)
        if m.type is not TEXT:
            raise TypeError("socket closed")
        return m.data

    async def receive_json(self, timeout=None, **kw):
        return json.loads(await self.receive_str(timeout))

    def __aiter__(self):
        return self

    async def __anext__(self):
        m = await self.receive()
        if m.type is CLOSED:
            raise StopAsyncIteration
        return m

    async def send_str(self, data, *a, **k):
        self.sent += 1
        if self.handler is not None and not self.closed:
            if self.sim.world.conn.said(self, data) is None:       # ([connections]: a frame too many closes it, or is refused)
                self._far_end(data)

    def _far_end(self, data):
        """The far end gets what the bot sent: at once, or feeds.reply_ms later (services.defer)."""
        if getattr(self.sim, "_hang", None) is not None:        # (2.4: a hung piece of the bot's work on its way out reaches nothing)
            self.sim.gone()
        if getattr(self, "reply_s", 0.0) > 0:
            self.sim.services.defer(self, data)
        else:
            self.sim.services.far_end(self, data)

    async def send_json(self, data, *a, **k):
        await self.send_str(_dumps(data))

    def send_now(self, data):
        """send_str for callers that are not coroutines (the blocking stand-ins of net_more.py)."""
        self.sent += 1
        if self.handler is not None and not self.closed:
            if self.sim.world.conn.said(self, data) is None:
                self._far_end(data)

    async def send_bytes(self, data, *a, **k):
        pass

    async def ping(self, *a, **k):
        pass

    async def pong(self, *a, **k):
        pass

    async def close(self, *a, **k):
        if not self.closed:
            self.closed = True
            self.sim.world.conn.closed(self)
            if self.handler is not None:
                self.handler.on_close(self)
            w = self._waiter
            if w is not None and not w.done():
                self._waiter = None
                w.set_result(WSMessage(CLOSED, 1000, None))
        return True

    def exception(self):
        return self._exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()
        return False


class _WSCtx:
    def __init__(self, sim, url, receive_timeout=None, proxied=False, heartbeat=None):
        self.sim, self.url, self.ws, self.receive_timeout, self.proxied = sim, url, None, receive_timeout, proxied
        self.heartbeat = heartbeat

    async def _open(self):
        sim = self.sim
        w, svc = sim.world, sim.services
        via = w.proxy.via(self.proxied, self.url, "sockets")
        await asyncio.sleep(svc.connect_s(self.url) + (float(w.proxy.cfg["connect_ms"]) / 1000.0 if via else 0.0))
        if w.socket_refused(svc.sock_name(self.url), sim.clock.now):   # [outages]: this feed is down (2.4: a chain node's too)
            w.outages.hits["connects"] += 1
            svc.note_socket(svc.sock_name(self.url), "refused", "an outage")
            raise aiohttp.WSServerHandshakeError(_req_info(self.url), (), status=503,
                                                 message="Service Unavailable (simulated outage)", headers={})
        no = w.conn.refused(svc.kind_of(self.url), self.url, sim.clock.now)     # [connections]: the service's own limits
        if no is not None:
            svc.note_socket(svc.kind_of(self.url), "refused", no[1])
            raise aiohttp.WSServerHandshakeError(_req_info(self.url), (), status=no[0], message=no[1] + " (simulated limit)", headers={})
        ws = SimWS(sim, self.url)
        ws.default_timeout = self.receive_timeout
        ws.heartbeat = float(self.heartbeat) if self.heartbeat and float(self.heartbeat) > 0 else None
        try:
            ws._loop = asyncio.get_running_loop()
        except RuntimeError:
            ws._loop = sim.loop
        ws.handler = svc.open_socket(ws, float(w.proxy.cfg["feed_ms"]) / 1000.0 if via else 0.0)
        w.conn.opened(ws, svc.kind_of(self.url), sim.clock.now)
        if via:
            w.proxied_socket(ws)
        if ws.heartbeat:
            ws.hb_reset()                              # (aiohttp: the heartbeat runs from the moment the socket is open)
        self.ws = ws
        return ws

    def __await__(self):
        return self._open().__await__()

    async def __aenter__(self):
        return await self._open()

    async def __aexit__(self, *exc):
        if self.ws is not None:
            await self.ws.close()
        return False


class SimResponse:
    def __init__(self, status, payload, url):
        self.status = self.status_code = status
        self._payload = payload
        self.url = url
        self.headers = {"Content-Type": "application/json"}
        self.reason = "OK" if status < 400 else "Error"
        self.ok = status < 400

    async def json(self, **kw):
        return self._payload

    async def text(self, **kw):
        return self._payload if isinstance(self._payload, str) else _dumps(self._payload)

    async def read(self):
        return (await self.text()).encode()

    def raise_for_status(self):
        if self.status >= 400:
            raise aiohttp.ClientResponseError(_req_info(self.url), (), status=self.status, message=self.reason)

    def release(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _ReqCtx:
    def __init__(self, sim, method, url, kw, session_timeout=None):
        self.sim, self.method, self.url, self.kw, self.session_timeout = sim, method, url, kw, session_timeout

    async def _go(self):
        host, path, q = split_url(self.url, self.kw.get("params"))
        body = self.kw.get("json")
        if body is None and self.kw.get("data") is not None:
            try:
                body = json.loads(self.kw["data"])
            except Exception:
                body = None
        own = own_of(self.sim, self.method, host, path, q, body)
        # (2.4) the client's own patience: the request's timeout, else the session's, else aiohttp's own (_aio_wait)
        wait, how = _aio_wait(self.sim, self.kw.get("timeout"), self.session_timeout)

        def gave_up():
            if how == "sock_read":
                return aiohttp.ServerTimeoutError("Timeout on reading data from socket")
            return asyncio.TimeoutError()
        if own is not None:
            try:
                status, payload = await own_trip(own, wait)
            except Lost as e:
                raise aiohttp.ClientConnectionError(str(e))
            except NoAnswer:
                raise gave_up()
            return SimResponse(status, payload, self.url)
        try:                                           # (the answer is what the service knew when the request reached it)
            status, payload = await trip_async(self.sim, self.method, host, path, q, body, bool(self.kw.get("proxy")), wait)
        except NoAnswer:
            raise gave_up()
        return SimResponse(status, payload, self.url)

    def __await__(self):
        return self._go().__await__()

    async def __aenter__(self):
        return await self._go()

    async def __aexit__(self, *exc):
        return False


def make_session_class(sim):
    class SimClientSession:
        def __init__(self, *a, **kw):
            self.closed = False
            self.headers = kw.get("headers") or {}
            self.timeout = kw.get("timeout")           # (2.4) ClientSession(timeout=...): every request of it that names none

        def ws_connect(self, url, **kw):
            return _WSCtx(sim, url, kw.get("receive_timeout"), bool(kw.get("proxy")), kw.get("heartbeat"))

        def request(self, method, url, **kw):
            return _ReqCtx(sim, str(method).upper(), url, kw, self.timeout)

        def get(self, url, **kw):
            return _ReqCtx(sim, "GET", url, kw, self.timeout)

        def post(self, url, **kw):
            return _ReqCtx(sim, "POST", url, kw, self.timeout)

        def delete(self, url, **kw):
            return _ReqCtx(sim, "DELETE", url, kw)

        async def close(self):
            self.closed = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            self.closed = True
            return False

    return SimClientSession


def _httpx_parts(request):
    host = (request.url.host or "").lower()
    q = dict(parse_qsl(request.url.query.decode() if isinstance(request.url.query, bytes) else str(request.url.query)))
    body = None
    try:
        raw = request.content
        body = json.loads(raw) if raw else None
    except Exception:
        body = None
    return host, request.url.path, q, body


def _httpx_response(status, payload, request):
    """A JSON answer; a far end that answers in plain words (Hyperliquid's "Failed to deserialize ...") as text."""
    if isinstance(payload, str):
        return httpx.Response(status, text=payload, request=request)
    return httpx.Response(status, json=payload, request=request)


def _httpx_proxied(sim, kw):
    """Does an httpx client made with these arguments send through a proxy? One handed to it, or (as httpx does unless
    told trust_env=False) the environment's."""
    return bool(kw.get("proxy") or kw.get("proxies") or kw.get("mounts")) or (bool(kw.get("trust_env", True)) and sim.world.proxy.env)


class SimAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, sim, proxied=False):
        self.sim, self.proxied = sim, proxied

    async def handle_async_request(self, request):
        host, path, q, body = _httpx_parts(request)
        own = own_of(self.sim, request.method, host, path, q, body)
        if own is not None:
            try:
                status, payload = await own_trip(own, _timeout_of(request.extensions.get("timeout"), None))
            except Lost as e:
                raise httpx.ConnectError(str(e), request=request)
            except NoAnswer:
                raise httpx.ReadTimeout("The read operation timed out (simulated: no answer came)", request=request)
            return _httpx_response(status, payload, request)
        try:                                           # (2.4) with the client's own read timeout (httpx: timeout=10.0 is 10 s for each part)
            status, payload = await trip_async(self.sim, request.method, host, path, q, body, self.proxied,
                                               _read_wait(request.extensions.get("timeout")))
        except NoAnswer:
            raise httpx.ReadTimeout("The read operation timed out (simulated: the answer took longer than the client waits)", request=request)
        return _httpx_response(status, payload, request)


class SimSyncTransport(httpx.BaseTransport):
    def __init__(self, sim, proxied=False):
        self.sim, self.proxied = sim, proxied

    def handle_request(self, request):
        host, path, q, body = _httpx_parts(request)
        own = own_of(self.sim, request.method, host, path, q, body)
        if own is not None:
            try:
                status, payload = self.sim.bridge.wait(own_trip(own, _timeout_of(request.extensions.get("timeout"), None)))
            except Lost as e:
                raise httpx.ConnectError(str(e), request=request)
            except NoAnswer:
                raise httpx.ReadTimeout("The read operation timed out (simulated: no answer came)", request=request)
            return _httpx_response(status, payload, request)
        try:
            status, payload = trip_sync(self.sim, request.method, host, path, q, body, self.proxied, _read_wait(request.extensions.get("timeout")))
        except NoAnswer:
            raise httpx.ReadTimeout("The read operation timed out (simulated: the answer took longer than the client waits)", request=request)
        return _httpx_response(status, payload, request)


class Installed:
    """Puts the stand-ins in place (and takes them out again)."""

    def __init__(self, sim):
        self.sim = sim
        self._undo = []

    def start(self):
        sim = self.sim
        CURRENT[0] = sim
        self._undo.append(lambda: CURRENT.__setitem__(0, None))
        orig_session = aiohttp.ClientSession
        aiohttp.ClientSession = make_session_class(sim)
        self._undo.append(lambda: setattr(aiohttp, "ClientSession", orig_session))

        a_init, s_init = httpx.AsyncClient.__init__, httpx.Client.__init__

        def async_init(self, *a, **kw):
            proxied = _httpx_proxied(sim, kw)
            for k in ("proxy", "proxies", "mounts", "http2", "limits", "verify", "cert", "trust_env"):
                kw.pop(k, None)
            kw["transport"] = SimAsyncTransport(sim, proxied)
            a_init(self, *a, **kw)

        def sync_init(self, *a, **kw):
            proxied = _httpx_proxied(sim, kw)
            for k in ("proxy", "proxies", "mounts", "http2", "limits", "verify", "cert", "trust_env"):
                kw.pop(k, None)
            kw["transport"] = SimSyncTransport(sim, proxied)
            s_init(self, *a, **kw)

        httpx.AsyncClient.__init__, httpx.Client.__init__ = async_init, sync_init
        self._undo.append(lambda: (setattr(httpx.AsyncClient, "__init__", a_init), setattr(httpx.Client, "__init__", s_init)))
        try:
            import requests
            from requests.adapters import HTTPAdapter
            r_send = HTTPAdapter.send

            def send(adapter, request, **kw):
                host, path, q = split_url(request.url)
                body = None
                try:
                    body = json.loads(request.body) if request.body else None
                except Exception:
                    body = None
                own = own_of(sim, request.method, host, path, q, body)
                if own is not None:
                    try:
                        status, payload = sim.bridge.wait(own_trip(own, _timeout_of(kw.get("timeout"), None)))
                    except Lost as e:
                        raise requests.exceptions.ConnectionError(str(e), request=request)
                    except NoAnswer:
                        raise requests.exceptions.ReadTimeout("Read timed out (simulated: no answer came)", request=request)
                else:
                    try:
                        status, payload = trip_sync(sim, request.method, host, path, q, body, bool(kw.get("proxies")), _read_wait(kw.get("timeout")))
                    except NoAnswer:
                        raise requests.exceptions.ReadTimeout("Read timed out (simulated: the answer took longer than the client waits)", request=request)
                resp = requests.Response()
                resp.status_code = status
                resp._content = (payload if isinstance(payload, str) else _dumps(payload)).encode()
                resp.headers["Content-Type"] = "application/json"
                resp.url = request.url
                resp.request = request
                resp.encoding = "utf-8"
                return resp

            HTTPAdapter.send = send
            self._undo.append(lambda: setattr(HTTPAdapter, "send", r_send))
        except ImportError:
            pass
        self._undo.extend(_install_more(sim))

    def stop(self):
        for f in reversed(self._undo):
            try:
                f()
            except Exception:
                pass
        self._undo = []


# ==== net_more
"""More stand-ins (2.0), so that ANY Python bot's own code runs unchanged on the simulated clock:

  websockets            connect() of its asyncio, legacy and sync clients
  websocket-client      WebSocketApp (run_forever with its callbacks) and create_connection / WebSocket
  urllib                urllib.request.urlopen
  clients made earlier  an httpx client or an aiohttp session class that some module made or imported BEFORE the run
                        started (a library that keeps one client for the whole program) is routed to the simulator too
Each is put in place only if its library is installed, and taken out again when the run ends. They hand everything to
the same services as the stand-ins of net.py: one far end, whichever library the bot speaks through.
Blocking calls (websocket-client, the sync websockets client, urllib) wait on the SIMULATED clock; they have to be
made from the bot's own code as the simulator runs it (its main function or its threads: threads.py), not from a
real thread the simulator does not know about.
"""
import asyncio
import io
import json

import aiohttp
import httpx

import sim_net as N
async def _open(sim, url, proxied=False, receive_timeout=None):
    """The far end of a socket address: the same steps as aiohttp's stand-in takes (net._WSCtx)."""
    w, svc = sim.world, sim.services
    via = w.proxy.via(proxied, url, "sockets")
    await asyncio.sleep(svc.connect_s(url) + (float(w.proxy.cfg["connect_ms"]) / 1000.0 if via else 0.0))
    if w.socket_refused(svc.sock_name(url), sim.clock.now):
        w.outages.hits["connects"] += 1
        svc.note_socket(svc.sock_name(url), "refused", "an outage")
        raise OSError("simulated outage: the far end refused the connection (503)")
    no = w.conn.refused(svc.kind_of(url), url, sim.clock.now)             # [connections]: the service's own limits
    if no is not None:
        svc.note_socket(svc.kind_of(url), "refused", no[1])
        raise OSError(f"simulated limit: the far end refused the connection ({no[0]}: {no[1]})")
    ws = N.SimWS(sim, url)
    ws.default_timeout = receive_timeout
    ws.handler = svc.open_socket(ws, float(w.proxy.cfg["feed_ms"]) / 1000.0 if via else 0.0)
    w.conn.opened(ws, svc.kind_of(url), sim.clock.now)
    if via:
        w.proxied_socket(ws)
    return ws


def _text(message):
    return message.decode("utf-8", "replace") if isinstance(message, (bytes, bytearray)) else str(message)


# ------------------------------------------------------------------------------------------------ websockets (asyncio)
def _closed_error(code):
    try:
        from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK
        from websockets.frames import Close
    except ImportError:                                # pragma: no cover
        return ConnectionError("connection closed")
    try:
        rcvd = Close(int(code or 1006), "")
        return (ConnectionClosedOK if code in (1000, 1001) else ConnectionClosedError)(rcvd, None)
    except Exception:
        return (ConnectionClosedOK if code in (1000, 1001) else ConnectionClosedError)(None, None)


class WSConn:
    """What `await websockets.connect(url)` gives the bot."""

    def __init__(self, sim, core):
        self._sim, self._c = sim, core
        self.remote_address, self.local_address = ("simulated", 443), ("127.0.0.1", 0)
        self.subprotocol, self.latency = None, 0.0
        self.id = id(self)
        self.request = self.response = None

    closed = property(lambda self: self._c.closed)
    open = property(lambda self: not self._c.closed)
    close_code = property(lambda self: self._c.close_code)
    close_reason = property(lambda self: "")

    @property
    def state(self):
        try:
            from websockets.protocol import State
            return State.CLOSED if self._c.closed else State.OPEN
        except ImportError:                            # pragma: no cover
            return 3 if self._c.closed else 1

    async def send(self, message, *a, **k):
        if self._c.closed:
            raise _closed_error(self._c.close_code)
        if isinstance(message, (str, bytes, bytearray)):
            await self._c.send_str(_text(message))
        else:
            for part in message:
                await self._c.send_str(_text(part))

    async def recv(self, timeout=None, decode=None):
        try:
            m = await self._c.receive(timeout)
        except asyncio.TimeoutError:
            raise TimeoutError("timed out while waiting for a message (simulated clock)")
        if m.type is N.CLOSED:
            raise _closed_error(m.data if isinstance(m.data, int) else self._c.close_code)
        return m.data if decode is not False else m.data.encode()

    def __aiter__(self):
        return self

    async def __anext__(self):
        m = await self._c.receive()
        if m.type is N.CLOSED:
            code = m.data if isinstance(m.data, int) else self._c.close_code
            if code in (1000, 1001, None):
                raise StopAsyncIteration
            raise _closed_error(code)
        return m.data

    async def close(self, code=1000, reason=""):
        await self._c.close()
        self._c.close_code = self._c.close_code or code

    async def wait_closed(self):
        while not self._c.closed:
            await asyncio.sleep(0.05)

    async def ping(self, data=None):
        fut = self._sim.loop.create_future()
        fut.set_result(0.0)
        return fut

    async def pong(self, data=b""):
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()
        return False


class WSConnect:
    """websockets.connect(url, ...): awaited, used in `async with`, or iterated (`async for ws in connect(url)`: a new
    connection every time the last one ended, as the library reconnects)."""

    def __init__(self, sim, uri, kw):
        self._sim, self._uri, self._kw = sim, str(uri), kw
        self._conn = None

    async def _go(self):
        proxied = bool(self._kw.get("proxy")) and self._kw.get("proxy") is not True
        core = await _open(self._sim, self._uri, proxied)
        # (2.4) the library's keepalive: a ping every ping_interval, the connection failed when a pong is ping_timeout late.
        # Its own task reads the far end's pings and answers them, whatever the bot does with the socket
        core.keepalive = (self._kw.get("ping_interval", 20), self._kw.get("ping_timeout", 20), self._sim.clock.now)
        core.auto_frames = True
        try:
            core._loop = asyncio.get_running_loop()
        except RuntimeError:
            core._loop = self._sim.loop
        return WSConn(self._sim, core)

    def __await__(self):
        return self._go().__await__()

    async def __aenter__(self):
        self._conn = await self._go()
        return self._conn

    async def __aexit__(self, *exc):
        if self._conn is not None:
            await self._conn.close()
        return False

    def __aiter__(self):
        return self._again()

    async def _again(self):
        delay = 0.0
        while True:
            try:
                conn = await self._go()
            except OSError:
                delay = min(60.0, max(1.0, delay * 1.618) if delay else 1.0)     # (the library backs off between tries)
                await asyncio.sleep(delay)
                continue
            delay = 0.0
            yield conn


# ------------------------------------------------------------------------------------------------ blocking sockets
class BlockingWS:
    """websocket-client's WebSocket (create_connection), and the websockets library's sync connection: the same
    blocking socket under two libraries' names. Every wait is on the simulated clock."""

    def __init__(self, sim, style="websocket-client", timeout=None):
        self._sim, self._c, self._style = sim, None, style
        self.timeout = timeout
        self.connected = False
        self.status, self.headers, self.subprotocol = 101, {}, None

    sock = property(lambda self: self if self.connected else None)

    def connect(self, url, **kw):
        if kw.get("timeout") is not None:
            self.timeout = kw["timeout"]
        try:
            self._c = self._sim.bridge.wait(_open(self._sim, str(url), bool(kw.get("http_proxy_host"))))
        except OSError as e:
            raise self._err("refused", str(e))
        self.connected = True
        return self

    def _err(self, what, text=""):
        if self._style == "websockets":
            return TimeoutError(text or "timed out") if what == "timeout" else (_closed_error(self._c.close_code if self._c else 1006) if what == "closed" else OSError(text))
        import websocket as W
        if what == "timeout":
            return W.WebSocketTimeoutException(text or "timed out")
        if what == "closed":
            return W.WebSocketConnectionClosedException(text or "Connection to remote host was lost.")
        return ConnectionRefusedError(text or "connection refused")

    def settimeout(self, t):
        self.timeout = t

    def gettimeout(self):
        return self.timeout

    def getstatus(self):
        return 101

    def getheaders(self):
        return {}

    def send(self, payload, opcode=1, *a, **k):
        if self._c is None or self._c.closed:
            self.connected = False
            raise self._err("closed")
        if opcode in (9, 10):                          # a ping or a pong frame: nothing to carry in the simulation
            return 0
        data = _text(payload)
        self._c.send_now(data)
        return len(data)

    send_text = send

    def send_binary(self, payload):
        return self.send(payload)

    send_bytes = send_binary

    def ping(self, payload=""):
        return None

    def pong(self, payload=""):
        return None

    def _next(self, timeout):
        if self._c is None:
            raise self._err("closed")
        try:
            m = self._sim.bridge.wait(self._c.receive(timeout if timeout and timeout > 0 else None))
        except asyncio.TimeoutError:
            raise self._err("timeout")
        if m.type is N.CLOSED:
            self.connected = False
            # (2.4) websocket-client's own ping and pong watch (run_forever(ping_interval, ping_timeout)): when a pong did not
            # come in time, its loop raises its time-out error with the words "ping/pong timed out"; a socket the far end
            # closed is its "connection closed" error. (The websockets library reports both as a closed connection, code 1011.)
            if self._style != "websockets" and getattr(self._c, "keepalive_failed", False):
                raise self._err("timeout", "ping/pong timed out")
            raise self._err("closed")
        return m.data

    def recv(self, timeout=None, decode=None):
        return self._next(timeout if timeout is not None else self.timeout)

    def recv_data(self, control_frame=False):
        return 1, self.recv().encode()

    def recv_data_frame(self, control_frame=False):
        import types
        data = self.recv().encode()
        return 1, types.SimpleNamespace(opcode=1, data=data, fin=1)

    def close(self, status=1000, reason=b"", timeout=3):
        self.connected = False
        if self._c is not None and not self._c.closed:
            self._c.closed = True
            self._c.close_code = status if isinstance(status, int) else 1000
            if self._c.handler is not None:
                self._c.handler.on_close(self._c)
            w = self._c._waiter
            if w is not None and not w.done():        # someone is blocked in recv(): they see the close
                self._c._waiter = None
                w.set_result(N.WSMessage(N.CLOSED, 1000, None))

    shutdown = abort = close

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return self.recv()
        except Exception as e:
            if "Closed" in type(e).__name__:
                raise StopIteration
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class WSApp:
    """websocket-client's WebSocketApp: callbacks driven by run_forever()."""

    def __init__(self, url, header=None, on_open=None, on_reconnect=None, on_message=None, on_error=None, on_close=None, on_ping=None,
                 on_pong=None, on_cont_message=None, keep_running=True, get_mask_key=None, cookie=None, subprotocols=None, on_data=None,
                 socket=None):
        self.url, self.header, self.cookie, self.subprotocols = url, header, cookie, subprotocols
        self.on_open, self.on_reconnect, self.on_message, self.on_error, self.on_close = on_open, on_reconnect, on_message, on_error, on_close
        self.on_ping, self.on_pong, self.on_cont_message, self.on_data = on_ping, on_pong, on_cont_message, on_data
        self.keep_running = False
        self.sock = None
        self.last_ping_tm = self.last_pong_tm = 0.0
        self.has_errored = False
        self.has_done_teardown = False

    def _sim(self):
        sim = N.CURRENT[0]
        if sim is None:
            raise RuntimeError("this WebSocketApp was made for a simulated run that is over")
        return sim

    def send(self, data, opcode=1):
        if self.sock is None or not self.sock.connected:
            import websocket as W
            raise W.WebSocketConnectionClosedException("Connection is already closed.")
        return self.sock.send(data, opcode)

    send_text = send

    def send_bytes(self, data):
        return self.send(data)

    def close(self, **kw):
        self.keep_running = False
        if self.sock is not None:
            self.sock.close()

    def _call(self, cb, *args):
        if cb is not None:
            try:
                cb(self, *args)
            except Exception as e:                     # as the library: a callback's own error goes to on_error
                if cb is not self.on_error and self.on_error is not None:
                    self.on_error(self, e)

    def run_forever(self, sockopt=None, sslopt=None, ping_interval=0, ping_timeout=None, ping_payload="", http_proxy_host=None,
                    http_proxy_port=None, http_no_proxy=None, http_proxy_auth=None, http_proxy_timeout=None, skip_utf8_validation=False,
                    host=None, origin=None, dispatcher=None, suppress_origin=False, proxy_type=None, reconnect=None, **kw):
        """Blocks until the socket is closed. Returns True when it ended on an error, as the library does. reconnect:
        seconds to wait before connecting again after a drop (the library's own option); None or 0: it returns."""
        sim = self._sim()
        self.keep_running = True
        first = True
        errored = False
        while self.keep_running:
            self.sock = BlockingWS(sim)
            try:
                self.sock.connect(self.url, http_proxy_host=http_proxy_host)
            except Exception as e:
                errored = True
                self._call(self.on_error, e)
                if not reconnect or not self.keep_running:
                    break
                sim.bridge.sleep(float(reconnect))
                continue
            if ping_interval and ping_timeout and getattr(self.sock, "_c", None) is not None:     # (2.4) its own ping and pong watch
                self.sock._c.keepalive = (float(ping_interval), float(ping_timeout), sim.clock.now)
            self._call(self.on_open if first or self.on_reconnect is None else self.on_reconnect)
            first = False
            code = None
            while self.keep_running:
                try:
                    msg = self.sock._next(None)
                except Exception as e:
                    if "Closed" not in type(e).__name__:
                        errored = True
                        self._call(self.on_error, e)
                    elif self.keep_running:            # the far end let go: the library reports it as an error too
                        errored = True
                        self._call(self.on_error, e)
                    code = self.sock._c.close_code if self.sock._c is not None else None
                    break
                if self.on_data is not None:
                    self._call(self.on_data, msg, 1, True)
                self._call(self.on_message, msg)
            self.sock.connected = False
            if not self.keep_running or not reconnect:
                self._call(self.on_close, code, None)
                break
            sim.bridge.sleep(float(reconnect))
        self.keep_running = False
        self.has_done_teardown = True
        return errored


# ------------------------------------------------------------------------------------------------ one blocking request
def blocking_request(sim, method, url, body=None, proxied=False, timeout=None):
    """(status, payload) of one request made by blocking code, with the same trip as every other stand-in."""
    host, path, q = N.split_url(url)
    own = N.own_of(sim, method, host, path, q, body)
    if own is not None:
        return sim.bridge.wait(N.own_trip(own, timeout))
    # (2.4) with the caller's own timeout (urllib's urlopen(timeout=...)): past it the trip ends with N.NoAnswer
    return N.trip_sync(sim, method, host, path, q, body, proxied, (float(timeout) if (isinstance(timeout, (int, float)) and timeout > 0) else None))


class UrlResponse(io.BytesIO):
    def __init__(self, status, payload, url):
        super().__init__((payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))).encode())
        import email.message
        self.status = self.code = status
        self.url = url
        self.reason = self.msg = "OK" if status < 400 else "Error"
        self.headers = email.message.Message()
        self.headers["Content-Type"] = "application/json"

    def getcode(self):
        return self.status

    def geturl(self):
        return self.url

    def info(self):
        return self.headers


# ------------------------------------------------------------------------------------------------ putting them in place
def _install_more(sim):
    undo = []

    def swap(obj, name, new):
        if not hasattr(obj, name):
            return
        old = getattr(obj, name)
        setattr(obj, name, new)
        undo.append(lambda: setattr(obj, name, old))

    # --- websockets
    try:
        import websockets

        def connect(uri, *a, **kw):
            return WSConnect(sim, uri, kw)

        def sync_connect(uri, *a, **kw):
            return BlockingWS(sim, "websockets", kw.get("open_timeout")).connect(uri)
        swap(websockets, "connect", connect)
        for mod_name, fn in (("websockets.asyncio.client", connect), ("websockets.legacy.client", connect), ("websockets.client", connect),
                             ("websockets.sync.client", sync_connect)):
            try:
                mod = __import__(mod_name, fromlist=["connect"])
                swap(mod, "connect", fn)
            except Exception:
                pass
    except ImportError:
        pass
    # --- websocket-client
    try:
        import websocket as W
        if hasattr(W, "WebSocketApp"):
            def create_connection(url, timeout=None, class_=None, **options):
                return BlockingWS(sim, timeout=timeout).connect(url, **options)

            def make_ws(*a, **k):
                return BlockingWS(sim)
            swap(W, "WebSocketApp", WSApp)
            swap(W, "create_connection", create_connection)
            swap(W, "WebSocket", make_ws)
            for mod_name, name, new in (("websocket._app", "WebSocketApp", WSApp), ("websocket._core", "create_connection", create_connection)):
                try:
                    swap(__import__(mod_name, fromlist=[name]), name, new)
                except Exception:
                    pass
    except ImportError:
        pass
    # --- urllib
    try:
        import urllib.error
        import urllib.request
        opener_open = urllib.request.OpenerDirector.open

        def open_(self, fullurl, data=None, timeout=None, *a, **k):
            req = fullurl if isinstance(fullurl, urllib.request.Request) else urllib.request.Request(fullurl, data)
            url = req.full_url
            if not url.lower().startswith(("http://", "https://")):
                return opener_open(self, fullurl, data, *a, **k)
            raw = req.data if req.data is not None else data
            body = None
            if raw:
                try:
                    body = json.loads(raw)
                except (ValueError, TypeError):
                    body = None
            try:
                status, payload = blocking_request(sim, req.get_method(), url, body, False,
                                                   timeout if isinstance(timeout, (int, float)) and timeout > 0 else None)
            except N.Lost as e:
                raise urllib.error.URLError(str(e))
            except N.NoAnswer:
                raise TimeoutError("timed out (simulated: no answer came)")
            resp = UrlResponse(status, payload, url)
            if status >= 400:
                raise urllib.error.HTTPError(url, status, resp.reason, resp.headers, resp)
            return resp
        swap(urllib.request.OpenerDirector, "open", open_)
    except ImportError:                                # pragma: no cover
        pass
    # --- clients that were made, or whose class was imported by name, before this run started
    shared_async, shared_sync = N.SimAsyncTransport(sim, False), N.SimSyncTransport(sim, False)
    for cls, mine, shared in ((httpx.AsyncClient, N.SimAsyncTransport, shared_async), (httpx.Client, N.SimSyncTransport, shared_sync)):
        if hasattr(cls, "_transport_for_url"):
            orig = cls._transport_for_url

            def pick(self, url, _orig=orig, _mine=mine, _shared=shared):
                t = _orig(self, url)
                return t if (isinstance(t, _mine) and t.sim is sim) else _shared
            swap(cls, "_transport_for_url", pick)
    real_session = getattr(aiohttp.client, "ClientSession", None)
    if real_session is not None and real_session is not aiohttp.ClientSession:
        def request(self, method, url, **kw):
            return N._ReqCtx(sim, str(method).upper(), url, kw)

        def ws_connect(self, url, **kw):
            return N._WSCtx(sim, url, kw.get("receive_timeout"), bool(kw.get("proxy")), kw.get("heartbeat"))
        swap(real_session, "request", request)
        swap(real_session, "ws_connect", ws_connect)
        for verb in ("get", "post", "put", "delete", "patch"):
            swap(real_session, verb, (lambda self, url, _v=verb.upper(), **kw: N._ReqCtx(sim, _v, url, kw)))
    return undo
