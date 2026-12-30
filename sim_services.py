"""Simulated network far ends (Binance trades/quotes/klines, Polymarket CLOB WS+REST, PolyBolt TWAP, Chainlink node)."""
"""Polymarket's CLOB over HTTP, for ANY client: the official py-clob-client, polymarket-apis, another language's client
through the gateway, or plain requests. (The bot the kit was built for sends its orders through a Rust module and a
patched client; trader.py is that door. This is the general one, and both lead to the same simulated exchange with
the same timing model, so an order is treated alike whichever door it came through.)

Authenticated addresses model their own trip (the two network legs, the proxy, an outage, a rate limit), as trader.py
does: an order with [latency] net_out_ms / front_ms / taker_hold_ms / ... / net_back_ms, a cancel with cancel_ms, a
read with rest_ms.
  POST   /order                      one signed order                 -> Polymarket's answer (orderID, status, amounts)
  POST   /orders                     several                          -> one answer an order
  DELETE /order /orders /cancel-all /cancel-market-orders             -> {"canceled": [...], "not_canceled": {...}}
  GET    /data/order/<id>  /data/orders  /data/trades                 -> as Polymarket's (one page: next_cursor "LTE=")
  GET    /balance-allowance[/update]                                  -> the wallet's dollars or a token's shares, in millionths
  POST   /auth/api-key, GET /auth/derive-api-key, /auth/api-keys ...  -> made-up keys (nothing is signed or checked)
The signature on an order and the request's own headers are NOT checked: the simulator holds no key and needs none.
A key the client was given can be any made-up value; settings never hold a real one.

The user socket (wss://ws-subscriptions-clob.polymarket.com/ws/user): after {"type": "user", "auth": {...},
"markets": [...]} the bot is sent its own order events (PLACEMENT, UPDATE, CANCELLATION) and trade events (MATCHED,
then MINED / CONFIRMED or FAILED as the chain model has them), each [latency] user_feed_ms after it happened.
"""
import asyncio
import base64
import collections
import hashlib
import json

END = "LTE="                                           # the cursor that says "no more pages"


def made_up_creds(seed):
    h = hashlib.sha256(f"tog-sim made-up api key: {seed}".encode()).hexdigest()
    return {"apiKey": f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}",
            "secret": base64.urlsafe_b64encode(bytes.fromhex(h[:64])).decode(), "passphrase": h[32:96] if len(h) >= 96 else h[::-1]}


class UserSock:
    """The handler of a socket opened to Polymarket's user channel."""
    name = "user"

    def __init__(self, api, ws):
        self.api, self.svc, self.ws = api, api.svc, ws
        self.markets = None                            # None: every market
        self.on = False

    def on_send(self, ws, text):
        if text in ("PING", "ping"):
            ws.feed("PONG")
            return
        try:
            msg = json.loads(text)
        except ValueError:
            return
        if not isinstance(msg, dict):
            return
        if msg.get("type", "user").lower() == "user" or "auth" in msg:
            ms = msg.get("markets") or []
            self.markets = {str(m).lower() for m in ms} if ms else None
            self.on = True
            self.api.listen()
        elif msg.get("operation") == "subscribe" and msg.get("markets"):
            self.markets = (self.markets or set()) | {str(m).lower() for m in msg["markets"]}
        elif msg.get("operation") == "unsubscribe" and msg.get("markets") and self.markets:
            self.markets -= {str(m).lower() for m in msg["markets"]}

    def on_close(self, ws):
        self.api.user.discard(self)
        self.svc.socks[self.name].discard(ws)


class ClobApi:
    def __init__(self, svc):
        self.svc, self.sim = svc, svc.sim
        self.creds = made_up_creds(self.sim.seed)
        self.user = set()
        self.n = {}
        self._watching = False
        self._outbox, self._sent_at = collections.deque(), 0.0     # events on their way to the bot's user sockets, in order

    # ---------------------------------------------------------------- the trip of a read or a cancel
    async def _trip(self, name, act, kind="ledger"):
        """As trader.SimClob._there_and_back: half the round trip out, what stands in the way, the act, half back."""
        sim, w = self.sim, self.sim.world
        if sim.cfg["record"].get("reads_csv") and not getattr(act, "noted", False):     # record.reads_csv: this trip, written down
            from sim_trader import _read_name, _saw
            t_left, inner, seen = sim.clock.now, act, [None, ""]

            def act():
                seen[0] = sim.clock.now
                res = inner()
                seen[1] = _saw(res[1] if isinstance(res, tuple) else res)
                return res
            act.noted = True
            try:
                return await self._trip(name, act, kind)
            finally:
                sim.reads.append((_read_name(kind, name, inner), t_left, seen[0], sim.clock.now, seen[1] or "not answered"))
        half = sim.round_trip(name) / 2.0
        via = w.proxy.via(w.proxy.env, "clob.polymarket.com")
        out = half + (w.proxy.leg("out_ms", sim.clock.now) if via else 0.0)
        back = half + (w.proxy.leg("back_ms", sim.clock.now) if via else 0.0)
        await asyncio.sleep(out)
        if via and w.proxy.lost(sim.clock.now):
            http, body, hold = 502, {"error": "Bad Gateway (the proxy)"}, 0.0
        else:
            http, body, hold = w.client_call(kind, sim.clock.now)
        if http is not None:
            await asyncio.sleep(back)
            return http, body
        if hold > 0:
            await asyncio.sleep(hold)
        res = act()
        await asyncio.sleep(back)
        return res if isinstance(res, tuple) else (200, res)

    # ---------------------------------------------------------------- orders
    def _submit(self, item):
        o = item.get("order") or {}
        side = str(o.get("side", "BUY")).upper()
        side_int = 0 if side in ("BUY", "0") else 1
        return self.sim.exchange.submit(str(o.get("tokenId")), o.get("makerAmount", 0), o.get("takerAmount", 0), side_int,
                                        str(item.get("orderType") or "GTC"), o.get("expiration") or "0", False, bool(item.get("postOnly")))

    async def _order(self, item):
        try:
            o = self._submit(item)
        except (TypeError, ValueError, AttributeError) as e:
            return 400, {"error": f"invalid order payload: {e}"}
        return await o.future                          # (an order whose answer is lost never resolves: the client's own timeout ends the wait)

    async def _orders(self, items):
        subs = []
        for it in items:
            try:
                subs.append(self._submit(it))
            except (TypeError, ValueError, AttributeError) as e:
                subs.append(e)
        out = []
        for s in subs:
            if isinstance(s, Exception):
                out.append({"success": False, "errorMsg": f"invalid order payload: {s}", "orderID": "", "status": ""})
                continue
            http, body = await s.future
            if http == 200:
                out.append(body)
            elif http == 0:
                return 0, body
            else:
                out.append({"success": False, "errorMsg": (body or {}).get("error", f"HTTP {http}"), "orderID": "", "status": ""})
        return 200, out

    def _cancel_many(self, ids):
        ex = self.sim.exchange
        done, left = [], {}
        for i in ids:
            r = ex.cancel(i)
            done += r.get("canceled") or []
            left.update(r.get("not_canceled") or {})
        return {"canceled": done, "not_canceled": left}

    def own(self, method, path, q, body):
        """An authenticated address: an awaitable giving (status, payload); None for any other address."""
        ex = self.sim.exchange
        if ex is None:
            return None
        p = path.rstrip("/") or "/"
        key = f"{method} /{p.strip('/').split('/')[0]}"
        self.n[key] = self.n.get(key, 0) + 1
        if method == "POST" and p == "/order" and isinstance(body, dict):
            return self._order(body)
        if method == "POST" and p == "/orders" and isinstance(body, list):
            return self._orders(body)
        if method == "DELETE":
            if p == "/order":
                oid = (body or {}).get("orderID") if isinstance(body, dict) else None
                return self._trip("cancel_ms", lambda: ex.cancel(oid), "cancel")
            if p == "/orders":
                return self._trip("cancel_ms", lambda: self._cancel_many(body if isinstance(body, list) else []), "cancel")
            if p == "/cancel-all":
                return self._trip("cancel_ms", lambda: self._cancel_many([o.id for o in list(ex.live)]), "cancel")
            if p == "/cancel-market-orders":
                b = body if isinstance(body, dict) else {}
                cid, tok = str(b.get("market") or "").lower(), str(b.get("asset_id") or "")
                pick = [o.id for o in list(ex.live) if (not tok or o.token == tok) and (not cid or (o.market and o.market.cid.lower() == cid))]
                return self._trip("cancel_ms", lambda: self._cancel_many(pick), "cancel")
            if p in ("/auth/api-key", "/notifications", "/auth/readonly-api-key"):
                return self._trip("rest_ms", lambda: "OK")
            return None
        if method != "GET" and not p.startswith("/auth") and p != "/v1/heartbeats":
            return None
        if p.startswith("/data/order/"):
            oid = p.rsplit("/", 1)[1]
            return self._trip("rest_ms", lambda: (200, ex.order_json(oid)) if ex.order_json(oid) else (404, {"error": "order not found"}))
        if p == "/data/orders":
            def act():
                ex.advance()
                tok, cid, oid = q.get("asset_id"), str(q.get("market") or "").lower(), q.get("id")
                rows = [ex.order_json(o.id) for o in ex.live if (not tok or o.token == tok) and (not cid or (o.market and o.market.cid.lower() == cid))]
                rows = [r for r in rows if r and (not oid or r["id"] == oid)]
                return {"data": rows, "next_cursor": END, "limit": 500, "count": len(rows)}
            return self._trip("rest_ms", act)
        if p == "/data/trades":
            def act():
                after = q.get("after")
                rows = ex.trades_json(q.get("asset_id") or None, float(after) if after not in (None, "") else None)
                cid, tid, before = str(q.get("market") or "").lower(), q.get("id"), q.get("before")
                if cid:
                    rows = [r for r in rows if r["market"].lower() == cid]
                if tid:
                    rows = [r for r in rows if r["id"] == tid]
                if before not in (None, ""):
                    rows = [r for r in rows if float(r["match_time"]) <= float(before)]
                return {"data": rows, "next_cursor": END, "limit": 500, "count": len(rows)}
            return self._trip("rest_ms", act, "data_trades")
        if p in ("/balance-allowance", "/balance-allowance/update"):
            def act():
                big = str(2 ** 255)
                if str(q.get("asset_type", "COLLATERAL")).upper() == "CONDITIONAL":
                    ex.advance()
                    bal = ex.pos.get(str(q.get("token_id")), 0.0)
                else:
                    self.sim.balance_seen.append(self.sim.clock.now)
                    bal = ex.balance()
                return {"balance": str(int(round(max(0.0, bal) * 1e6))), "allowance": big, "allowances": {"0x" + "0" * 39 + "1": big}}
            return self._trip("rest_ms", act, "balance")
        if p in ("/auth/api-key", "/auth/derive-api-key") and method in ("POST", "GET"):
            return self._trip("rest_ms", lambda: dict(self.creds))
        if p in ("/auth/api-keys", "/auth/readonly-api-keys"):
            return self._trip("rest_ms", lambda: {"apiKeys": [self.creds["apiKey"]]})
        if p == "/auth/ban-status/closed-only":
            return self._trip("rest_ms", lambda: {"closed_only": False})
        if p == "/notifications":
            return self._trip("rest_ms", lambda: [])
        if p == "/order-scoring":
            return self._trip("rest_ms", lambda: {"scoring": False})
        if p == "/orders-scoring":
            return self._trip("rest_ms", lambda: {i: False for i in str(q.get("order_ids") or "").split(",") if i})
        if p == "/v1/heartbeats":
            return self._trip("rest_ms", lambda: {"heartbeat_id": "sim"})
        return None

    # ---------------------------------------------------------------- the public addresses the kit did not have before 2.0
    def public(self, method, path, q, body):
        """(status, payload) for a public CLOB address added in 2.0; None when it is not one of them."""
        sim, svc = self.sim, self.svc
        store, ex = sim.store, sim.exchange
        now = sim.clock.now
        p = path.rstrip("/") or "/"
        lag = float(svc.fcfg["rest_lag_ms"]) / 1000.0

        def book_of(token):
            bids, asks, _ = ex.book(str(token), now - lag)
            m = store.by_token.get(str(token), (None, None))[0]
            return m, bids, asks

        def book_json(token):
            m, bids, asks = book_of(token)
            return {"market": m.cid if m else "", "asset_id": str(token), "timestamp": str(int(now * 1000)), "hash": "sim",
                    "bids": [{"price": "%.4f" % a, "size": "%.2f" % b} for a, b in reversed(bids)],
                    "asks": [{"price": "%.4f" % a, "size": "%.2f" % b} for a, b in reversed(asks)],
                    "min_order_size": "5", "tick_size": "0.01", "neg_risk": False, "last_trade_price": last_price(token)[0]}

        def last_price(token):
            _, side = store.side(str(token))
            if side is None or not len(side.tt_ex):
                return "", ""
            i = int(__import__("numpy").searchsorted(side.tt_ex, int((now - lag) * 1e6), side="right")) - 1
            if i < 0:
                return "", ""
            return "%.4f" % float(side.tp[i]), ("BUY" if float(side.td[i]) > 0 else "SELL" if float(side.td[i]) < 0 else "")
        items = body if isinstance(body, list) else []
        if p == "/version":
            return 200, {"version": 2}
        if p == "/ok":
            return 200, "OK"
        if p == "/books" and method == "POST":
            return 200, [book_json(i.get("token_id")) for i in items if isinstance(i, dict)]
        if p == "/midpoints" and method == "POST":
            out = {}
            for i in items:
                _, bids, asks = book_of(i.get("token_id"))
                if bids and asks:
                    out[str(i.get("token_id"))] = "%.4f" % ((bids[0][0] + asks[0][0]) / 2)
            return 200, out
        if p == "/prices" and method == "POST":
            out = {}
            for i in items:
                _, bids, asks = book_of(i.get("token_id"))
                side = str(i.get("side", "BUY")).upper()
                lv = asks if (side == "SELL") == (str(svc.fcfg.get("price_buy", "bid")) != "ask") else bids
                if lv:
                    out.setdefault(str(i.get("token_id")), {})[side] = "%.4f" % lv[0][0]
            return 200, out
        if p == "/spreads" and method == "POST":
            out = {}
            for i in items:
                _, bids, asks = book_of(i.get("token_id"))
                if bids and asks:
                    out[str(i.get("token_id"))] = "%.4f" % (asks[0][0] - bids[0][0])
            return 200, out
        if p == "/last-trade-price":
            px, side = last_price(q.get("token_id", ""))
            return (200, {"price": px, "side": side}) if px else (404, {"error": "no trades yet for the requested token id"})
        if p == "/last-trades-prices" and method == "POST":
            out = []
            for i in items:
                px, side = last_price(i.get("token_id", ""))
                if px:
                    out.append({"token_id": str(i.get("token_id")), "price": px, "side": side})
            return 200, out
        if p.startswith("/markets-by-token/"):
            hit = store.by_token.get(p.rsplit("/", 1)[1])
            if not hit:
                return 404, {"error": "market not found"}
            m = hit[0]
            return 200, {"condition_id": m.cid, "primary_token_id": m.up, "secondary_token_id": m.down}
        return None

    # ---------------------------------------------------------------- the user socket
    def open(self, ws):
        h = UserSock(self, ws)
        self.user.add(h)
        return h

    def listen(self):
        if self.sim.exchange is not None and self.sim.exchange.listen is None:
            self.sim.exchange.listen = self.event
        self._watch_on()

    def _watch_on(self):
        """While a user socket is open and orders are resting, the exchange looks at them often enough for a fill's event
        to leave on time: a resting order is filled when the recorded trade happened, and its event is due user_feed_ms
        after that, so the look has to come sooner than that."""
        ex = self.sim.exchange
        if self._watching or ex is None or not ex.live or ex.listen is None:
            return
        self._watching = True
        lag = float(self.sim.cfg["latency"].get("user_feed_ms", 0.0)) / 1000.0
        self.sim.loop.call_later(min(0.010, max(0.001, lag / 2.0)), self._watch)

    def _watch(self):
        self._watching = False
        ex = self.sim.exchange
        if self.sim.stopping or not any(h.on and not h.ws.closed for h in self.user):
            return
        self.sim.free = True                           # (the exchange's own step: not the bot's work)
        ex.advance()
        self._watch_on()

    def _send(self, obj, cid, when):
        text = json.dumps([obj] if not isinstance(obj, list) else obj, separators=(",", ":"))
        lag = float(self.sim.cfg["latency"].get("user_feed_ms", 0.0)) / 1000.0

        def go():
            self.sim.free = True
            for h in list(self.user):
                if h.on and not h.ws.closed and (h.markets is None or not cid or cid.lower() in h.markets):
                    self.svc.send(h.ws, text, self.sim.clock.now)
                    self.svc.own_msgs += 1
        # user_feed_ms after it happened, and never before an event made earlier: they arrive in the order they happened
        at = self._sent_at = max(self.sim.clock.now, when + lag, self._sent_at)
        self._outbox.append((at, go))
        self.sim.loop.call_at(at, self._deliver)

    def _deliver(self):
        now = self.sim.clock.now
        while self._outbox and self._outbox[0][0] <= now + 1e-9:
            self._outbox.popleft()[1]()

    def event(self, what, x, more):
        """exchange.listen: an order rested / changed / was cancelled, or a trade was made."""
        ex, now = self.sim.exchange, self.sim.clock.now
        if not any(h.on for h in self.user):
            return
        if what == "order":
            o = x
            cid = o.market.cid if o.market else ""
            if more == "PLACEMENT":
                self._watch_on()
            self._send({"event_type": "order", "type": more, "id": o.id, "owner": self.creds["apiKey"], "market": cid, "asset_id": o.token,
                        "side": o.side, "order_owner": self.creds["apiKey"], "original_size": f"{o.shares:.6f}", "size_matched": f"{o.filled:.6f}",
                        "price": f"{o.price:.4f}", "outcome": o.outcome, "order_type": o.otype, "expiration": str(int(o.expiration)),
                        "associate_trades": [f["id"] for f in o.fills] or None,
                        # NEX's words: MATCHED for a taker that filled, or one that traded and had its rest cancelled
                        "status": "MATCHED" if o.status == "matched" else {"PLACEMENT": "LIVE", "CANCELLATION": "CANCELED"}.get(more, "LIVE"),
                        "created_at": str(int(o.t_send)), "timestamp": str(int(now * 1000))}, cid, now)
            return
        r, o = x, more
        cid = o.market.cid if o.market else ""
        st = r["chain"]

        def trade(status, at):
            rows = [t for t in ex.trades_json(r["token"]) if t["id"] == r["id"]]
            if rows:
                t = dict(rows[0])
            else:                                      # (the trade list shows it a little later: the event carries the same fields)
                g = r["parts"]
                size = sum(f["shares"] * w for f, w, _ in g)
                t = {"id": r["id"], "market": cid, "asset_id": r["token"], "side": o.side, "size": f"{size:.6f}",
                     "price": f"{g[0][0]['price']:.4f}", "outcome": o.outcome, "owner": self.creds["apiKey"],
                     "taker_order_id": o.id if r["taker"] else "", "maker_orders": [], "trader_side": "TAKER" if r["taker"] else "MAKER",
                     "match_time": str(int(r["t"])), "bucket_index": r["bucket"], "fee_rate_bps": "0", "transaction_hash": ""}
            t.update({"event_type": "trade", "type": "TRADE", "status": status, "last_update": str(int(at)), "timestamp": str(int(at * 1000)),
                      "trade_owner": self.creds["apiKey"]})
            return t
        self._send(trade("MATCHED", r["t"]), cid, r["show"])
        if not r["taker"]:                             # a resting order of ours was filled: its order event too
            self._send({"event_type": "order", "type": "UPDATE", "id": o.id, "owner": self.creds["apiKey"], "market": cid, "asset_id": o.token,
                        "side": o.side, "original_size": f"{o.shares:.6f}", "size_matched": f"{o.filled:.6f}", "price": f"{o.price:.4f}",
                        "outcome": o.outcome, "order_type": o.otype, "status": "MATCHED" if o.remaining() <= 1e-9 else "LIVE",
                        "associate_trades": [f["id"] for f in o.fills], "timestamp": str(int(r["t"] * 1000))}, cid, r["show"])
        loop = self.sim.loop
        for key, status in (("mined", "MINED"), ("confirmed", "CONFIRMED"), ("failed_at", "FAILED")):
            at = st.get(key)
            if at is not None and at > r["t"] and at < self.sim.t_stop and not (status == "MINED" and ex.nex):
                loop.call_at(max(at, now), lambda s_=status, a_=at: self._send(trade(s_, a_), cid, a_))


# ==== services
"""The far end of every connection the bot opens, fed from the recorded data on the simulated clock.

Sockets (open_socket picks the handler from the address):
  Binance   <symbol>@trade, @bookTicker, @kline_1m / @kline_5m (candles are built from the trades, as Binance builds them)
  Polymarket's book socket   a "book" message for every recorded book row of the tokens asked for, "last_trade_price" per trade
  Polymarket's price sockets the settlement price's ticks (ws-live-data) and, for a logged-in bot, the price stream with its
                             60-second average (ws-live-v2)
Requests (http): Gamma's market lists, the CLOB's book / price / time / market, Binance's candles, price and time, Telegram
(written down, never sent). Anything else is answered 404 and listed in the run's requests.csv.
Replay keeps one cursor per stream and hands the loop the next message in time order.
"""
import collections
import heapq
import json
import math
import re
import uuid

import numpy as np

from sim_clock import INF, day_of, iso
from sim_net import PING, PONG, _dumps
from fetch_data import SERIES

GAMMA, CLOB = "gamma-api.polymarket.com", "clob.polymarket.com"


class Handler:
    name = "silent"

    def __init__(self, svc, ws):
        self.svc, self.ws = svc, ws

    def on_send(self, ws, text):
        pass

    def on_close(self, ws):
        self.svc.socks[self.name].discard(ws)
        if not getattr(ws, "end_noted", False):       # sockets.csv: the moment the far end stopped serving it (once per socket)
            ws.end_noted = True
            self.svc.note_socket(self.name, "end", getattr(ws, "why_ended", "the bot closed it"), ws)


class TradeSock(Handler):
    name = "trade"


class QuoteSock(Handler):
    name = "quote"


class KlineSock(Handler):
    name = "kline"

    def __init__(self, svc, ws, interval):
        super().__init__(svc, ws)
        self.name = "kline_" + interval


class RtdsSock(Handler):
    name = "rtds"


class BoltSock(Handler):
    """Polymarket's price stream: login, subscribe, then the live price and its 60-second average."""
    name = "bolt"

    def __init__(self, svc, ws):
        super().__init__(svc, ws)
        self.chans = set()
        self.seq = 0

    def on_send(self, ws, text):
        try:
            msg = json.loads(text)
        except Exception:
            return
        op = msg.get("op")
        reply = self.svc.reply
        if op == "auth":
            reply(ws, {"op": "authed", "rid": msg.get("rid")})
        elif op == "subscribe":
            now_ms = int(self.svc.sim.clock.now * 1000)
            for sub in msg.get("subscriptions") or []:
                ch = str(sub.get("channel"))
                self.chans.add(ch)
                reply(ws, {"op": "subscribed", "rid": msg.get("rid"), "channel": ch, "provider": "chainlink"})
                pts = self.svc.oracle_recent(ch)
                self.svc.note_socket(self.name, "subscribed", ch, ws)
                self.seq += 1
                reply(ws, {"v": 1, "channel": ch, "seq": self.seq, "ts": now_ms, "snapshot": True,
                           "payload": {"symbol": self.svc.bolt_symbol, "source": "chainlink", "data": pts}})
        elif op == "ping":
            reply(ws, {"op": "pong"})


class BookSock(Handler):
    name = "book"

    def __init__(self, svc, ws):
        super().__init__(svc, ws)
        self.assets = set()
        self.opened = False                            # has its opening frame (the first whole list) come

    def on_send(self, ws, text):
        if not text or text[0] != "{":
            return
        try:
            msg = json.loads(text)
        except Exception:
            return
        ids = [str(a) for a in (msg.get("assets_ids") or [])]
        op = str(msg.get("operation") or "").lower()
        if msg.get("custom_feature_enabled"):        # the bot asks for best_bid_ask messages too (its inputs.top_of_book)
            ws.wants_top = self.svc.tops = True
        if op == "unsubscribe":
            for a in ids:
                self.assets.discard(a)
                self.svc.unsubscribe(a, ws)
            return
        first = not self.opened
        if not op:                                   # a frame with no "operation" names the whole list
            for a in list(self.assets):
                if a not in ids:
                    self.assets.discard(a)
                    self.svc.unsubscribe(a, ws)
            self.opened = True
        # (2.4) the books a frame brings. The opening frame: one for each id, unless it says "initial_dump": false (Polymarket's
        # documentation: that applies to the opening frame only). A later "subscribe": one for each id it adds, always. The
        # whole list sent AGAIN: one for each id it adds, or for every id in it (feeds.book_again = "all").
        dump = not (first and not op and msg.get("initial_dump") is False and self.svc.honour_dump)
        again = (not first) and (not op) and self.svc.book_again == "all"
        if ids and not getattr(self, "served", False):       # (2.4) sockets.csv: from this moment the connection is served (what
            self.served = True                               # the bot hears of the books: hearing.book_from_record)
            self.svc.note_socket(self.name, "subscribed", "its first list", ws)
        for a in ids:
            if a not in self.assets:
                self.assets.add(a)
                self.svc.subscribe(a, ws, dump)
            elif again:
                self.svc.subscribe(a, ws, True)
        if getattr(ws, "wants_top", False):          # (2.4) with the custom features on, the feed's market events come too
            self.svc.market_events_on()

    def on_close(self, ws):
        for a in list(self.assets):
            self.svc.unsubscribe(a, ws)
        super().on_close(ws)


# ---------------------------------------------------------------------------------------------- replay sources
class Inputs:
    """Every message handed to the bot's sockets, by feed: how old it was by its sender's own time stamp at that moment.
    f[feed] = [messages, stamped later than the hand-over, by at most (ms, negative), last hand-over (s), its stamp
    (ms), oldest (ms), counts by age, a half-octave each]. book[token] = (last hand-over, its stamp) of one book."""
    def __init__(self):
        self.f = {}
        self.book = {}

    def note(self, feed, t, stamp_ms):
        r = self.f.get(feed)
        if r is None:
            r = self.f[feed] = [0, 0, 0.0, 0.0, 0.0, 0.0, [0] * 48]
        age = t * 1000.0 - stamp_ms
        r[0] += 1
        r[3], r[4] = t, stamp_ms
        if age < 0.0:
            if age < -0.5:
                r[1] += 1
                if age < r[2]:
                    r[2] = age
            age = 0.0
        elif age > r[5]:
            r[5] = age
        r[6][min(47, int(age * age).bit_length())] += 1

    @staticmethod
    def _at(counts, share):
        """The age (ms) under which `share` of the messages were: the middle of the half-octave it falls in."""
        n, run = sum(counts), 0
        for b, c in enumerate(counts):
            run += c
            if run >= share * n and c:
                return 0.5 if b == 0 else round(2.0 ** ((b - 0.5) / 2.0), 1)
        return None

    def report(self, offsets):
        by = {}
        for feed, r in sorted(self.f.items()):
            mid, most = self._at(r[6], 0.5), self._at(r[6], 0.9)
            by[feed] = {"messages": r[0], "typical_age_ms_about": None if mid is None else min(mid, round(r[5], 1)),
                        "nine_in_ten_under_ms_about": None if most is None else min(most, round(r[5], 1)),
                        "oldest_ms": round(r[5], 1), "stamped_later_than_handed_over": r[1], "by_at_most_ms": round(abs(r[2]), 1)}
        early = {k: -v for k, v in offsets.items() if v < 0}
        return {"nothing_handed_over_before_it_was_recorded": not early,
                "handed_over_earlier_than_recorded_ms": early,      # a feed offset set below zero: your choice, said here
                "by_feed": by,
                "ages": "a message's age is the moment it was handed to the bot's socket minus its sender's own time stamp. "
                        "'stamped later than handed over' is the recorder's clock against the sender's (or an offset below zero): "
                        "the hand-over is never before the recording's own arrival time unless you set that"}


class Source:
    kind = "other"                                     # whose cost of the bot's time it is ([think])
    feed = None                                        # the name it is counted under in a run's summary (as kind when None)
    order = 0
    t_next = INF

    def fire(self):
        raise NotImplementedError


class BinanceSource(Source):
    """Binance trades, day after day; also keeps the 1m and 5m candles."""
    kind = "binance"
    feed = "Binance trades"
    order = 1
    CHUNK = 100_000

    def __init__(self, svc, t_from):
        self.svc, self.sim = svc, svc.sim
        self.off = float(svc.fcfg["binance_ms"]) / 1000.0
        self.day = day_of(t_from)
        self.t_from = t_from
        self.rows = None
        self.i = 0
        self.n_trades = 0
        self.arr = None
        self.pos = 0
        self.last_t = 0.0
        self._load_day(first=True)

    def warm(self, ks):
        """(2.4) [candles] warm: before the replay starts, the candle maker is run over the trades that reached Binance in
        the ten minutes before it (the candle in the making, and the one before, whole), with its regular pushes at their
        own moments and nobody listening. So at the start the two candles in the making, what has ended and what has
        gone out are what they would be had the replay been running all along. (feeds.jitter_ms is not drawn for these:
        a trade's place before or after the start goes by its recorded time, as the replay's own first trade does.)
        With candles.phase = "run" there are no pushes before the start: the candles in the making are filled, nothing
        is waiting to go out, and the first push sends them."""
        svc, store, t_from = self.svc, self.sim.store, self.t_from
        key = "t_rx" if svc.fcfg["use_receive_time"] else "t_ex"
        lo_t = math.floor(t_from / 300.0) * 300.0 - 300.0 - 5.0
        cut_lo, cut_hi = int((lo_t - self.off) * 1e6), int((t_from - self.off) * 1e6)
        t, px, qty, tms, bm, tid = [], [], [], [], [], []
        for day in dict.fromkeys((day_of(lo_t), day_of(t_from))):
            a = store.binance(day)
            if a is None or not len(a["t_rx"]):
                continue
            i0, i1 = int(np.searchsorted(a[key], cut_lo)), int(np.searchsorted(a[key], cut_hi))
            if i1 <= i0:
                continue
            t += (np.asarray(a[key][i0:i1], dtype=np.float64) / 1e6 + self.off).tolist()
            px += np.asarray(a["px"][i0:i1]).tolist()
            qty += np.asarray(a["qty"][i0:i1]).tolist()
            tms += (np.asarray(a["t_ex"][i0:i1]) // 1000).tolist()
            bm += np.asarray(a["bm"][i0:i1]).tolist()
            tid += (np.asarray(a["tid"][i0:i1]).tolist() if "tid" in a else [-1] * (i1 - i0))
        if t:
            t = np.maximum.accumulate(np.asarray(t, dtype=np.float64)).tolist()
        ticks = []
        if ks.clock:                                   # the pushes before the start: (lo_t, t_from), the one AT the start is the run's own
            k = math.floor((lo_t - ks.ph) / ks.every) + 1
            while k * ks.every + ks.ph < t_from - 1e-9:
                ticks.append(k * ks.every + ks.ph)
                k += 1
        j, nt = 0, len(ticks)
        for i in range(len(t)):
            while j < nt and ticks[j] < t[i]:          # (a trade at a push's own instant is in that push: the trades go first)
                ks.push(ticks[j], True)
                j += 1
            svc.kl1.add(tms[i], px[i], qty[i], not bm[i], tid[i])
            svc.kl5.add(tms[i], px[i], qty[i], not bm[i], tid[i])
            if svc.kline_now and (svc.kl1.closed or svc.kl5.closed):
                ks.push(t[i], False)
        while j < nt:
            ks.push(ticks[j], True)
            j += 1
        if not ks.clock:
            for kl in (svc.kl1, svc.kl5):
                kl.closed = []
                kl.dirty = kl.cur is not None
        return len(t)

    def _load_day(self, first=False):
        store = self.sim.store
        tries = 0
        while tries < 400:
            self.arr = store.binance(self.day)
            if self.arr is not None and len(self.arr["t_rx"]):
                key = "t_rx" if self.svc.fcfg["use_receive_time"] else "t_ex"
                self.pos = int(np.searchsorted(self.arr[key], int((self.t_from - self.off) * 1e6))) if first else 0
                if self._chunk():
                    return
            first = False
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            tries += 1
            if _day_start(self.day) > self.sim.t_stop:
                break
        self.t_next = INF

    def _chunk(self):
        a, lo = self.arr, self.pos
        hi = min(len(a["t_rx"]), lo + self.CHUNK)
        if hi <= lo:
            return False
        key = "t_rx" if self.svc.fcfg["use_receive_time"] else "t_ex"
        t = np.asarray(a[key][lo:hi], dtype=np.float64) / 1e6 + self.off
        jit = float(self.svc.fcfg["jitter_ms"]) / 1000.0
        if jit > 0:                                    # (2.4) each trade's own throw, by its time stamp (dice.py): the sweep's layout
            import sim_clock as dice                         # throws the same for the same trade
            t = t + dice.uniform(a[key][lo:hi], int(self.sim.cfg["run"]["seed"]), dice.BINANCE_TRADES) * jit
        t = np.maximum.accumulate(np.maximum(t, self.last_t))
        self.last_t = float(t[-1])
        tid = np.asarray(a["tid"][lo:hi]).tolist() if "tid" in a else None     # Binance's own trade ids, when recorded
        self.rows = (t.tolist(), np.asarray(a["px"][lo:hi]).tolist(), np.asarray(a["qty"][lo:hi]).tolist(),
                     (np.asarray(a["t_ex"][lo:hi]) // 1000).tolist(), np.asarray(a["bm"][lo:hi]).tolist(), tid)
        self.pos, self.i = hi, 0
        self.t_next = self.rows[0][0]
        return True

    def fire(self):
        t, px, qty, tms, bm, tid = self.rows
        i = self.i
        p, q, ms = px[i], qty[i], tms[i]
        svc = self.svc
        svc.last_spot = p
        taker_buys, one_id = not bm[i], (tid[i] if tid is not None else -1)
        svc.kl1.add(ms, p, q, taker_buys, one_id)
        svc.kl5.add(ms, p, q, taker_buys, one_id)
        if svc.taps:
            v = {"price": p, "qty": q, "buyer_is_maker": bool(bm[i]), "trade_time_ms": ms}
            for tap in svc.taps:
                tap("binance_trade", t[i], v)
        socks = svc.socks["trade"]
        if socks:
            self.n_trades += 1
            text = '{"e":"trade","E":%d,"s":"%s","t":%d,"p":"%.2f","q":"%.5f","T":%d,"m":%s,"M":true}' % (
                ms, svc.symbol, tid[i] if tid is not None and tid[i] >= 0 else self.n_trades, p, q, ms, "true" if bm[i] else "false")
            for ws in socks:
                svc.send(ws, text, t[i])
            svc.charge("binance")
            svc.inp.note("Binance trades", t[i], ms)
        elif t[i] >= self.sim.t0:
            svc.unheard[self.feed] += 1                # the bot had no trade socket open: as for real, it gets nothing
        if svc.kline_now and (svc.kl1.closed or svc.kl5.closed):
            svc.kline_src.push(t[i], False)            # candles.close_on = "trade": the closed candle goes out now
        i += 1
        if i < len(t):
            self.i, self.t_next = i, t[i]
        elif not self._chunk():
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            self._load_day()


class QuoteSource(Source):
    """Binance's best bid/ask, when the prepared data has it."""
    kind = "binance"
    feed = "Binance best bid/ask"
    order = 2
    CHUNK = 100_000

    def __init__(self, svc, t_from):
        self.svc, self.sim = svc, svc.sim
        self.off = float(svc.fcfg["binance_ms"]) / 1000.0
        self.day, self.t_from, self.pos, self.last_t, self.u = day_of(t_from), t_from, 0, 0.0, 0
        self._load(first=True)

    def _load(self, first=False):
        tries = 0
        while tries < 400:
            self.arr = self.sim.store.binance_q(self.day)
            if self.arr is not None and len(self.arr["t_rx"]):
                self.pos = int(np.searchsorted(self.arr["t_rx"], int((self.t_from - self.off) * 1e6))) if first else 0
                if self._chunk():
                    return
            first = False
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            tries += 1
            if _day_start(self.day) > self.sim.t_stop:
                break
        self.t_next = INF

    def _chunk(self):
        a, lo = self.arr, self.pos
        hi = min(len(a["t_rx"]), lo + self.CHUNK)
        if hi <= lo:
            return False
        t = np.maximum.accumulate(np.maximum(np.asarray(a["t_rx"][lo:hi], dtype=np.float64) / 1e6 + self.off, self.last_t))
        self.last_t = float(t[-1])
        bq = np.nan_to_num(np.asarray(a["bq"][lo:hi], dtype=np.float64), nan=1.0).tolist() if "bq" in a else None
        aq = np.nan_to_num(np.asarray(a["aq"][lo:hi], dtype=np.float64), nan=1.0).tolist() if "aq" in a else None
        self.rows = (t.tolist(), np.asarray(a["bid"][lo:hi]).tolist(), np.asarray(a["ask"][lo:hi]).tolist(), bq, aq)
        self.own = (np.asarray(a["t_ex"][lo:hi]) // 1000).tolist()
        self.pos, self.i, self.t_next = hi, 0, float(t[0])
        return True

    def fire(self):
        t, bid, ask, bq, aq = self.rows
        i = self.i
        if self.svc.taps:
            v = {"bid": bid[i], "ask": ask[i], "bid_size": None if bq is None else bq[i], "ask_size": None if aq is None else aq[i]}
            for tap in self.svc.taps:
                tap("binance_quote", t[i], v)
        socks = self.svc.socks["quote"]
        if socks:
            self.u += 1
            if bq is None or aq is None:               # the sizes were not recorded: the bot is sent a size of 1
                text = '{"u":%d,"s":"%s","b":"%.2f","B":"1.00000","a":"%.2f","A":"1.00000"}' % (self.u, self.svc.symbol, bid[i], ask[i])
            else:
                text = '{"u":%d,"s":"%s","b":"%.2f","B":"%.5f","a":"%.2f","A":"%.5f"}' % (self.u, self.svc.symbol, bid[i], bq[i], ask[i], aq[i])
            for ws in socks:
                self.svc.send(ws, text, t[i])
            self.svc.charge("binance")
            self.svc.inp.note("Binance best bid/ask", t[i], self.own[i])
        elif t[i] >= self.sim.t0:
            self.svc.unheard[self.feed] += 1
        i += 1
        if i < len(t):
            self.i, self.t_next = i, t[i]
        elif not self._chunk():
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            self._load()


class Kline:
    """One interval's candle, kept from the trades the way Binance keeps it: by each trade's own time, not by when it
    reached us. A trade of a candle that has already ended (it arrives a few ms into the next one) goes into that
    candle while its last message has not gone out yet; it never starts that candle afresh."""
    GRACE_MS = 1000            # with no trade to open the next candle, this one ends this long after its time is up

    def __init__(self, interval_s, label, full=True):
        self.step = int(interval_s * 1000)
        self.label = label
        self.full = full           # candles.fields: every field Binance sends, or the ten the simulator sent up to 1.8
        self.cur = None            # [open_ms, o, h, l, c, v, first trade's ms, last trade's ms, trades, quote volume,
                                   #  takers' buys, their quote volume, first trade's id, last trade's id]
        self.closed = []           # candles that ended and were not sent yet
        self.dirty = False
        self.done = -1             # open_ms of the newest candle that has ended
        self.sent_open = None      # open_ms of the forming candle the bot was last sent, and of the newest closed one
        self.sent_closed = None
        self.sent_t = None         # when a candle message last went out

    @staticmethod
    def _into(c, ms, p, q, buy, tid):
        if p > c[2]:
            c[2] = p
        if p < c[3]:
            c[3] = p
        if ms >= c[7]:
            c[4], c[7], c[13] = p, ms, tid
        if ms < c[6]:
            c[1], c[6], c[12] = p, ms, tid
        c[5] += q
        c[8] += 1
        c[9] += p * q
        if buy:
            c[10] += q
            c[11] += p * q

    def add(self, ms, p, q, buy=False, tid=-1):
        k = ms - ms % self.step
        c = self.cur
        if c is not None and k == c[0]:
            self._into(c, ms, p, q, buy, tid)
            self.dirty = True
        elif k > self.done and (c is None or k > c[0]):
            if c is not None:
                self.end()
            self.cur = [k, p, p, p, p, q, ms, ms, 1, p * q, q if buy else 0.0, p * q if buy else 0.0, tid, tid]
            self.dirty = True
        else:                                              # late for a candle that has ended
            for old in self.closed:
                if old[0] == k:
                    self._into(old, ms, p, q, buy, tid)

    def end(self):
        self.closed.append(self.cur)
        self.done = self.cur[0]
        self.cur = None

    def text(self, c, closed, symbol, now_ms):
        if self.full:                                      # every field of Binance's own kline message, in its order
            return ('{"e":"kline","E":%d,"s":"%s","k":{"t":%d,"T":%d,"s":"%s","i":"%s","f":%d,"L":%d,"o":"%.2f","c":"%.2f",'
                    '"h":"%.2f","l":"%.2f","v":"%.5f","n":%d,"x":%s,"q":"%.8f","V":"%.5f","Q":"%.8f","B":"0"}}') % (
                now_ms, symbol, c[0], c[0] + self.step - 1, symbol, self.label, c[12], c[13], c[1], c[4], c[2], c[3], c[5], c[8],
                "true" if closed else "false", c[9], c[10], c[11])
        return ('{"e":"kline","E":%d,"s":"%s","k":{"t":%d,"T":%d,"s":"%s","i":"%s","o":"%.2f","c":"%.2f","h":"%.2f",'
                '"l":"%.2f","v":"%.5f","x":%s}}') % (now_ms, symbol, c[0], c[0] + self.step - 1, symbol, self.label, c[1], c[4],
                                                    c[2], c[3], c[5], "true" if closed else "false")


class KlineSource(Source):
    kind = "kline"
    feed = "Binance candles (made from the trades)"
    order = 3

    def __init__(self, svc, t_from):
        self.svc, self.sim = svc, svc.sim
        c = svc.sim.cfg["candles"]
        self.every = max(0.25, float(svc.fcfg["kline_every_s"]))
        self.close_s = max(0.0, float(c["close_ms"])) / 1000.0
        self.clock = str(c["phase"]) == "clock"
        if self.clock:             # the pushes sit on the clock: every `every` seconds from midnight, phase_ms later
            self.ph = float(c["phase_ms"]) / 1000.0
            self.k = math.floor((t_from - self.ph) / self.every) + 1
            if c.get("warm", True) and abs((self.k - 1) * self.every + self.ph - t_from) < 1e-9:
                self.k -= 1        # (2.4, warm) a run that starts on a push's own moment has that push (the warm-up ends before it)
            self.t_next = self.k * self.every + self.ph
        else:                      # (how it was up to 1.8: counted from where this run's replay starts)
            self.t_next = t_from + self.every

    def fire(self):
        now = self.t_next
        self.push(now, True)
        if self.clock:
            self.k += 1
            self.t_next = self.k * self.every + self.ph
        else:
            self.t_next = now + self.every

    def push(self, now, tick):
        """tick: one of the regular pushes (a candle whose time is up ends, the closed ones go out, then the forming one
        if it changed). Not a tick (candles.close_on = "trade"): only the closed ones, the moment a trade ended them."""
        svc = self.svc
        now_ms = int(now * 1000)
        for kl in (svc.kl1, svc.kl5):
            socks = svc.socks["kline_" + kl.label]
            c = kl.cur
            if tick and c is not None and now_ms >= c[0] + kl.step + kl.GRACE_MS:   # its time is up and no trade has opened the next one
                kl.end()
            held = []
            if kl.closed and self.close_s > 0:             # candles.close_ms: not before this long after its time was up
                held = [old for old in kl.closed if now < (old[0] + kl.step) / 1000.0 + self.close_s]
            if socks:
                for old in kl.closed:
                    if held and old in held:
                        continue
                    text = kl.text(old, True, svc.symbol, now_ms)
                    for ws in socks:
                        svc.send(ws, text, now)
                    svc.charge("kline")
                    svc.inp.note("Binance candles " + kl.label, now, old[0] + kl.step)
                    kl.sent_closed, kl.sent_t = old[0], now
                if tick and not held and kl.cur is not None and kl.dirty:
                    text = kl.text(kl.cur, False, svc.symbol, now_ms)
                    for ws in socks:
                        svc.send(ws, text, now)
                    svc.charge("kline")
                    svc.inp.note("Binance candles " + kl.label, now, kl.cur[7])
                    kl.sent_open, kl.sent_t = kl.cur[0], now
            kl.closed = held
            if tick and not held:
                kl.dirty = False


class OracleSource(Source):
    """The settlement price's ticks, to both price sockets."""
    kind = "oracle"
    feed = "settlement price"
    order = 0

    def __init__(self, svc, t_from):
        self.svc, self.sim = svc, svc.sim
        self.off = float(svc.fcfg["oracle_ms"]) / 1000.0
        self.day, self.t_from, self.pos, self.last_t = day_of(t_from - 180), t_from - 180, 0, 0.0
        self.win = float(svc.fcfg["twap_window_s"])
        self.buf = collections.deque()
        self.sum = 0.0
        self.seq = 0
        self._load(first=True)

    def _load(self, first=False):
        tries = 0
        while tries < 400:
            self.arr = self.sim.store.oracle(self.day)
            if self.arr is not None and len(self.arr["t_rx"]):
                self.pos = int(np.searchsorted(self.arr["t_rx"], int((self.t_from - self.off) * 1e6))) if first else 0
                a, lo = self.arr, self.pos
                if lo < len(a["t_rx"]):
                    t = np.maximum.accumulate(np.maximum(np.asarray(a["t_rx"][lo:], dtype=np.float64) / 1e6 + self.off, self.last_t))
                    self.last_t = float(t[-1])
                    self.rows = (t.tolist(), np.asarray(a["px"][lo:]).tolist(), (np.asarray(a["t_src"][lo:]) // 1000).tolist())
                    self.i, self.t_next = 0, float(t[0])
                    return
            first = False
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            tries += 1
            if _day_start(self.day) > self.sim.t_stop:
                break
        self.t_next = INF

    def fire(self):
        t, px, src = self.rows
        i = self.i
        p, ms = px[i], src[i]
        svc = self.svc
        buf = self.buf
        buf.append((ms, p))
        lim = ms - self.win * 1000.0
        while buf and buf[0][0] <= lim:
            buf.popleft()
        # (2.4) the mean of what is in the window, summed afresh and exactly (math.fsum): up to 2.3 a running sum, whose last
        # digits went by everything it had added and taken away since the run began. So the same window gives the same
        # average in any run, whenever it started, and the sweep's layout has the same number (features.settlement_prices)
        avg = math.fsum(x[1] for x in buf) / len(buf)
        svc.last_oracle = (ms, p)
        svc.oracle_hist.append((ms, p, avg))
        if len(svc.oracle_hist) > 400:
            svc.oracle_hist.popleft()
        now_ms = int(t[i] * 1000)
        if svc.taps:
            v = {"price": p, "source_time_ms": ms, "average": avg}
            for tap in svc.taps:
                tap("settlement_price", t[i], v)
        socks = svc.socks["rtds"]
        if socks:
            text = '{"topic":"crypto_prices_chainlink","type":"update","timestamp":%d,"payload":{"symbol":"%s","timestamp":%d,"value":%.8f}}' % (
                now_ms, svc.rtds_symbol, ms, p)
            for ws in socks:
                svc.send(ws, text, t[i])
            svc.charge("oracle")
        bolts = svc.socks["bolt"]
        if socks or bolts:
            svc.inp.note("settlement price", t[i], ms)
        if bolts:
            for ws in bolts:
                h = ws.handler
                if "price.crypto" in h.chans:
                    h.seq += 1
                    svc.send(ws, '{"v":1,"channel":"price.crypto","seq":%d,"ts":%d,"payload":{"symbol":"%s","source":"chainlink","timestamp":%d,"value":%.8f,"full_accuracy_value":"%.8f"}}' % (
                        h.seq, now_ms, svc.bolt_symbol, ms, p, p), t[i])
                if "price.crypto.twap" in h.chans:
                    h.seq += 1
                    svc.send(ws, '{"v":1,"channel":"price.crypto.twap","seq":%d,"ts":%d,"payload":{"symbol":"%s","source":"chainlink","window_seconds":60,"timestamp":%d,"value":%.8f,"full_accuracy_value":"%.8f"}}' % (
                        h.seq, now_ms, svc.bolt_symbol, ms, avg, avg), t[i])
            svc.charge("oracle")
        if not socks and not bolts and t[i] >= self.sim.t0:
            svc.unheard[self.feed] += 1
        i += 1
        if i < len(t):
            self.i, self.t_next = i, t[i]
        else:
            self.day = day_of(_day_start(self.day) + 86400 + 1)
            self._load()


class MarketSource(Source):
    """One token's book rows and trades, to the sockets that asked for it.

    feeds.book_as says in what shape a recorded book change reaches the bot. "books": the whole book at every change
    (the recording holds the book after each change, and this hands it over as it is). "changes": as Polymarket sends
    it: the whole book when the bot asks and after a trade, and otherwise a price_change message with only the prices
    whose size changed, each with the best bid and ask. The bot's book is the same either way at every moment; the
    work it does per message is not, and neither is the part of its code that runs.

    reaction.footprint: the book the bot is sent holds its own orders. The exchange writes down what they did to this
    token's book (exchange._note); this feed takes those notes in as late as the feed itself is behind Polymarket's
    clock, and from then on every book and change it sends is the recorded one with the bot's orders in it: what
    they took is gone (for as long as an order of the bot's arriving now would find it gone), what rests is added,
    and where makers pulled back (reaction.pull_share) there is less. The bot's own trades are told as
    last_trade_price and followed by the whole book, as Polymarket does after any trade. A token the bot's orders
    never touched goes out exactly as recorded, by the same code as before."""
    kind = "book"
    feed = "Polymarket books and trades"
    order = 5

    def __init__(self, svc, token, market, side, o):
        self.svc, self.sim = svc, svc.sim
        self.token, self.market, self.side = token, market, side
        self.socks = set()
        want = int(svc.fcfg["book_levels"] or 0)        # 0: every price the prepared data has
        self.levels = max(1, min(want, side.levels or 1) if want > 0 else (side.levels or 1))
        self.exact = getattr(side.bs, "dtype", None) == np.float64       # 8-byte data: sizes go out as recorded
        self.changes = str(svc.fcfg.get("book_as", "changes")) != "books"
        self.sent = None                               # the book row the sockets hold (None: none of them holds one)
        self.whole = False                             # the next book row goes out as a whole book whatever the sockets hold
        self.top = None                                # the best bid and ask last sent as a best_bid_ask message
        self.react = bool(self.sim.cfg["reaction"]["footprint"])
        self.fp, self.mine, self.pull = {}, {}, {}     # the exchange's notes this feed has taken in: taken, resting, pulled back
        self.fpi = 0                                   # how far into the exchange's notes for this token
        self.held = None                               # the (bids, asks) the sockets hold when that is not simply row `sent`
        self.poked = None
        self.share = float(self.sim.cfg["exchange"]["take_share"])
        self.forget = float(self.sim.cfg["exchange"]["impact_forget_s"])
        off = float(svc.fcfg["book_ms"]) / 1000.0
        self.lag = off                                 # how far this feed is behind Polymarket's own clock (as of its last row)
        key_b, key_t = ("bt_rx", "tt_rx") if svc.fcfg["use_receive_time"] else ("bt_ex", "tt_ex")
        tb = np.asarray(getattr(side, key_b), dtype=np.float64) / 1e6 + off
        tt = np.asarray(getattr(side, key_t), dtype=np.float64) / 1e6 + off
        gap = float(svc.fcfg.get("book_coalesce_ms", 0.0) or 0.0) / 1000.0
        rows = np.arange(len(tb))
        if gap > 0 and len(tb) > 1:
            bucket = np.floor(tb / gap)
            keep = np.r_[bucket[1:] != bucket[:-1], True]
            rows, tb = rows[keep], tb[keep]
        times = np.r_[tb, tt]
        kinds = np.r_[np.zeros(len(tb), np.int8), np.ones(len(tt), np.int8)]
        idx = np.r_[rows, np.arange(len(tt))]
        order = np.argsort(times, kind="stable")
        times = np.maximum.accumulate(times[order]) if len(order) else times
        self.times, self.kinds, self.idx = times.tolist(), kinds[order].tolist(), idx[order].tolist()
        self.i = int(np.searchsorted(times, self.sim.clock.now, side="right")) if len(times) else 0
        self.t_next = self.times[self.i] if self.i < len(self.times) else INF
        # (2.4) has the top of this book been past the tick limits before now (svc.tick_of, the tick_size_change event)
        t_small = first_small_tick(side, bool(svc.fcfg["use_receive_time"]), off)
        self.small_tick, self.small_tick_at = t_small <= self.sim.clock.now, t_small
        self.pre = '{"event_type":"book","asset_id":"%s","market":"%s",' % (token, market.cid)
        self.pre_t = '{"event_type":"last_trade_price","asset_id":"%s","market":"%s","fee_rate_bps":"0",' % (token, market.cid)
        self.pre_c = '{"market":"%s","price_changes":[' % market.cid
        self.pre_b = '{"event_type":"best_bid_ask","market":"%s","asset_id":"%s",' % (market.cid, token)
        self.lv = ('{"price":"%.4f","size":"%.12g"}' if self.exact else '{"price":"%.4f","size":"%.2f"}')
        self.ch = ('{"asset_id":"' + token + '","price":"%.4f","size":"' + ("%.12g" if self.exact else "%.2f")
                   + '","side":"%s","hash":"c%d","best_bid":"%s","best_ask":"%s"}')
        self.ch_head = '{"asset_id":"' + token + '",'
        self.seqn, self.epoch_n = 0, -1                # (2.1) this token's sequence counter, and the publisher's epoch it counts in
        # (2.2) feeds.changes_per = "market": one message per change with its mirror on the other outcome, one counter per market
        self.mkt = str(svc.fcfg.get("changes_per", "token")).lower() == "market"
        self.other = market.down if token == market.up else market.up

    def stamp(self, text, t, asked=False):
        """(2.1) A book message as Polymarket's feed stamps it: the hash emptied from feeds.hash_empty_from on; and with
        feeds.seq on, "epoch" and "seq" on every price_changes entry and on a whole book that follows a trade (never on the
        book a socket gets when it asks: asked). A publisher restart since this token's last message: its counter is back
        to 0 (the next change is 1)."""
        svc = self.svc
        if t >= svc.hash_empty:
            text = HASH.sub('"hash":""', text)
        if not svc.seq_on(t):
            return text
        n, ep = svc.epoch_at(t)
        if self.mkt:                                   # (2.2) one counter per market: a whole book carries its latest number
            mf = svc.market_feed(self.market.cid, n)
            self.epoch_n = n
            if (asked and not svc.seq_snap) or (not asked and not svc.seq_books):
                return text
            return '%s"epoch":"%s","seq":%d,%s' % (self.pre, ep, mf[1], text[len(self.pre):])
        if n != self.epoch_n:
            self.epoch_n, self.seqn = n, 0
        if text.startswith(self.pre):                  # a whole book
            if (asked and not svc.seq_snap) or (not asked and not svc.seq_books):
                return text
            return '%s"epoch":"%s","seq":%d,%s' % (self.pre, ep, self.seqn, text[len(self.pre):])
        parts = text.split(self.ch_head)
        out = [parts[0]]
        for part in parts[1:]:
            self.seqn += 1
            out.append('%s"epoch":"%s","seq":%d,%s' % (self.ch_head, ep, self.seqn, part))
        return "".join(out)

    def _own_ms(self, row):
        """Polymarket's own time stamp on a book row, in ms (the message carries it; the bot's delay log reads it)."""
        return int(self.side.bt_ex[row]) // 1000

    def book_text(self, row, t_ms):
        s, L, lv = self.side, self.levels, self.lv
        bp, bs = s.bp[row, :L].tolist(), s.bs[row, :L].tolist()
        ap, as_ = s.ap[row, :L].tolist(), s.as_[row, :L].tolist()
        bids = ",".join(lv % (p, z) for p, z in zip(bp, bs) if p == p and z > 0)
        asks = ",".join(lv % (p, z) for p, z in zip(ap, as_) if p == p and z > 0)
        return '%s"timestamp":"%d","hash":"s%d","bids":[%s],"asks":[%s]}' % (self.pre, t_ms, row, bids, asks)

    def _tops(self, row):
        """(best bid, best ask) of a row as Polymarket words them: "0" and "1" where a side is empty."""
        s = self.side
        b, a = float(s.bp[row, 0]), float(s.ap[row, 0])
        return ("%.4g" % b if b == b and s.bs[row, 0] > 0 else "0"), ("%.4g" % a if a == a and s.as_[row, 0] > 0 else "1")

    def change_text(self, old, row, t_ms):
        """A price_change message: the prices whose size is not what it was in row `old` (0: the price is gone).
        None when nothing in the levels kept is different."""
        s, L = self.side, self.levels
        bb, ba = self._tops(row)
        out = []
        for P, Z, name in ((s.bp, s.bs, "BUY"), (s.ap, s.as_, "SELL")):
            was = {p: z for p, z in zip(P[old, :L].tolist(), Z[old, :L].tolist()) if p == p and z > 0}
            now = {p: z for p, z in zip(P[row, :L].tolist(), Z[row, :L].tolist()) if p == p and z > 0}
            for p, z in now.items():
                if was.get(p) != z:
                    out.append(self.ch % (p, z, name, row, bb, ba))
            for p in was:
                if p not in now:
                    out.append(self.ch % (p, 0.0, name, row, bb, ba))
        if not out:
            return None
        return '%s%s],"timestamp":"%d","event_type":"price_change"}' % (self.pre_c, ",".join(out), t_ms)

    def top_text(self, row, t_ms):
        """A best_bid_ask message when the top of the book is not what was last sent (sockets that asked for them)."""
        top = self._tops(row)
        if top == self.top:
            return None
        self.top = top
        return '%s"best_bid":"%s","best_ask":"%s","spread":"%.4g","timestamp":"%d"}' % (
            self.pre_b, top[0], top[1], max(0.0, float(top[1]) - float(top[0])), t_ms)

    # --- reaction.footprint: the bot's own orders in the book it is sent
    def _catch_up(self, as_of):
        """Takes in the exchange's notes for this token up to `as_of` (Polymarket's clock). Returns the bot's own trades
        among them: (when, price, side, size)."""
        ex = self.sim.exchange
        log = ex.shown.get(self.token) if ex is not None else None
        if not log or self.fpi >= len(log):
            return ()
        told, i = [], self.fpi
        while i < len(log) and log[i][0] <= as_of:
            e = log[i]
            what, key = e[1], e[2]
            if what == "take":
                self.fp[key] = e[3:6]                  # (taken so far, the size it was taken from, when)
            elif what == "forget":
                self.fp.pop(key, None)
            elif what == "rest":
                if e[3] > 1e-9:
                    self.mine[key] = e[3]
                else:
                    self.mine.pop(key, None)
            elif what == "pull":
                self.pull[key] = e[3:7]                # side -> (until, from price, to price, share)
            elif what == "trade":
                told.append((e[0], key[0], key[1], e[3]))
            i += 1
        self.fpi = i
        return told

    def _plain(self, row):
        """(bids, asks) of a recorded row as {price: size}."""
        s, L = self.side, self.levels
        return ({round(p, 4): z for p, z in zip(s.bp[row, :L].tolist(), s.bs[row, :L].tolist()) if p == p and z > 0},
                {round(p, 4): z for p, z in zip(s.ap[row, :L].tolist(), s.as_[row, :L].tolist()) if p == p and z > 0})

    def _shown(self, row, as_of):
        """A recorded row with the bot's own orders in it, as an order of the bot's arriving at `as_of` would find it
        (the exchange's own rule, exchange._avail, without its side effects), plus what the bot itself rests."""
        bids, asks = self._plain(row)
        self._orders_in(bids, asks, self, as_of, False)
        if self.mkt:                                   # (2.2) one book, two views: what the bot's orders did to the other outcome shows here too
            oth = self.svc.sources.get(self.other)
            if oth is not None and (oth.fp or oth.mine or oth.pull):
                self._orders_in(bids, asks, oth, as_of, True)
        return bids, asks

    def _orders_in(self, bids, asks, src, as_of, mirror):
        """The bot's own orders as `src` has taken them in (taken, pulled back, resting), put into (bids, asks). mirror: they
        are the other outcome's: a level of its bids at p is a level of these asks at 1 - p, and the other way round."""
        flip = (lambda p: round(1.0 - p, 4)) if mirror else (lambda p: p)
        side_of = (lambda sd: (asks if sd == "b" else bids)) if mirror else (lambda sd: (bids if sd == "b" else asks))
        for key, (qty, ref, when) in src.fp.items():
            d, q = side_of(key[1]), flip(key[0])
            z = d.get(q)
            if z is None or z * self.share > ref + 1e-9 or (self.forget > 0 and as_of - when >= self.forget):
                continue                               # the recorded level is gone, has grown since (refilled), or it was long ago
            z -= qty
            if z > 1e-9:
                d[q] = z
            else:
                del d[q]
        for sd, (until, lo, hi, share) in list(src.pull.items()):
            if as_of >= until:
                if not mirror:
                    del src.pull[sd]
                continue
            d = side_of(sd)
            lo_, hi_ = (flip(hi), flip(lo)) if mirror else (lo, hi)
            for p in list(d):
                if lo_ - 1e-6 <= p <= hi_ + 1e-6:
                    z = d[p] * (1.0 - share)
                    if z > 1e-9:
                        d[p] = z
                    else:
                        del d[p]
        for key, qty in src.mine.items():
            d, q = side_of(key[1]), flip(key[0])
            d[q] = d.get(q, 0.0) + qty

    # --- (2.2) feeds.changes_per = "market": one message per change, the change and its mirror, one number per market
    def _target(self, row, as_of):
        """This token's book at a recorded row as the feed shows it now: the row, with the bot's own orders in it (both
        outcomes': it is one book)."""
        oth = self.svc.sources.get(self.other)
        if self.react and (self.fp or self.mine or self.pull or (oth is not None and (oth.fp or oth.mine or oth.pull))):
            return self._shown(row, as_of)
        return self._plain(row)

    @staticmethod
    def _changes(was, now):
        """[(price, size, "BUY" | "SELL")]: the levels whose size is not what it was (0: gone), bids first."""
        out = []
        for w, n, name in ((was[0], now[0], "BUY"), (was[1], now[1], "SELL")):
            for p, z in n.items():
                if w.get(p) != z:
                    out.append((p, z, name))
            for p in w:
                if p not in n:
                    out.append((p, 0.0, name))
        return out

    def _entry(self, p, z, name, row, tops, ep, n, t):
        text = self.ch % (p, z, name, row, tops[0], tops[1])
        if ep is not None:
            text = '%s"epoch":"%s","seq":%d,%s' % (self.ch_head, ep, n, text[len(self.ch_head):])
        return HASH.sub('"hash":""', text) if t >= self.svc.hash_empty else text

    def _send_market(self, book, row, t_ms, t, whole, before=()):
        """One change of this token's book, as Polymarket's feed tells it: the levels that changed, each with its mirror on
        the other outcome under the same number, in one price_change message per socket (a socket gets the entries of
        the outcomes it asked for). whole: this token's own sockets get the whole book instead (after a trade, after
        the publisher restarted), numbered after the changes; the other outcome still gets its mirrors.
        before: messages for this token's sockets that go first (the bot's own trades). -> were there changes"""
        svc = self.svc
        was = self.held
        ch = self._changes(was, book) if was is not None else []
        self.held = book
        oth = svc.sources.get(self.other)
        if oth is not None and (not oth.socks or oth.held is None or not oth.mkt):
            oth = None                                 # nobody holds a book of the other outcome: nothing to tell there
        seq = svc.seq_on(t)
        ep = None
        nums = [0] * len(ch)
        if seq:
            n_ep, ep = svc.epoch_at(t)
            mf = svc.market_feed(self.market.cid, n_ep)
            for i in range(len(ch)):
                mf[1] += 1
                nums[i] = mf[1]
        if oth is not None:
            for p, z, name in ch:                      # the mirror: the same size at 1 - p on the other side of the other outcome
                d = oth.held[1] if name == "BUY" else oth.held[0]
                q = round(1.0 - p, 4)
                if z > 0:
                    d[q] = z
                else:
                    d.pop(q, None)
        mine, theirs = [], []
        if ch and not whole:
            tops = self._tops_of(book)
            mine = [self._entry(p, z, name, row, tops, ep, nums[i], t) for i, (p, z, name) in enumerate(ch)]
            if oth is not None:
                tops_o = oth._tops_of(oth.held)
                theirs = [oth._entry(round(1.0 - p, 4), z, "SELL" if name == "BUY" else "BUY", row, tops_o, ep, nums[i], t)
                          for i, (p, z, name) in enumerate(ch)]
        if oth is not None and ch:
            svc.inp.book[oth.token] = (t, t_ms)
        if seq and (mine or whole):
            self.epoch_n = n_ep
        tail = '],"timestamp":"%d","event_type":"price_change"}' % t_ms
        book_text = book_o = None
        if whole:                                      # after a trade (or a restart) Polymarket sends the book: of both outcomes
            book_text = self._book_of(book, row, t_ms)
            if svc.stamps:
                book_text = self.stamp(book_text, t)
            if oth is not None and (ch or oth.whole):
                book_o = oth._book_of(oth.held, oth.sent if oth.sent is not None else row, t_ms)
                if svc.stamps:
                    book_o = oth.stamp(book_o, t)
                oth.whole = False                      # (its own next row then changes nothing more)
        top = self._top_of(book, t_ms) if svc.tops else None
        top_o = oth._top_of(oth.held, t_ms) if (svc.tops and oth is not None and (theirs or book_o is not None)) else None
        both = None
        socks = set(self.socks) | (set(oth.socks) if oth is not None else set())
        for ws in (sorted(socks, key=lambda w: getattr(w, "sock_no", 0)) if len(socks) > 1 else socks):      # (in the order they were opened)
            a, b = ws in self.socks, (oth is not None and ws in oth.socks)
            if a:
                for text in before:
                    svc.send(ws, text, t)
                if book_text is not None:
                    svc.send(ws, book_text, t)
            if b and book_o is not None:
                svc.send(ws, book_o, t)
            if a and b and mine and theirs:
                if both is None:                       # the change, then its mirror
                    both = self.pre_c + ",".join(x for pair in zip(mine, theirs) for x in pair) + tail
                text = both
            elif a and mine:
                text = self.pre_c + ",".join(mine) + tail
            elif b and theirs:
                text = self.pre_c + ",".join(theirs) + tail
            else:
                text = None
            if text is not None and not svc.lost(ws, t):
                svc.send(ws, text, t)
            if a and top is not None and getattr(ws, "wants_top", False):
                svc.send(ws, top, t, True)
            if b and top_o is not None and getattr(ws, "wants_top", False):
                svc.send(ws, top_o, t, True)
        if svc.feed_log is not None and oth is not None and (theirs or book_o is not None):       # record.feed_csv: the other outcome's
            oth._log("book" if book_o is not None else "change", "mirror", oth._tops_of(oth.held))   # holders are told too
        if svc.audit and oth is not None:              # record.feed_audit: one book, two views
            svc.audit_n += 1
            mine_b, mine_a = self.held
            if ({round(1.0 - p, 4): z for p, z in mine_b.items()} != oth.held[1]
                    or {round(1.0 - p, 4): z for p, z in mine_a.items()} != oth.held[0]):
                svc.audit_bad += 1
        return bool(ch)

    def _book_of(self, book, row, t_ms):
        lv = self.lv
        bids = ",".join(lv % (p, z) for p, z in sorted(book[0].items(), reverse=True))
        asks = ",".join(lv % (p, z) for p, z in sorted(book[1].items()))
        return '%s"timestamp":"%d","hash":"s%d","bids":[%s],"asks":[%s]}' % (self.pre, t_ms, row, bids, asks)

    @staticmethod
    def _tops_of(book):
        return ("%.4g" % max(book[0]) if book[0] else "0"), ("%.4g" % min(book[1]) if book[1] else "1")

    def _diff(self, was, now, row, t_ms):
        """A price_change message from one (bids, asks) to another; None when they are the same."""
        bb, ba = self._tops_of(now)
        out = []
        for w, n, name in ((was[0], now[0], "BUY"), (was[1], now[1], "SELL")):
            for p, z in n.items():
                if w.get(p) != z:
                    out.append(self.ch % (p, z, name, row, bb, ba))
            for p in w:
                if p not in n:
                    out.append(self.ch % (p, 0.0, name, row, bb, ba))
        if not out:
            return None
        return '%s%s],"timestamp":"%d","event_type":"price_change"}' % (self.pre_c, ",".join(out), t_ms)

    def _top_of(self, book, t_ms):
        top = self._tops_of(book)
        if top == self.top:
            return None
        self.top = top
        return '%s"best_bid":"%s","best_ask":"%s","spread":"%.4g","timestamp":"%d"}' % (
            self.pre_b, top[0], top[1], max(0.0, float(top[1]) - float(top[0])), t_ms)

    def _trade_texts(self, told):
        """The bot's own trades as Polymarket's feed tells any trade."""
        fmt = '%s"price":"%.4f","size":"' + ("%.12g" if self.exact else "%.2f") + '","side":"%s","timestamp":"%d"}'
        return [fmt % (self.pre_t, p, q, "BUY" if sd == "a" else "SELL", int(t * 1000)) for t, p, sd, q in told]

    def sync(self):
        """The bot's own order has just changed this book: its sockets are told now, the feed's own delay after it
        happened, as Polymarket's feed would tell them: its trades and then the whole book, or the changed prices."""
        self.sim.free = True
        self.poked = None
        if not self.socks or self.sent is None or not self.times:
            return                                     # nobody holds a book of it (a socket that asks later gets it in its first book)
        svc, now = self.svc, self.sim.clock.now
        as_of = now - self.lag
        if self.mkt:
            told = self._catch_up(as_of)
            texts = self._trade_texts(told)
            whole = bool(told or self.whole)
            self.whole = False
            if self.held is None:
                self.held = self._plain(self.sent)
            changed = self._send_market(self._target(self.sent, as_of), self.sent, int(as_of * 1000), now, whole, texts)
            if svc.feed_log is not None:
                for e_ in told:
                    self._log("own_trade", "sync", (e_[1], e_[3]))
                if whole or changed:
                    self._log("book" if whole else "change", "sync", self._tops_of(self.held))
            if changed or texts or whole:
                svc.own_msgs += len(texts) + 1
            svc.charge("book")
            return
        was = self.held if self.held is not None else self._plain(self.sent)
        told = self._catch_up(as_of)
        book = self._shown(self.sent, as_of)
        t_ms = int(as_of * 1000)
        texts = self._trade_texts(told)
        if told or self.whole:
            texts.append(self._book_of(book, self.sent, t_ms))
            self.whole = False
        else:
            text = self._diff(was, book, self.sent, t_ms)
            if text is not None:
                texts.append(text)
        self.held = book if (self.fp or self.mine or self.pull) else None
        top = self._top_of(book, t_ms) if svc.tops else None
        if not texts and top is None:
            return
        svc.own_msgs += len(texts)
        for ws in self.socks:
            for text in texts:
                svc.send(ws, text, now)
            if top is not None and getattr(ws, "wants_top", False):
                svc.send(ws, top, now, True)
        if svc.feed_log is not None:
            for e_ in told:
                self._log("own_trade", "sync", (e_[1], e_[3]))
            if len(texts) > len(told):
                self._log("book" if (told or texts[-1].startswith(self.pre)) else "change", "sync", self._tops_of(book))
        svc.charge("book")

    def _log(self, kind, why, ab):
        """record.feed_csv: one message of this token's feed to the bot."""
        self.svc.feed_log.append((self.sim.clock.now, self.market.slug, "UP" if self.token == self.market.up else "DOWN", kind, why, ab[0], ab[1]))

    @staticmethod
    def _tops_text(text):
        """(best bid, best ask) of a whole-book message's own text, as words ("0" and "1" where a side is empty)."""
        try:
            d = json.loads(text)
            b, a = [float(x["price"]) for x in d.get("bids", [])], [float(x["price"]) for x in d.get("asks", [])]
            return ("%.4g" % max(b) if b else "0"), ("%.4g" % min(a) if a else "1")
        except Exception:
            return "", ""

    def _past_limits(self, k):
        """Is the top of book row k past Polymarket's tick limits (an ask under 0.04, a bid over 0.96)?"""
        s = self.side
        a = float(s.ap[k, 0])
        if 0.0 < a < 0.04 - 1e-9:
            return True
        return bool(s.levels) and float(s.bp[k, 0]) > 0.96 + 1e-9

    def snapshot(self, ws):
        """The book in force now, to a socket that has just asked for this token."""
        s = self.side
        key = s.bt_rx if self.svc.fcfg["use_receive_time"] else s.bt_ex
        now = self.sim.clock.now - float(self.svc.fcfg["book_ms"]) / 1000.0
        row = int(np.searchsorted(key, int(now * 1e6), side="right")) - 1
        if row >= 0 and self.mkt:                      # (2.2) the book the other sockets hold (or, for the first, the row in force)
            as_of = self.sim.clock.now - self.lag
            if self.sent is None or self.held is None or len(self.socks) <= 1:      # (2.4: or no other socket holds one any more)
                if self.react and self.sim.exchange is not None:
                    self._catch_up(as_of)
                self.held = None
                self.held, self.sent, self.whole = self._target(row, as_of), row, False
            text = self._book_of(self.held, self.sent, int(self.sim.clock.now * 1000))
            if self.svc.stamps:
                text = self.stamp(text, self.sim.clock.now, asked=True)
            self.svc.send(ws, text, self.sim.clock.now)
            self.svc.charge("book")                    # (2.4) the book a socket asks for is a message the bot works through too
            if self.svc.feed_log is not None:
                self._log("book", "asked", self._tops_of(self.held))
            return
        if row >= 0:
            ex = self.sim.exchange
            if self.react and ex is not None and (self.fp or self.mine or self.pull or self.held is not None or self.token in ex.shown):
                as_of = self.sim.clock.now - self.lag
                self._catch_up(as_of)
                text = self._book_of(self._shown(row, as_of), row, int(self.sim.clock.now * 1000))
            else:
                text = self.book_text(row, int(self.sim.clock.now * 1000))
            if self.svc.stamps:
                text = self.stamp(text, self.sim.clock.now, asked=True)
            self.svc.send(ws, text, self.sim.clock.now)
            self.svc.charge("book")
            if self.svc.feed_log is not None:
                self._log("book", "asked", self._tops_text(text))
            if self.sent is None or len(self.socks) <= 1:
                # the first to hold a book of it, or (2.4) the only one that still does (every socket that held one was let
                # go of and this one is back): changes are counted from this book
                self.sent, self.whole = row, False
                self.held = self._shown(row, self.sim.clock.now - self.lag) if (self.react and (self.fp or self.mine or self.pull)) else None
            elif row != self.sent:                     # the others hold another row: the next one goes to all as a whole book
                self.whole = True

    def fire(self):
        i = self.i
        if self.svc.taps:
            k, s = self.idx[i], self.side
            out = "UP" if self.token == self.market.up else "DOWN"
            if self.kinds[i] == 0:                     # v["book"]() gives (bids, asks) of this row; the best prices are at hand
                v = {"slug": self.market.slug, "outcome": out, "best_bid": float(s.bp[k, 0]), "best_ask": float(s.ap[k, 0]),
                     "book": (lambda s=s, k=k: s.book(k))}
                what = "book"
            else:
                td = int(s.td[k])
                v = {"slug": self.market.slug, "outcome": out, "price": float(s.tp[k]), "size": float(s.ts[k]),
                     "side": "SELL" if td < 0 else "BUY" if td > 0 else ""}
                what = "market_trade"
            for tap in self.svc.taps:
                tap(what, self.times[i], v)
        if self.socks:
            k, t, svc = self.idx[i], self.times[i], self.svc
            top = None
            told = ()
            if self.kinds[i] == 0:
                own = self._own_ms(k)
                svc.inp.note("Polymarket books", t, own)
                svc.inp.book[self.token] = (t, own)
                if self.react and self.sim.exchange is not None:
                    self.lag = min(5.0, max(0.0, t - own / 1000.0))     # this row's own delay behind Polymarket's clock
                    if self.sim.exchange.live:
                        self.sim.exchange.advance()    # the bot rests orders: what this moment did to them is in the notes
                    told = self._catch_up(t - self.lag)
                if self.mkt:                           # (2.2) one message per change, with its mirror on the other outcome
                    whole = bool(told) or self.whole or self.sent is None or self.held is None or (svc.stamps and svc.restarted(self, t))
                    before = self._trade_texts(told) if told else ()
                    svc.own_msgs += len(before)
                    if self.held is None and self.sent is not None:
                        self.held = self._plain(self.sent)
                    changed = self._send_market(self._target(k, t - self.lag), k, own, t, whole, before)
                    if svc.feed_log is not None:
                        for e_ in told:
                            self._log("own_trade", "row", (e_[1], e_[3]))
                        if whole or changed:
                            self._log("book" if whole else "change", "row", self._tops_of(self.held))
                    self.sent, self.whole = k, False
                    if not changed and not whole:
                        svc.unchanged += 1
                    svc.charge("book")
                    i += 1
                    self.i = i
                    if i < len(self.times):
                        self.t_next = self.times[i]
                    else:
                        self.t_next = INF
                        self.times = self.kinds = self.idx = ()
                        if self.svc.sources.get(self.token) is self:
                            del self.svc.sources[self.token]
                    return
                if self.react and (self.fp or self.mine or self.pull or self.held is not None or told):
                    book = self._shown(k, t - self.lag)                 # the bot's own orders are in this book
                    if told:
                        self.whole = True              # its own trades are told first, and a whole book follows a trade
                    if self.changes and self.sent is not None and not self.whole:
                        text = self._diff(self.held if self.held is not None else self._plain(self.sent), book, k, own)
                        if text is None:
                            svc.unchanged += 1
                    else:
                        text = self._book_of(book, k, own)
                    self.held = book if (self.fp or self.mine or self.pull) else None
                    self.sent, self.whole = k, False
                    if svc.tops:
                        top = self._top_of(book, own)
                else:
                    if self.changes and self.sent is not None and not self.whole:
                        text = self.change_text(self.sent, k, own)
                        if text is None:
                            svc.unchanged += 1         # a recorded row that changes nothing in the prices kept
                    else:
                        text = self.book_text(k, own)
                    self.sent, self.whole = k, False
                    if svc.tops:                       # some socket asked for best_bid_ask messages
                        top = self.top_text(k, own)
            else:
                s = self.side
                td = int(s.td[k])
                text = ('%s"price":"%.4f","size":"' + ("%.12g" if self.exact else "%.2f") + '","side":"%s","timestamp":"%d"}') % (
                    self.pre_t, float(s.tp[k]), float(s.ts[k]), "SELL" if td < 0 else "BUY", int(s.tt_ex[k]) // 1000)
                self.whole = True                      # Polymarket sends the whole book after a trade
                svc.inp.note("Polymarket trades", t, int(s.tt_ex[k]) // 1000)
            if text is not None and self.kinds[i] == 0 and svc.stamps:
                if svc.restarted(self, t):             # the publisher restarted since this token's last message: its whole book comes
                    text = (self._book_of(book, k, own) if (self.react and (self.fp or self.mine or self.pull or self.held is not None or told))
                            else self.book_text(k, own))
                text = self.stamp(text, t)
            mine = self._trade_texts(told) if told else ()
            svc.own_msgs += len(mine)
            change = text is not None and self.kinds[i] == 0 and svc.losing and text.startswith(self.pre_c)
            for ws in (sorted(self.socks, key=lambda w: getattr(w, "sock_no", 0)) if change else self.socks):
                for own_trade in mine:
                    svc.send(ws, own_trade, t)
                if text is not None and not (change and svc.lost(ws, t)):
                    svc.send(ws, text, t)
                if top is not None and getattr(ws, "wants_top", False):
                    svc.send(ws, top, t, True)
            if svc.feed_log is not None:
                for e_ in told:
                    self._log("own_trade", "row", (e_[1], e_[3]))
                if text is not None:
                    if self.kinds[i] == 0:
                        self._log("change" if text.startswith(self.pre_c) else "book", "row",
                                  self._tops_of(self.held) if self.held is not None else self._tops(k))
                    else:
                        self._log("trade", "row", (float(self.side.tp[k]), float(self.side.ts[k])))
            svc.charge("book")
            if self.kinds[i] == 0 and not self.small_tick and svc.tick_events and self._past_limits(k):
                # (2.4) the top of this book is past the limits for the first time: the market's tick is 0.001 from here
                self.small_tick, self.small_tick_at = True, t
                svc.small_tick[self.token] = t
                text_t = ('{"event_type":"tick_size_change","asset_id":"%s","market":"%s","old_tick_size":"0.01","new_tick_size":"0.001",'
                          '"timestamp":"%d"}') % (self.token, self.market.cid, int(t * 1000))
                for ws in self.socks:
                    svc.send(ws, text_t, t)
                svc.charge("book")
                svc.feed_events["tick_size_change"] += 1
        else:
            self.sent, self.whole, self.held = None, True, None     # nobody holds a book of it any more
            self.svc.unheard[self.feed] += 1           # the bot had let go of this token: as for real, it gets nothing
        i += 1
        self.i = i
        if i < len(self.times):
            self.t_next = self.times[i]
        else:                                          # this token's recording is over: let go of it (a week holds 1,300 of them)
            self.t_next = INF
            self.times = self.kinds = self.idx = ()
            if self.svc.sources.get(self.token) is self:
                del self.svc.sources[self.token]


HASH = re.compile(r'"hash":"[sc]\d+"')
ASSET_NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP", "HYPE": "Hyperliquid", "DOGE": "Dogecoin", "BNB": "BNB"}
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
_TITLES = {}


def title_of(m):
    """A market's title as Polymarket writes it: "Bitcoin Up or Down - May 2, 6:30AM-6:45AM ET" (the window on New York's
    clock, the minutes always written). The catalog's own (a question or title kept from the recording) when it has one;
    with no time zone data on this machine the window's start in UTC, as before 2.2."""
    hit = _TITLES.get(m.slug)
    if hit is not None:
        return hit
    own = m.extra.get("question") or m.extra.get("title")
    if own:
        text = str(own)
    else:
        try:
            import datetime as dt
            import zoneinfo
            z = zoneinfo.ZoneInfo("America/New_York")
            a, b = dt.datetime.fromtimestamp(m.start, z), dt.datetime.fromtimestamp(m.end, z)
            say = lambda d: f"{d.hour % 12 or 12}:{d.minute:02d}{'AM' if d.hour < 12 else 'PM'}"
            text = f"{ASSET_NAMES.get(m.asset, m.asset)} Up or Down - {_MONTHS[a.month - 1]} {a.day}, {say(a)}-{say(b)} ET"
        except Exception:
            text = f"{m.asset} Up or Down - {iso(m.start)}"
    if len(_TITLES) > 5000:
        _TITLES.clear()
    _TITLES[m.slug] = text
    return text


class ChainSock(Handler):
    """(2.4) The bot's websocket to a Polygon node (JSON-RPC): calls answered from the chain's price feed (chainfeed.py),
    subscriptions to logs served as a node serves them. What the bot sends takes effect [chainlink] answer_ms later and
    the answer is back then (svc.defer)."""
    name = "chain"

    def __init__(self, svc, ws):
        super().__init__(svc, ws)
        self.subs = {}                                 # subscription id -> its filter (None: not a logs subscription)
        self.proxy = None                              # the address the bot reads the feed at (its eth_call's "to")

    def on_send(self, ws, text):
        try:
            msg = json.loads(text)
        except Exception:
            return
        many = isinstance(msg, list)
        out = [self.svc.chain_rpc(m, self, ws) for m in (msg if many else [msg]) if isinstance(m, dict)]
        out = [o for o in out if o is not None]
        if out:
            self.svc.reply(ws, out if many else out[0], kind="chain")

    def on_close(self, ws):
        self.subs.clear()
        super().on_close(ws)


class ChainSource(Source):
    """(2.4) The feed's answers reaching the nodes: each one's AnswerUpdated log goes to the subscriptions whose filter
    takes it, the moment a node has its block ([chainlink] seen_ms after the block's own time)."""
    kind = "chain"
    feed = "the chain's price feed (answers on Polygon)"
    order = 4

    def __init__(self, svc, feed, now):
        self.svc, self.cf = svc, feed
        self.i = int(np.searchsorted(feed.t_seen, now, side="right"))
        self.t_next = float(feed.t_seen[self.i]) if self.i < len(feed.t_seen) else INF

    def fire(self):
        svc, cf, i = self.svc, self.cf, self.i
        now = svc.sim.clock.now
        for ws in list(svc.socks["chain"]):
            h = ws.handler
            for sid, flt in list(getattr(h, "subs", {}).items()):
                if flt is None:
                    continue
                addr = flt.get("address") if isinstance(flt, dict) else None
                log = cf.log(i, h.proxy or (addr if isinstance(addr, str) else None))
                if cf.matches(flt, log):
                    svc.send(ws, _dumps({"jsonrpc": "2.0", "method": "eth_subscription", "params": {"subscription": sid, "result": log}}), now)
                    svc.charge("chain")
                    svc.chain_stats["logs_sent"] += 1
                    svc.chain_got(now, "log", float(cf.ans[i]), int(cf.rid[i]))
                else:
                    svc.chain_stats["logs_a_filter_did_not_take"] += 1
        self.i = i + 1
        self.t_next = float(cf.t_seen[self.i]) if self.i < len(cf.t_seen) else INF


def first_small_tick(side, receive_time=True, off=0.0):
    """store.first_small_tick, as the feed sends it: `off` (feeds.book_ms) later."""
    from fetch_data import first_small_tick as _first
    return _first(side, receive_time) + off


class MarketEvents(Source):
    """(2.4) The market channel's events about markets, sent to the sockets that asked for the custom features
    (custom_feature_enabled, as the 17 Dec bot's inputs.top_of_book does): new_market when Polymarket makes a market,
    market_resolved when it has a market's result. Only the markets of the data are known here: the real feed tells of
    every market Polymarket makes or resolves.
      new_market       feeds.new_market_s before the market's start; -1 (as it comes): the moment the recording first has
                       a book row of it (by then it existed: the recording does not hold when it was made); 0: not sent
      market_resolved  when the simulated Polymarket has its result (exchange.resolve_s after its end), to every such
                       socket (feeds.resolved_to = "all") or to those that follow one of its tokens ("subscribed")"""
    kind = "book"
    feed = "Polymarket market events (new_market, market_resolved)"
    order = 5
    AHEAD = 3600.0

    def __init__(self, svc):
        self.svc, self.sim = svc, svc.sim
        self.heap, self.n = [], 0
        ms = [m for tf in sorted(svc.sim.store.by_tf) for m in svc.sim.store.by_tf[tf]]
        self.ms = sorted(ms, key=lambda m: (m.start, m.slug))
        self.j = 0
        self._extend(self.sim.clock.now)
        self._next()

    def _extend(self, now):
        svc, ex = self.svc, self.sim.exchange
        while self.j < len(self.ms) and self.ms[self.j].start <= now + self.AHEAD:
            m = self.ms[self.j]
            self.j += 1
            lead = svc.ev_new
            if lead:
                if lead > 0:
                    t_new = m.start - lead
                else:
                    z = self.sim.store.market_data(m.slug)
                    firsts = [float((s.bt_rx if svc.fcfg["use_receive_time"] else s.bt_ex)[0]) / 1e6 for s in ((z["u"], z["d"]) if z is not None else ()) if s is not None and s.n]
                    t_new = (min(firsts) + float(svc.fcfg["book_ms"]) / 1000.0) if firsts else None
                if t_new is not None and t_new > now:
                    self.n += 1
                    heapq.heappush(self.heap, (t_new, self.n, "new_market", m))
            if svc.ev_resolved and ex is not None:
                t_res = ex.resolve_time(m)
                if t_res > now:
                    self.n += 1
                    heapq.heappush(self.heap, (t_res, self.n, "market_resolved", m))
        self.t_more = (self.ms[self.j].start - self.AHEAD) if self.j < len(self.ms) else INF

    def _next(self):
        self.t_next = min(self.heap[0][0] if self.heap else INF, self.t_more)

    def fire(self):
        svc, now = self.svc, self.sim.clock.now
        if now >= self.t_more:
            self._extend(now)
        while self.heap and self.heap[0][0] <= now:
            _, _, what, m = heapq.heappop(self.heap)
            base = {"event_type": what, "id": str(m.id), "question": title_of(m), "market": m.cid, "slug": m.slug,
                    "assets_ids": [m.up, m.down], "outcomes": ["Up", "Down"], "timestamp": str(int(now * 1000))}
            if what == "new_market":
                base["description"] = ""
                socks = [ws for ws in svc.socks["book"] if getattr(ws, "wants_top", False)]
            else:
                w = self.sim.exchange.winner(m)
                base["winning_asset_id"] = m.up if w == "UP" else m.down if w == "DOWN" else ""
                base["winning_outcome"] = "Up" if w == "UP" else "Down" if w == "DOWN" else ""
                socks = [ws for ws in svc.socks["book"] if getattr(ws, "wants_top", False)
                         and (svc.ev_resolved_to == "all" or (m.up in getattr(ws.handler, "assets", ())) or (m.down in getattr(ws.handler, "assets", ())))]
            if socks:
                text = _dumps(base)
                for ws in socks:
                    svc.send(ws, text, now)
                svc.charge("book")
                svc.feed_events[what] += 1
            else:
                svc.feed_events[what + " (no socket with the custom features " + ("was open" if what == "new_market" or svc.ev_resolved_to == "all" else "followed the market") + " then)"] += 1
        self._next()


class Deferred(Source):
    """(2.4) feeds.reply_ms: the bot's own messages on their way to the far end (svc.defer)."""
    kind = "other"
    feed = "the bot's own socket messages reaching the far end (feeds.reply_ms)"
    order = -1                                         # (at one instant: before what the feed sends then)

    def __init__(self, svc):
        self.svc, self.q, self.t_next = svc, collections.deque(), INF

    def push(self, ws, data, at):
        at = max(at, self.q[-1][0]) if self.q else at
        self.q.append((at, ws, data))
        if len(self.q) == 1:
            self.t_next = at
            self.svc.replay.add(self)

    def fire(self):
        _, ws, data = self.q.popleft()
        h = ws.handler
        if h is not None and not ws.closed:
            self.kind = {"trade": "binance", "quote": "binance", "book": "book", "bolt": "oracle", "rtds": "oracle", "chain": "chain"}.get(
                h.name, "kline" if h.name.startswith("kline") else "other")
            self.svc.far_end(ws, data)
        self.t_next = self.q[0][0] if self.q else INF


class Beat(Source):
    """(2.4) One timed step of the simulator's own that is no recorded message: a socket's ping on its way, a pong, the
    socket library's ping and pong timers. Played from the replay at its moment like a message: outside the bot's loop
    and its timers, so it changes nothing about the order the bot's own timers run in."""
    kind = "other"
    feed = "pings and pongs"
    order = 20                                         # (at one instant: after what the feeds send then)

    def __init__(self, t, fn, args):
        self.t_next, self.fn, self.args = t, fn, args

    def cancel(self):
        self.fn = None

    def fire(self):
        fn, self.fn, self.t_next = self.fn, None, INF
        if fn is None:
            return False
        return fn(*self.args)


class Later(Source):
    """One connection's own path: its messages are handed over later than their recorded arrival. feeds.address_ms: an
    address that much further away; feeds.connection_ms: the second (third ...) connection the bot keeps open to one feed
    is that much behind the first; feeds.path_spread_ms: an extra that wanders between 0 and that, drawn for this
    connection alone (paths.py: so two connections get the two copies of a message apart, and which is first changes
    over time). The texts of one message arrive together, and a connection's messages stay in order. (The recording has one arrival per
    message. Which of two connections is first is not in it, so they get each message at the same moment unless told.)
    The bot's work for a message is counted when it arrives here: in full for the copy that arrives first, as a copy
    (think.copy_us) for each later one."""
    kind = "other"
    feed = "copies on a connection's own path (feeds.address_ms, connection_ms, path_spread_ms)"
    order = 9

    def __init__(self, svc, ws, path, kind="other"):
        self.svc, self.ws, self.path, self.q = svc, ws, path, collections.deque()
        self.lag, self.kind, self.base = path.lag, kind, kind
        self.last, self.paid_mid = -INF, None

    def push(self, text, t, mid=None, top=False, free=False, own=None):
        """free: the far end's own answer to something the bot sent (svc.reply): no work is counted for it here (the bot
        works through it in the stretch it arrives in), and it is no copy of anything. own (2.4): a frame counted as a
        kind of its own ("pong": a ping, a pong: think.pong_us)."""
        at = max(t + self.path.extra(t), self.last)    # (paths.py: a path never lets a message overtake the one before)
        self.last = at
        self.q.append((at, text, mid, top, free, own))
        if len(self.q) == 1:
            self.t_next = self.q[0][0]
            self.svc.replay.add(self)

    def fire(self):
        _, text, mid, top, free, own = self.q.popleft()
        self.ws.feed(text)
        svc = self.svc
        fn = svc.sim.fit_n
        if own:
            us = svc.think.get(own + "_us", 0.0)
            self.kind = "other"
            fn[own] = fn.get(own, 0) + 1
        elif free:
            us = 0.0
            self.kind = self.base
        elif top:
            us = svc.top_us
            self.kind = self.base + "_top"             # (a top-of-book message by itself: speed.bot_work_us_here "book_top")
            fn[self.kind] = fn.get(self.kind, 0) + 1
        elif mid is None or mid != self.paid_mid:       # the first text of a message on this connection
            self.paid_mid = mid
            first = mid is None or mid not in svc.paid
            if mid is not None:
                svc.pay(mid)
            svc.copies[self.base][0 if first else 1] += 1
            us = svc.think[self.base + "_us"] if first else svc.copy_us.get(self.base, 0.0)
            # (what woke the bot, for the record of its work and for what its work took here: a copy is counted apart, so a
            # run with the copies apart measures a copy's cost by itself: summary.json speed.bot_work_us_here "book_copy")
            self.kind = self.base if first else self.base + "_copy"
            fn[self.kind] = fn.get(self.kind, 0) + 1
        else:
            us = 0.0
        if us:
            svc.sim.cost(us)
        self.t_next = self.q[0][0] if self.q else INF


def _day_start(day):
    import datetime as dt
    return dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()


class Replay:
    def __init__(self):
        self.heap = []
        self.n = 0
        self.fired = 0
        self.by = collections.Counter()                # messages played, by feed
        self.last_kind = "other"

    def add(self, src):
        if src.t_next < INF:
            self.n += 1
            heapq.heappush(self.heap, (src.t_next, src.order, self.n, src))

    def peek(self):
        return self.heap[0][0] if self.heap else INF

    def step(self):
        t, _, _, src = heapq.heappop(self.heap)
        if src.fire() is not False:                    # (False, 2.4: one of the simulator's own timed steps: no message)
            self.fired += 1
            self.by[src.feed or src.kind] += 1
            self.last_kind = src.kind
        if src.t_next < INF:
            self.n += 1
            heapq.heappush(self.heap, (src.t_next, src.order, self.n, src))


# ---------------------------------------------------------------------------------------------- the services
class Services:
    def __init__(self, sim):
        self.sim = sim
        self.fcfg = sim.cfg["feeds"]
        self.think = sim.cfg["think"] if sim.cfg["think"]["mode"] == "fixed" else collections.defaultdict(float)
        # (2.4) a further copy of a message (a second connection to the same feed), and a top-of-book message
        fixed_ = sim.cfg["think"]["mode"] == "fixed"
        cu_ = sim.cfg["think"].get("copy_us") or {}
        self.copy_us = {k: (float(cu_.get(k, sim.cfg["think"].get(k + "_us", 0.0)) or 0.0) if fixed_ else 0.0)
                        for k in ("binance", "book", "kline", "oracle", "chain", "hl", "other")}
        self.top_us = float(sim.cfg["think"].get("top_us", 0.0) or 0.0) if fixed_ else 0.0
        self.mid, self.paid, self.now_socks, self.now_tops = 0, {}, set(), 0
        self.copies = collections.defaultdict(lambda: [0, 0])      # by feed kind: [first copies, further copies] that came on a path of their own
        self.path_spread = max(0.0, float(self.fcfg.get("path_spread_ms", 0.0) or 0.0)) / 1000.0
        self.conn_lag = [max(0.0, float(x)) / 1000.0 for x in (self.fcfg.get("connection_ms") or [])]
        self.path_wander = max(float(self.fcfg.get("path_wander_s", 1.0) or 1.0), 2.0 * self.path_spread, 1e-3)
        self.path_n = collections.Counter()
        self.sock_paths = []                           # every connection opened: (feed, its number, how many were open, its fixed lag, when, the socket)
        self.symbol = str(sim.cfg["bot"]["symbol"]).upper()
        asset = self.symbol.replace("USDT", "").replace("USD", "").lower()
        self.asset = asset.upper()
        self.rtds_symbol, self.bolt_symbol = f"{asset}/usd", f"{asset}usd"
        self.socks = collections.defaultdict(set)
        self.replay = Replay()
        self.np_rng = np.random.default_rng(int(sim.cfg["run"]["seed"]) + 77)
        full = str(sim.cfg["candles"]["fields"]) == "full"
        self.kl1, self.kl5 = Kline(60, "1m", full), Kline(300, "5m", full)
        self.kline_now = str(sim.cfg["candles"]["close_on"]) == "trade"      # a closed candle goes out when a trade ends it
        self.kline_src = None
        self.inp = Inputs()                           # how old every message was when it was handed over (summary: inputs)
        self.last_spot = None
        self.last_oracle = None
        self.oracle_hist = collections.deque()
        self.sock_log, self.sock_n = [], 0            # record.sockets_csv: (when, socket, event, why, its number)
        self.bolt_opens = 0                            # (2.4) price-stream connections the far end has taken so far
        # (2.4) record.feed_csv: every message the book feed handed the bot: (when, slug, outcome, kind, why, a, b) with
        # (a, b) the best bid and ask of the book it holds after it, or a trade's price and size
        self.feed_log = [] if sim.cfg["record"].get("feed_csv") else None
        # (2.4) frames that are no messages: the far end's pings, the pongs to the bot's own, the text PONG ([connections])
        self.frames = collections.Counter()
        self.text_pong = {str(x).lower() for x in (sim.cfg["connections"].get("text_pong") or [])}
        self.sources = {}
        self.telegram = []
        self.taps = []                                # plug-ins' tick(): called with every recorded message as it is played
        self.tops = False                             # some socket asked Polymarket for best_bid_ask messages
        self.unchanged = 0                            # feeds.book_as = "changes": recorded book rows that changed nothing kept
        # (2.1) the market feed's stamps: sequence numbers (feeds.seq) and the emptied hash (feeds.hash_empty_from)
        from sim_clock import parse_time as _pt
        mode = self.fcfg.get("seq", "auto")
        mode = mode.strip().lower() if isinstance(mode, str) else bool(mode)
        nex = _pt(str(sim.cfg["exchange"]["nex_from"]))
        self.seq_from = nex if mode == "auto" else (-INF if mode in (True, "true", "on", "yes") else INF)
        self.seq_books = bool(self.fcfg.get("seq_on_books", True))
        he = str(self.fcfg.get("hash_empty_from", "") or "").strip()
        self.hash_empty = _pt(he) if he else INF
        self.restarts = sorted(_pt(str(x)) for x in (self.fcfg.get("seq_restarts") or []))
        self.stamps = self.seq_from < INF or self.hash_empty < INF
        self._epochs = {}
        # (2.2) numbered snapshots, one counter per market (feeds.changes_per = "market"), lost price_change messages
        self.seq_snap = bool(self.fcfg.get("seq_on_snapshot", False))
        self.mfeeds = {}                              # market -> [the publisher's epoch its counter counts in, the counter]
        self.lose_share = max(0.0, min(1.0, float(self.fcfg.get("seq_lose_share", 0.0) or 0.0)))
        self.lose_at = sorted(_pt(str(x)) for x in (self.fcfg.get("seq_lose_at") or []))
        self.losing = self.lose_share > 0 or bool(self.lose_at)
        self.lose_rng = __import__("random").Random(f"{self.sim.seed}:feed loss")
        self.lost_n = 0
        self.audit = bool((self.sim.cfg.get("record") or {}).get("feed_audit", False))
        self.audit_n = self.audit_bad = 0
        self.lags = {str(k).lower(): float(v) / 1000.0 for k, v in (self.fcfg.get("address_ms") or {}).items() if float(v) > 0}
        self.reply_lags = {str(k).lower(): float(v) / 1000.0 for k, v in (self.fcfg.get("reply_ms") or {}).items() if float(v) > 0}
        self.deferred = None
        # (2.4) the market channel's other events, and what a subscription frame brings
        self.book_again = str(self.fcfg.get("book_again", "new")).lower()
        self.honour_dump = bool(self.fcfg.get("initial_dump", True))
        self.tick_events = bool(self.fcfg.get("tick_events", True))
        self.ev_new = float(self.fcfg.get("new_market_s", -1.0) or 0.0)
        self.ev_resolved = bool(self.fcfg.get("resolved_events", True))
        self.ev_resolved_to = str(self.fcfg.get("resolved_to", "subscribed")).lower()
        self.small_tick, self.market_events, self.feed_events = {}, None, collections.Counter()
        ck_ = sim.cfg.get("chainlink") or {}
        self.chain, self.chain_stats, self.chain_rows = None, collections.Counter(), []
        self.chain_hosts = [str(h).lower() for h in (ck_.get("hosts") or []) if str(h).strip()]
        self.chain_on = str(ck_.get("socket", "auto")) != "off"
        self.chain_http = bool(ck_.get("http", True)) and self.chain_on
        self.chain_answer_s = max(0.0, float(ck_.get("answer_ms", 0.0) or 0.0)) / 1000.0
        self.unheard = collections.Counter()          # recorded messages that found no socket of the bot's open, by feed
        self.early = collections.Counter()            # books the bot asked for before the prepared data has them
        self.unknown = collections.Counter()
        self.n_http = collections.Counter()
        self.own_msgs = 0                             # reaction.footprint: messages the feed sent about the bot's own orders
        self.extra_routes = None                      # (2.0) a bot's adapter may answer addresses the kit does not know
        self.hl = None                                # (2.0) Hyperliquid's API, when the data folder has Hyperliquid data ([hl])
        self.hl_venue = None                          # ... and its simulated exchange ([hl_venue])
        pass  # ClobApi integrated in this module
        self.clob = ClobApi(self)                     # (2.0) Polymarket's CLOB over HTTP for any client, and the user socket

    def start(self, t_from):
        trades_ = BinanceSource(self, t_from)
        self.replay.add(trades_)
        if self.fcfg["binance_quotes"]:
            self.replay.add(QuoteSource(self, t_from))
        self.kline_src = KlineSource(self, t_from)
        self.replay.add(self.kline_src)
        if self.sim.cfg["candles"].get("warm", True):  # (2.4) the candles in the making hold the trades of before the start
            trades_.warm(self.kline_src)
        self.replay.add(OracleSource(self, t_from))
        # Hyperliquid feed/venue stripped (not used by GTD-main)

    # --- sockets
    def connect_s(self, url):
        return 0.05

    def note_socket(self, name, event, why="", ws=None):
        """sockets.csv (record.sockets_csv): what happened to one of the bot's sockets and when: open, subscribed (the
        price stream: the channel, whose recent points go out with it), end (the far end stopped serving it, and why),
        refused (a connection the far end did not take, and why). n: the socket's number, in the order they were opened."""
        if ws is not None and not hasattr(ws, "sock_no"):
            self.sock_n += 1
            ws.sock_no = self.sock_n
        self.sock_log.append((self.sim.clock.now, name, event, why, getattr(ws, "sock_no", 0) if ws is not None else 0))

    @staticmethod
    def kind_of(url):
        """The name of the socket an address is for: "trade", "quote", "kline_1m", "book", "bolt", "rtds", or "silent"."""
        u = str(url).lower()
        if "hyperliquid" in u:
            return "hl"
        if u.split("?")[0].rstrip("/").endswith("/ws/user"):
            return "user"
        if "@trade" in u or "@aggtrade" in u:
            return "trade"
        if "@bookticker" in u:
            return "quote"
        if "@kline_" in u:
            return "kline_" + u.rsplit("@kline_", 1)[1].split("/")[0].split("?")[0]
        if "ws-subscriptions-clob" in u or u.rstrip("/").endswith("/ws/market"):
            return "book"
        if "ws-live-v2" in u:
            return "bolt"
        if "ws-live-data" in u or "live-data" in u:
            return "rtds"
        return "silent"

    def open_socket(self, ws, extra_s=0.0):
        """extra_s: every message of this socket comes that much later still (it goes through a proxy: proxy.feed_ms)."""
        if self.sim._hang is not None:
            self.sim.gone()
        u = ws.url.lower()
        name = self.kind_of(u)
        if name == "trade":
            h = TradeSock(self, ws)
        elif name == "quote":
            h = QuoteSock(self, ws)
        elif name.startswith("kline_"):
            h = KlineSock(self, ws, name[6:])
        elif name == "book":
            h = BookSock(self, ws)
        elif name == "bolt":
            h = BoltSock(self, ws)
            self.bolt_opens += 1                       # (2.4) connections.stream_waits: which loss of its socket a wait is of
        elif name == "rtds":
            h = RtdsSock(self, ws)
        elif name == "hl" and self.hl is not None:
            h = self.hl.open(ws)
        elif name == "user":
            h = self.clob.open(ws)
        elif self.chain_on and self.is_node(u):        # (2.4) a Polygon node: the chain's price feed
            self.chain_feed()
            h = ChainSock(self, ws)
            self.chain_stats["sockets_opened"] += 1
        else:
            self.unknown["socket " + (u.split("?")[0][:80] if not self.is_node(u) else "to a chain node (chainlink.socket is off)")] += 1
            h = Handler(self, ws)
        from sim_clock import addr_tag
        ws.addr_tag = tag = addr_tag(u)
        # how many connections to this feed AT THIS ADDRESS the bot has open already (feeds.connection_ms goes by it: which
        # of two addresses was reached first is a race of its own, and feeds.address_ms tells addresses apart)
        nth = sum(1 for w in self.socks[h.name] if getattr(w, "addr_tag", None) == tag)
        self.socks[h.name].add(ws)
        lag = max([v for k, v in self.lags.items() if k in u] or [0.0]) + float(extra_s or 0.0)
        if self.conn_lag:                              # (2.4) feeds.connection_ms: the n-th connection to one feed, later by this
            lag += self.conn_lag[min(nth, len(self.conn_lag) - 1)]
        kind = {"trade": "binance", "quote": "binance", "book": "book", "bolt": "oracle", "rtds": "oracle", "hl": "hl", "chain": "chain"}.get(
            h.name, "kline" if h.name.startswith("kline") else "other")
        self.path_n[(h.name, tag)] += 1                # (which connection to this address of this feed, counted from the run's start)
        ws.path_no = f"{tag}.{self.path_n[(h.name, tag)]}"
        # sockets.csv: with a path of its own in force, the open row says which path (its number, its fixed part): what a
        # replay needs to work out when the bot got each message (tog_sim/paths.py, features.py)
        ws.reply_s = max([v for k, v in self.reply_lags.items() if k in u] or [0.0])     # (2.4) feeds.reply_ms: an answer's round trip
        if h.name == "chain" and ws.reply_s <= 0:
            ws.reply_s = self.chain_answer_s           # ([chainlink] answer_ms, unless feeds.reply_ms names the node's address)
        own_path = lag > 0 or self.path_spread > 0 or getattr(h, "always_later", False)
        self.note_socket(h.name, "open", (f"path={ws.path_no};lag_ms={lag * 1000.0:.6g}" + (f";reply_ms={ws.reply_s * 1000.0:.6g}" if ws.reply_s > 0 else ""))
                         if own_path else "", ws)
        if own_path:
            from sim_clock import Path
            ws.later = Later(self, ws, Path(self.sim.seed, h.name, ws.path_no, lag, self.path_spread, self.path_wander), kind)
        else:
            ws.later = None
        self.sock_paths.append((h.name, ws.path_no, nth, round(lag, 9), self.sim.clock.now, ws))
        self.ping_start(ws, h.name)
        return h

    # --- (2.4) frames that are no messages: pings and pongs
    def after(self, when, fn, *args):
        """A step of the simulator's own at `when` (Beat): fn(*args) -> False when it handed the bot nothing."""
        b = Beat(when, fn, args)
        self.replay.add(b)
        return b

    def frame(self, ws, x, after_s=0.0):
        """A ping or a pong from the far end reaches one of the bot's sockets, after_s from now (a pong: the round trip,
        feeds.reply_ms), over that connection's own path like everything the far end sends. No message: the socket
        library reads it. The bot's time for it: think.pong_us."""
        if after_s > 0:
            self.after(self.sim.clock.now + after_s, self.frame, ws, x)
            return False
        if ws.closed or ws.dead:
            return False
        later = ws.later
        if later is not None:
            later.push(x, self.sim.clock.now, None, False, False, "pong")
            return False
        ws.feed(x)
        fn = self.sim.fit_n
        fn["pong"] = fn.get("pong", 0) + 1
        us = self.think.get("pong_us", 0.0)
        if us:
            self.sim.cost(us)
        return True

    def far_end(self, ws, data):
        """What the bot sent on a socket has reached the far end. The text PING of Polymarket's market and user channels
        is answered with the text PONG ([connections] text_pong); everything else is the socket's own handler's."""
        h = ws.handler
        if h is None:
            return
        if data == "PING" and h.name in self.text_pong:
            self.frames["text_pongs"] += 1
            return self.reply(ws, "PONG", kind="pong")
        h.on_send(ws, data)

    def ping_start(self, ws, name):
        """The far end's own pings ([connections]): Binance pings every connection every 20 s and closes one that has
        not answered for a minute; Polymarket's price stream pings every 25 s and closes one that missed two (code
        4002). The bot's socket library answers a ping when it READS it (aiohttp: inside receive()), so a bot that
        does not read a socket, or hangs, loses it."""
        c = self.sim.cfg["connections"]
        if name in ("trade", "quote") or name.startswith("kline"):
            every, rule = float(c.get("binance_ping_s", 0.0) or 0.0), ("for", float(c.get("binance_pong_s", 0.0) or 0.0), "binance: no pong for a minute", 1008)
        elif name == "bolt":
            every, rule = float(c.get("live_ping_s", 0.0) or 0.0), ("missed", int(c.get("live_pongs_missed", 0) or 0), "live-data: missed pongs (4002)", 4002)
        else:
            return
        if every > 0:
            self.after(self.sim.clock.now + every, self._ping, ws, every, rule)

    def _ping(self, ws, every, rule):
        if ws.closed or ws.dead:
            return False
        how, n, why, code = rule
        if how == "missed" and n > 0 and ws.unread >= n:
            return self._no_pong(ws, why, code)
        first = not ws.unread
        if first:
            ws.unread_since = self.sim.clock.now
        ws.unread += 1                                 # (the far end's count: pings it sent that have no pong yet)
        self.frames["pings_from_the_far_end"] += 1
        handed = self.frame(ws, PING)
        if how == "for" and n > 0 and first:           # (this ping is the oldest unanswered one: it has `n` seconds)
            self.after(self.sim.clock.now + n, self._pong_due, ws, ws.unread_since, why, code)
        self.after(self.sim.clock.now + every, self._ping, ws, every, rule)
        return handed

    def _pong_due(self, ws, since, why, code):
        if ws.closed or ws.dead or not ws.unread or ws.unread_since != since:
            return False
        return self._no_pong(ws, why, code)

    def _no_pong(self, ws, why, code):
        self.frames["closed_for_pongs_that_never_came"] += 1
        self.sim.world.conn._end(ws, why, code)
        return True

    def seq_on(self, t):
        return t >= self.seq_from

    def epoch_at(self, t):
        """(how many times the feed's publisher has restarted by t, its epoch: a UUID made from the run's seed and that count).
        It restarts at feeds.seq_restarts, and at the end of every outage of the kind "engine"."""
        ends = self.restarts
        if self.sim.world is not None and self.sim.world.outages.spans:
            ends = sorted(list(ends) + [sp[1] for sp in self.sim.world.outages.spans if sp[2] == "engine"])
        n = sum(1 for x in ends if x <= t)
        if n not in self._epochs:
            self._epochs[n] = str(uuid.UUID(bytes=__import__("hashlib").md5(f"{self.sim.seed}:feed epoch:{n}".encode()).digest()))
        return n, self._epochs[n]

    def market_feed(self, cid, n_epoch):
        """[the epoch's number, the market's counter]: back to 0 when the publisher has restarted since it was last used."""
        mf = self.mfeeds.get(cid)
        if mf is None:
            mf = self.mfeeds[cid] = [n_epoch, 0]
        elif mf[0] != n_epoch:
            mf[0], mf[1] = n_epoch, 0
        return mf

    def lost(self, ws, t):
        """feeds.seq_lose_share / seq_lose_at: does this socket never get the price_change message being sent to it at t?"""
        if not self.losing:
            return False
        hit = False
        if self.lose_at:
            i = getattr(ws, "lose_i", 0)
            while i < len(self.lose_at) and self.lose_at[i] <= t:
                i += 1
                hit = True
            ws.lose_i = i
        if not hit and self.lose_share > 0:
            hit = self.lose_rng.random() < self.lose_share
        self.lost_n += hit
        return hit

    def restarted(self, src, t):
        """The publisher restarted since this token's last sequenced message: the next thing it sends is the whole book."""
        return self.seq_on(t) and src.epoch_n >= 0 and self.epoch_at(t)[0] != src.epoch_n

    def poke(self, token, t):
        """The bot's own order changed a book at t (exchange._note): the book feed tells the bot's sockets when
        Polymarket's feed would, its own delay later."""
        src = self.sources.get(token)
        if src is None or not src.socks:
            return
        when = max(self.sim.clock.now, t + src.lag)
        if src.poked != when:
            src.poked = when
            self.sim.loop.call_at(when, src.sync)

    def send(self, ws, text, t, top=False):
        """One message to one socket: now, or on that connection's own path (Later) after its recorded arrival t.
        top: a top-of-book message (best_bid_ask), which costs the bot think.top_us and is no copy of anything."""
        later = ws.later
        if later is None:
            ws.feed(text)
            if top:
                self.now_tops += 1
            else:
                self.now_socks.add(ws)
        else:
            later.push(text, t, self.mid, top)

    def reply(self, ws, obj, more_s=0.0, kind=None):
        """(2.4) The far end's own answer to something the bot sent on a socket (subscribed, a snapshot, a pong, a chain
        call's result). It takes that connection's path like everything else the far end sends, more_s after the far
        end got the bot's message (the far end's own work); a connection with no path of its own gets it at once.
        (The round trip itself, feeds.reply_ms, is in WHEN the far end gets the bot's message: defer.)"""
        text = obj if isinstance(obj, str) else _dumps(obj)
        later = ws.later
        if later is None:
            ws.feed(text)
            if kind:                                   # (an answer the bot works through like a message of that feed: [think])
                fn = self.sim.fit_n
                fn[kind] = fn.get(kind, 0) + 1
                us = self.think.get(kind + "_us", 0.0)
                if us:
                    self.sim.cost(us)
        else:
            later.push(text, self.sim.clock.now + more_s, None, False, not kind, kind if kind == "pong" else None)

    # --- (2.4) the chain's price feed: a Polygon node's answers (chainfeed.py)
    def chain_feed(self):
        """The feed, made the first time something asks a node (a run whose bot has no chain address never makes it)."""
        if self.chain is None:
            import sim_exchange as CF
            sim = self.sim
            tb, ans, rid, where = CF.rounds_for(sim.cfg, sim.store, sim.seed, sim.t0, sim.t_stop)
            self.chain = CF.ChainFeed(sim.cfg, tb, ans, rid, where)
            self.replay.add(ChainSource(self, self.chain, sim.clock.now))
        return self.chain

    def is_node(self, address):
        u = str(address).lower()
        return any(h in u for h in self.chain_hosts)

    def sock_name(self, url):
        """The name of the socket an address is for (kind_of), with "chain" for a Polygon node's ([outages] node goes by it)."""
        return "chain" if (self.chain_on and self.is_node(url)) else self.kind_of(url)

    def chain_got(self, now, what, price, rid):
        """chainlink.csv: what the bot was sent on its chain socket, as the far end sent it (its arrival is the path's)."""
        self.chain_rows.append((now, what, price, rid))

    def chain_rpc(self, m, sock=None, ws=None):
        """One JSON-RPC request to a node -> its answer (None for a notification). sock: the websocket's handler (its
        subscriptions live there); None over HTTP, where a node refuses subscriptions."""
        cf, now, st = self.chain_feed(), self.sim.clock.now, self.chain_stats
        rid, method, params = m.get("id"), str(m.get("method") or ""), m.get("params") or []
        st["requests"] += 1
        ok = lambda result: {"jsonrpc": "2.0", "id": rid, "result": result}
        err = lambda code, text: {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": text}}
        if method == "eth_call":
            call = params[0] if params and isinstance(params[0], dict) else {}
            to, data = call.get("to"), call.get("data") or call.get("input")
            if sock is not None and to:
                sock.proxy = str(to)
            from sim_exchange import SELECTORS
            if SELECTORS.get(str(data or "")[2:10].lower()) in ("latestRoundData", "latestAnswer") and cf.latest(now) >= 0:
                i = cf.latest(now)
                self.chain_got(now, "call" if sock is not None else "call over http", float(cf.ans[i]), int(cf.rid[i]))
        if method == "eth_subscribe":
            if sock is None:
                return err(-32601, "notifications not supported")       # (as a node over HTTP)
            kind = params[0] if params else None
            st["subscriptions"] += 1
            sid = "0x%032x" % (st["subscriptions"] * 0x9E3779B97F4A7C15 % (1 << 128))
            sock.subs[sid] = (params[1] if len(params) > 1 and isinstance(params[1], dict) else {}) if kind == "logs" else None
            if kind != "logs":
                self.unknown[f"chain socket: a subscription to {kind} (taken; the simulated node sends logs only)"] += 1
            self.note_socket("chain", "subscribed", str(kind), ws)
            return ok(sid)
        if method == "eth_unsubscribe":
            return ok(bool(sock is not None and sock.subs.pop(params[0] if params else None, "no") != "no"))
        got = cf.rpc(method, params, now, sock.proxy if sock is not None else None)      # (everything that is the feed's own)
        if got is not None:
            return ok(got[1]) if got[0] == "ok" else err(got[1], got[2])
        st["methods_not_answered"] += 1
        self.unknown[f"chain node: {method} (the simulated node has no such method)"] += 1
        return err(-32601, f"the method {method} does not exist/is not available")

    def defer(self, ws, data):
        """(2.4) feeds.reply_ms: what the bot sends on this socket takes effect at the far end a round trip later, in the
        recording's own terms: the far end's answer is back then (with the state of that moment), and what the feed
        sent before that is not for this subscription. (The recording's arrival times already hold the way down, so the
        whole round trip sits before the far end's handling.)"""
        if self.deferred is None:
            self.deferred = Deferred(self)
        self.deferred.push(ws, data, self.sim.clock.now + ws.reply_s)

    def pay(self, mid):
        """This message's first copy has reached the bot: the ones that come later are copies."""
        self.paid[mid] = None
        if len(self.paid) > 8192:
            for k in list(self.paid)[:4096]:
                del self.paid[k]

    def charge(self, kind):
        """The bot's work for the message just sent (every send is followed by one charge). The sockets it was handed to
        NOW: think.<kind>_us for the first of them, think.copy_us for each further one; think.top_us for each top-of-book
        message. A copy on a path of its own is counted when it arrives (Later.fire)."""
        mid = self.mid
        self.mid = mid + 1
        n, tops = len(self.now_socks), self.now_tops
        if not (n or tops):
            return
        us = self.top_us * tops
        fn = self.sim.fit_n                            # (2.4) for the per-message fit of the bot's work (sim.work_fit)
        if tops:
            fn[kind + "_top"] = fn.get(kind + "_top", 0) + tops
        if n:
            self.pay(mid)
            us += self.think[kind + "_us"] + self.copy_us.get(kind, 0.0) * (n - 1)
            fn[kind] = fn.get(kind, 0) + 1
            if n > 1:
                fn[kind + "_copy"] = fn.get(kind + "_copy", 0) + n - 1
            self.now_socks.clear()
        self.now_tops = 0
        if us:
            self.sim.cost(us)

    def subscribe(self, token, ws, dump=True):
        src = self.sources.get(token)
        if src is None:
            m, side = self.sim.store.side(token)
            if m is None or side is None:
                self.unknown[f"book of a token with no recorded data ({str(token)[:12]}...)"] += 1
                return
            src = MarketSource(self, token, m, side, None)
            if src.t_next < INF:                       # (a token whose recording is over gets its last book and nothing more)
                self.sources[token] = src
                self.replay.add(src)
            if src.i == 0 and src.t_next < INF:        # asked for before its first prepared row: your real bot may have had
                self.early[m.slug] += 1                # a book here that the prepared data does not (sim_prepare.py --lead-min)
        src.socks.add(ws)
        if dump:
            src.snapshot(ws)

    def tick_of(self, token, now=None):
        """(2.4) A token's minimum tick as Polymarket's own rule has it by `now`: 0.001 once the top of its book has been
        past the limits (an ask under 0.04 or a bid over 0.96), else 0.01. From the recording's rows (it holds no
        tick_size_change event of Polymarket's own: the moment is the first such row)."""
        if not self.tick_events:
            return 0.01
        now = self.sim.clock.now if now is None else now
        t = self.small_tick.get(token)
        if t is None:
            src = self.sources.get(token)
            if src is not None:
                t = INF if not src.small_tick else src.small_tick_at
            else:
                m, side = self.sim.store.side(token)
                t = first_small_tick(side, bool(self.fcfg["use_receive_time"]), float(self.fcfg["book_ms"]) / 1000.0) if side is not None else INF
                self.small_tick[token] = t
        return 0.001 if t <= now else 0.01

    def market_events_on(self):
        """(2.4) The feed's market events (new_market, market_resolved), made the first time a socket asks for the custom
        features."""
        if self.market_events is None and (self.ev_new != 0 or self.ev_resolved):
            self.market_events = MarketEvents(self)
            self.replay.add(self.market_events)

    def unsubscribe(self, token, ws):
        src = self.sources.get(token)
        if src is not None:
            src.socks.discard(ws)

    def oracle_recent(self, channel):
        col = 2 if channel.endswith("twap") else 1
        n = int(self.fcfg.get("price_stream_snapshot", 120))
        if n <= 0:
            return []
        return [{"timestamp": h[0], "value": h[col], "full_accuracy_value": "%.8f" % h[col]} for h in list(self.oracle_hist)[-n:]]

    # --- requests
    def own(self, method, host, path, q, body):
        """(2.0) A request whose whole trip the far end models itself: an order or an authenticated call to Polymarket's
        CLOB over HTTP (clobapi.py), an action to Hyperliquid (tog_hl/venue.py). An awaitable that gives (status,
        payload) when the answer is back at the bot; None for every other request (those take the plain trip)."""
        m, h = str(method).upper(), str(host).lower()
        if "hyperliquid" in h:
            if self.hl_venue is not None and path.rstrip("/") == "/exchange" and m == "POST":
                self.n_http[host] += 1
                return self.hl_venue.request(body)
            return None
        if h == CLOB or ("clob" in h and "polymarket" in h):
            aw = self.clob.own(m, path, q or {}, body)
            if aw is not None:
                self.n_http[host] += 1
            return aw
        return None

    def http(self, method, host, path, q, body):
        if self.sim._hang is not None:                 # (2.4: a hung piece of the bot's work on its way out reaches nothing)
            self.sim.gone()
        self.n_http[host] += 1
        try:
            hit = self._route(str(method).upper(), host, path, q or {}, body)
        except Exception as e:                       # a stand-in's own mistake must not look like the bot's
            self.unknown[f"error answering {host}{path}: {type(e).__name__}: {e}"] += 1
            hit = (500, {"error": "sim"})
        if hit is None and self.extra_routes is not None:      # (2.0) a bot's own adapter: addresses of its own
            try:
                hit = self.extra_routes(str(method).upper(), host, path, q or {}, body)
            except Exception as e:
                self.unknown[f"error in the adapter's routes for {host}{path}: {type(e).__name__}: {e}"] += 1
        if hit is None:
            self.unknown[f"{method} {host}{path}"] += 1
            return 404, {"error": "the simulator has no answer for this address"}
        return hit[0], hit[1]

    def market_json(self, m):
        ex = self.sim.exchange
        closed = ex.resolved(m)
        prices = ["0.5", "0.5"]
        if closed:
            w = ex.winner(m)
            prices = ["1", "0"] if w == "UP" else ["0", "1"] if w == "DOWN" else ["0.5", "0.5"]
        return {"id": m.id, "slug": m.slug, "question": title_of(m), "conditionId": m.cid,
                "endDate": iso(m.end), "eventStartTime": iso(m.start), "startDate": iso(m.start - 86400),
                "outcomes": '["Up", "Down"]', "outcomePrices": json.dumps(prices), "clobTokenIds": json.dumps([m.up, m.down]),
                "closed": closed, "active": True, "acceptingOrders": not closed, "enableOrderBook": True,
                "orderPriceMinTickSize": 0.01, "orderMinSize": 5, "negRisk": False, "feesEnabled": True,
                "seriesSlug": f"{m.asset.lower()}-up-or-down-{m.tf}m", "umaResolutionStatus": "resolved" if closed else ""}

    def _tf_of_series(self, sid):
        for (asset, tf), s in SERIES.items():
            if s == str(sid) and asset == self.asset:
                return tf
        return None

    def _route(self, method, host, path, q, body):
        sim, now = self.sim, self.sim.clock.now
        store = sim.store
        if "hyperliquid" in host:
            return self.hl.http(method, path, body) if self.hl is not None else None
        if "binance" in host:
            if path.endswith("/klines"):
                iv = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}.get(q.get("interval", "1m"), 60)
                limit = max(1, min(1000, int(q.get("limit", 500))))
                rows = store.candles(iv, now, limit)
                kl = self.kl1 if iv == 60 else self.kl5 if iv == 300 else None
                if kl is not None and kl.cur is not None and (not rows or rows[-1]["openTime"] < kl.cur[0]):
                    c = kl.cur
                    rows.append({"openTime": c[0], "open": c[1], "high": c[2], "low": c[3], "close": c[4], "volume": c[5],
                                 "closeTime": c[0] + kl.step - 1})
                try:                                   # (2.1) startTime / endTime as Binance takes them: milliseconds, both ends included
                    lo = int(q["startTime"]) if q.get("startTime") not in (None, "") else None
                    hi = int(q["endTime"]) if q.get("endTime") not in (None, "") else None
                except (TypeError, ValueError):
                    return 400, {"code": -1100, "msg": "Illegal characters found in a parameter."}
                if lo is not None or hi is not None:
                    rows = [r for r in rows if (lo is None or r["openTime"] >= lo) and (hi is None or r["openTime"] <= hi)]
                    rows = rows[:limit] if lo is not None else rows[-limit:]     # from startTime on, the first `limit`; else the last
                else:
                    rows = rows[-limit:]
                return 200, [[r["openTime"], "%.2f" % r["open"], "%.2f" % r["high"], "%.2f" % r["low"], "%.2f" % r["close"],
                              "%.5f" % r["volume"], r["closeTime"], "0", 0, "0", "0", "0"] for r in rows]
            if path.endswith("/ticker/price"):
                p = self.last_spot or store.price_at(now)
                return (200, {"symbol": self.symbol, "price": "%.2f" % p}) if p else (503, {"msg": "no price yet"})
            if path.endswith("/time"):
                return 200, {"serverTime": int(now * 1000)}
            return None
        if host == GAMMA or "gamma" in host:
            if path == "/events":
                if q.get("tag_id") or not q.get("series_id"):
                    return 200, []
                tf = self._tf_of_series(q["series_id"])
                if tf is None or (tf != int(sim.cfg["bot"]["timeframe"]) and not self.fcfg["other_timeframe"]):
                    return 200, []
                out = []
                for m in store.markets_from(tf, now, 6):
                    if str(q.get("closed", "")).lower() == "false" and sim.exchange.resolved(m):
                        continue
                    out.append({"id": "e" + m.id, "slug": m.slug, "title": title_of(m), "seriesSlug": f"{m.asset.lower()}-up-or-down-{m.tf}m",
                                "series": [{"id": q["series_id"]}], "markets": [self.market_json(m)]})
                return 200, out
            if path == "/markets":
                m = store.by_slug.get(q.get("slug", ""))
                if m is None:
                    return 200, []
                closed = sim.exchange.resolved(m)
                if closed and str(q.get("closed", "")).lower() != "true" and not self.fcfg.get("gamma_lists_closed", False):
                    return 200, []                     # (as Polymarket: a closed market is not in the list unless closed ones are asked for)
                return 200, [self.market_json(m)]
            if path.startswith("/markets/slug/"):
                m = store.by_slug.get(path.rsplit("/", 1)[1])
                return (200, self.market_json(m)) if m else (404, {"error": "not found"})
            if path.startswith("/markets/"):
                key = path.rsplit("/", 1)[1]
                m = next((x for x in store.markets if x.id == key), None)
                return (200, self.market_json(m)) if m else (404, {"error": "not found"})
            return None
        if host == CLOB or "clob" in host:
            if path == "/time":
                return 200, int(now)
            if path in ("/book", "/price", "/midpoint", "/tick-size", "/neg-risk", "/fee-rate", "/spread"):
                token = q.get("token_id", "")
                bids, asks, _ = sim.exchange.book(token, now - float(self.fcfg["rest_lag_ms"]) / 1000.0)
                m = store.by_token.get(token, (None, None))[0]
                if path == "/book":
                    return 200, {"market": m.cid if m else "", "asset_id": token, "timestamp": str(int(now * 1000)), "hash": "sim",
                                 "bids": [{"price": "%.4f" % p, "size": "%.2f" % s} for p, s in reversed(bids)],
                                 "asks": [{"price": "%.4f" % p, "size": "%.2f" % s} for p, s in reversed(asks)],
                                 "min_order_size": "5", "tick_size": "%g" % self.tick_of(token, now), "neg_risk": False}
                if path == "/price":
                    side = str(q.get("side", "buy")).lower()        # (2.2) feeds.price_buy: which side BUY is answered with
                    lv = asks if (side == "sell") == (str(self.fcfg.get("price_buy", "bid")) != "ask") else bids
                    return (200, {"price": "%.4f" % lv[0][0]}) if lv else (404, {"error": "No orderbook exists for the requested token id"})
                if path == "/midpoint":
                    return (200, {"mid": "%.4f" % ((bids[0][0] + asks[0][0]) / 2)}) if bids and asks else (404, {"error": "no book"})
                if path == "/spread":
                    return (200, {"spread": "%.4f" % (asks[0][0] - bids[0][0])}) if bids and asks else (404, {"error": "no book"})
                if path == "/tick-size":
                    return 200, {"minimum_tick_size": self.tick_of(token, now)}
                if path == "/neg-risk":
                    return 200, {"neg_risk": False}
                return 200, {"base_fee": 0}
            if path.startswith("/markets/") or path.startswith("/clob-markets/"):
                m = store.by_cid.get(path.rsplit("/", 1)[1].lower())
                if m is None:
                    return 404, {"error": "market not found"}
                closed = sim.exchange.resolved(m)
                w = sim.exchange.winner(m) if closed else None
                out = {"condition_id": m.cid, "closed": closed, "active": True, "market_slug": m.slug, "itode": True,
                       "minimum_tick_size": 0.01, "minimum_order_size": 5,
                       "fd": {"r": sim.exchange.fee_rate(now), "e": 1, "to": True},
                       "tokens": [{"token_id": m.up, "outcome": "Up", "winner": w == "UP"},
                                  {"token_id": m.down, "outcome": "Down", "winner": w == "DOWN"}]}
                if path.startswith("/clob-markets/"):  # (2.0) and under the short names Polymarket's own clients read
                    out.update({"t": [{"t": m.up, "o": "Up"}, {"t": m.down, "o": "Down"}], "mts": 0.01, "mos": 5, "nr": False,
                                "r": {"mi": 0, "ma": 0, "e": False}, "ibce": False, "rfqe": False, "mbf": 0, "tbf": 0})
                return 200, out
            return self.clob.public(method, path, q, body)
        if "telegram" in host:
            text = (body or {}).get("text") if isinstance(body, dict) else None
            if text:
                self.telegram.append((now, str(text)[:2000]))
            if path.endswith("/getUpdates"):
                return 200, {"ok": True, "result": []}
            return 200, {"ok": True, "result": {"message_id": len(self.telegram), "username": "sim", "first_name": "sim"}}
        if (isinstance(body, dict) and body.get("jsonrpc")) or (isinstance(body, list) and body and isinstance(body[0], dict) and body[0].get("jsonrpc")):
            if self.chain_http and self.is_node(host + path):          # (2.4) a Polygon node over HTTP: the chain's price feed
                self.chain_stats["http_requests"] += 1
                if isinstance(body, list):
                    return 200, [a for a in (self.chain_rpc(m) for m in body if isinstance(m, dict)) if a is not None]
                return 200, self.chain_rpc(body)
            one = body[0] if isinstance(body, list) else body
            return 200, {"jsonrpc": "2.0", "id": one.get("id"), "error": {"code": -32000, "message": "the simulator has no chain"}}
        return None
