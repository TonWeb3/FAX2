"""The bot's order side, pointed at the simulated exchange.

Two seams, both where the bot's own code hands an order to something outside itself:
  rust_clob     the Rust module that signs and posts. A stand-in module with the same functions takes its place
                (post_order, post_order_async / post_order_wait, warm_connection, ...): the order's two amounts, side, type,
                expiry and post-only mark arrive exactly as the bot worked them out, and go to exchange.submit().
  ClobTrader    the bot's own class keeps all its order sums, prices, caps and bookings. Only what touches a wallet or a
                chain is replaced: setting the clients up (no key is derived, no API key is made), reading an order, the
                trade list, the balance, cancelling, redeeming.
The key in the run's config.json is made up for the run (so the bot's "is a key set?" checks pass); nothing signs with it.
"""
import asyncio
import hashlib
import json
import sys
import types

SIM_ADDR = "0x51D" + "0" * 36 + "1"                  # a made-up address: no wallet is behind it


def made_up_key(seed):
    return "0x" + hashlib.sha256(f"tog-sim made-up key, never funded: {seed}".encode()).hexdigest()


def rust_module(sim):
    mod = types.ModuleType("rust_clob")
    mod.__doc__ = "the simulator's stand-in for rust_clob"
    mod.__sim__ = True
    tickets = {}
    counter = [0]

    def init_client(*a, **k):
        return True

    def is_initialized():
        return True

    def set_signer(*a, **k):
        return True

    def get_identity():
        return {"address": SIM_ADDR, "signer": SIM_ADDR, "simulated": True}

    def post_order_async(token_id, maker_amount, taker_amount, side_int, order_type="FAK", expiration="0", neg_risk=False,
                         post_only=False, *rest):
        o = sim.exchange.submit(token_id, maker_amount, taker_amount, side_int, order_type, expiration, neg_risk, post_only)
        counter[0] += 1
        tickets[counter[0]] = o
        return counter[0]

    def _result(o, http, body):
        total = int(max(0.0, (o.t_answer or sim.clock.now) - o.t_send) * 1e6)
        if http == 0:
            return {"ok_http": False, "http_status": 0, "response_text": "", "sign_time_us": 100, "total_time_us": total,
                    "transport_error": body.get("transport_error", "transport error")}
        return {"ok_http": http == 200, "http_status": http, "response_text": json.dumps(body), "sign_time_us": 100,
                "total_time_us": total}

    def post_order_wait(ticket, timeout=30.0):
        o = tickets.pop(ticket, None)
        if o is None:
            return {"ok_http": False, "http_status": 0, "response_text": "", "transport_error": "unknown ticket"}
        if o.future.done():
            http, body = o.future.result()
            return _result(o, http, body)

        async def waiter():
            try:
                return await asyncio.wait_for(asyncio.shield(o.future), float(timeout or 30.0))
            except asyncio.TimeoutError:
                return 0, {"transport_error": "operation timed out"}

        http, body = sim.bridge.wait(waiter())
        return _result(o, http, body)

    def post_order(*args):
        return post_order_wait(post_order_async(*args), 30.0)

    def presign_order(*args, **k):
        return ("presigned", args)

    def post_presigned_async(pre):
        return post_order_async(*pre[1])

    def warm_connection(path="/time"):
        lat = sim.cfg["latency"]
        rt = (float(lat["net_out_ms"]) + float(lat["net_back_ms"]) + float(lat["front_ms"])) / 1000.0
        sim.bridge.sleep(rt)
        return {"http_status": 200, "total_time_us": int(rt * 1e6), "reused": True}

    for f in (init_client, is_initialized, set_signer, get_identity, post_order_async, post_order_wait, post_order,
              presign_order, post_presigned_async, warm_connection):
        setattr(mod, f.__name__, f)
    return mod


def round_trip(sim, name):
    return sim.round_trip(name)


class _Http404:
    status_code = 404

    def json(self):
        return {}


def http_error(status, body, what=""):
    """What the real client's call raises when Polymarket answers with an error status (its raise_for_status())."""
    import httpx
    req = httpx.Request("GET", "https://clob.polymarket.com/" + str(what))
    resp = httpx.Response(int(status), json=body, request=req)
    return httpx.HTTPStatusError(f"Server error '{status}' for url '{req.url}' (simulated)", request=req, response=resp)



def client_timeout(what=""):
    """(2.4) What the real client's call raises when no answer came inside its own timeout (httpx's read time-out)."""
    import httpx
    req = httpx.Request("GET", "https://clob.polymarket.com/" + str(what))
    return httpx.ReadTimeout("The read operation timed out (simulated: latency.client_timeout_s)", request=req)


def _read_name(kind, name, act):
    """reads.csv: what a trip was, in a word."""
    if kind in ("balance", "cancel", "relayer"):
        return {"relayer": "redeem"}.get(kind, kind)
    if kind == "data_trades":
        return "trades"
    return getattr(act, "what", "") or "order"


def _saw(res):
    """reads.csv: what a trip's answer held, in short (numbers and status words only)."""
    try:
        if isinstance(res, list):
            if res and isinstance(res[0], dict) and "maker_orders" in res[0]:
                ours = sum(float(m["matched_amount"]) for t in res for m in t["maker_orders"] if m.get("owner") == "sim")
                took = sum(float(t["size"]) for t in res if t.get("trader_side") == "TAKER")
                return f"{len(res)} records; taker {took:.2f} sh; maker {ours:.2f} sh"
            return f"{len(res)} rows"
        if isinstance(res, dict):
            if "size_matched" in res:
                return f"{res.get('status', '')} matched {float(res.get('size_matched') or 0):.2f} of {float(res.get('original_size') or 0):.2f}"
            if "canceled" in res or "not_canceled" in res:
                return f"canceled {len(res.get('canceled') or [])}; not {len(res.get('not_canceled') or {})}"
            return ",".join(sorted(str(k) for k in res))[:60]
        if isinstance(res, (int, float)):
            return f"{float(res):.4f}"
    except Exception:
        pass
    return "" if res is None else type(res).__name__


class SimClob:
    """What the bot's ClobTrader keeps as self.clob."""
    base_url = "https://clob.polymarket.com"

    def __init__(self, sim):
        self.sim = sim
        self.creds = types.SimpleNamespace(key="sim-api-key", secret="sim-secret", passphrase="sim-passphrase",
                                           api_key="sim-api-key", api_secret="sim-secret", api_passphrase="sim-passphrase")
        self.signer = types.SimpleNamespace(private_key="0x" + "0" * 64, address=lambda: SIM_ADDR)
        self.client = types.SimpleNamespace(get=lambda *a, **k: _Http404(), post=lambda *a, **k: _Http404())
        for cache in ("fee_infos", "tick_sizes", "neg_risk"):      # the client library's private caches, by their names
            setattr(self, "_PolymarketReadOnlyClobClient" + "__" + cache, {})
        self.builder = self._builder()

    @staticmethod
    def _builder():
        from polymarket_apis.utilities.order_builder.builder import OrderBuilder
        return object.__new__(OrderBuilder)            # its two amount functions use no key and no network

    def _build_url(self, endpoint):
        return self.base_url + endpoint

    # A read or a cancel acts at Polymarket half its round trip after it is sent; the answer is back the other half later.
    # On its way it can meet a proxy, an outage or a rate limit (world.py). It then fails as the real client's call
    # does: an httpx error with the status in it, after the time the failed trip took.
    def _there_and_back(self, name, act, kind="ledger"):
        sim, w = self.sim, self.sim.world
        if sim.cfg["record"].get("reads_csv") and not getattr(act, "noted", False):     # record.reads_csv: this trip, written down
            t_left, inner, seen = sim.clock.now, act, [None, ""]

            def act():
                seen[0] = sim.clock.now
                res = inner()
                seen[1] = _saw(res)
                return res
            act.noted = True
            try:
                return SimClob._there_and_back(self, name, act, kind)
            except BaseException as e:
                seen[1] = seen[1] or f"failed: {type(e).__name__}"
                raise
            finally:
                sim.reads.append((_read_name(kind, name, inner), t_left, seen[0], sim.clock.now, seen[1]))
        half = round_trip(sim, name) / 2.0
        via = w.proxy.via(w.proxy.env, "clob.polymarket.com")        # the client reads the environment's proxy by itself
        out = half + (w.proxy.leg("out_ms", sim.clock.now) if via else 0.0)
        back = half + (w.proxy.leg("back_ms", sim.clock.now) if via else 0.0)
        # (2.4) the client's own patience (latency.client_timeout_s; 0: it waits for ever): past it the call ends in the
        # client's time-out error, wherever the request then is
        wait = float(sim.cfg["latency"].get("client_timeout_s", 0.0) or 0.0)

        def gave_up(spent):
            sim.bridge.sleep(wait - spent)
            return client_timeout(kind)
        if wait > 0 and out >= wait:                   # ... it never got there
            raise gave_up(0.0)
        sim.bridge.sleep(out)
        if via and w.proxy.lost(sim.clock.now):
            http, body, hold = 502, {"error": "Bad Gateway (the proxy)"}, 0.0
        else:
            http, body, hold = w.client_call(kind, sim.clock.now)
        if http is not None:
            if wait > 0 and out + back >= wait:
                raise gave_up(out)
            sim.bridge.sleep(back)
            raise http_error(http, body, kind)
        if hold > 0:                                   # rate_limits.over = "throttle": held back until the window has room
            if wait > 0 and out + hold >= wait:        # ... the client is gone before it is let in: it never acts
                raise gave_up(out)
            sim.bridge.sleep(hold)
        res = act()
        if wait > 0 and out + hold + back >= wait:     # ... it acted, and its answer comes too late for the client
            raise gave_up(out + hold)
        sim.bridge.sleep(back)
        return res

    def get_pusd_balance(self):
        def act():
            self.sim.balance_seen.append(self.sim.clock.now)    # the moment the wallet is looked at (half way through the read)
            return self.sim.exchange.balance()
        return self._there_and_back("rest_ms", act, "balance")

    def get_trades(self, condition_id=None, token_id=None, trade_id=None, before=None, after=None, **kw):
        return self._there_and_back("rest_ms", lambda: self.sim.exchange.trades_json(token_id, after), "data_trades")

    def get_orders(self, order_id=None, condition_id=None, token_id=None, **kw):
        def act():
            ex = self.sim.exchange
            ex.advance()
            out = [ex.order_json(o.id) for o in ex.live if (token_id is None or o.token == str(token_id))]
            return [o for o in out if o and (order_id is None or o["id"] == order_id)]
        act.what = "open_orders"
        return self._there_and_back("rest_ms", act)

    def cancel_order(self, order_id):
        return self._there_and_back("cancel_ms", lambda: self.sim.exchange.cancel(order_id), "cancel")

    def calculate_market_price(self, token_id, side, amount, order_type=None):
        bids, asks, _ = self.sim.exchange.book(str(token_id), self.sim.clock.now)
        levels = asks if str(side).upper() == "BUY" else bids
        if not levels:
            raise RuntimeError("no orderbook")
        left = float(amount)
        for p, s in levels:
            left -= (p * s) if str(side).upper() == "BUY" else s
            if left <= 0:
                return p
        return levels[-1][0]


class _NoUsdcE:
    """The old USDC.e contract as the bot asks it for a balance: the simulated wallet holds none of it."""

    class functions:
        @staticmethod
        def balanceOf(address):
            return types.SimpleNamespace(call=lambda *a, **k: 0)


class SimGasless:
    pusd_abi, usdc_e_address = None, "usdc.e"

    def __init__(self, sim):
        self.sim = sim
        self.web = None

    def get_pusd_balance(self, address=None):
        """(2.4) The wallet's dollars as the CHAIN holds them: what the bot asks its Polygon node when Polymarket's own
        balance read fails (bot/clob_trader.py get_usdc_balance, its second step). A call there and back ([chainlink]
        answer_ms; the node hands out what it has seen: no further lag is added). A trade's dollars are on the chain
        when the trade is mined (chain.mine_s), whatever chain.wallet_at says of Polymarket's own number. [outages]
        node: the call fails, and the bot then counts a balance of 0.00 for the next 15 seconds (its own code)."""
        sim = self.sim
        half = max(0.0, float((sim.cfg.get("chainlink") or {}).get("answer_ms", 60.0))) / 2000.0
        t_left = sim.clock.now
        sim.bridge.sleep(half)
        if sim.world.outages.node_down(sim.clock.now):
            sim.world.outages.hits["node_calls"] += 1
            sim.bridge.sleep(half)
            if sim.cfg["record"].get("reads_csv"):
                sim.reads.append(("balance_on_chain", t_left, None, sim.clock.now, "failed: the node is out"))
            raise RuntimeError("the Polygon node did not answer (simulated outage)")
        seen = sim.clock.now
        sim.balance_seen.append(seen)                  # (the moment the wallet is looked at)
        sim.balance_from_chain.add(len(sim.balance_seen) - 1)
        val = sim.exchange.balance_on_chain()
        sim.bridge.sleep(half)
        if sim.cfg["record"].get("reads_csv"):
            sim.reads.append(("balance_on_chain", t_left, seen, sim.clock.now, f"{val:.6f}"))
        return val

    def _contract(self, address, abi=None):
        return _NoUsdcE()

    def redeem_position(self, condition_id, amounts, neg_risk=False):
        r = self.sim.exchange.redeem(condition_id, amounts)
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or "redeem failed")
        return r["tx"]

    def _execute_calls(self, calls, *a, **k):
        raise RuntimeError("the simulator redeems through ClobTrader.redeem")

    def auto_redeem_enable(self, *a, **k):
        return {"ok": True}

    def set_all_approvals(self, *a, **k):
        return []


def install(sim, bot_modules):
    """Patch the bot's ClobTrader class (after `import main`)."""
    ct = sys.modules.get("bot.clob_trader")
    if ct is None:
        return None
    CT, trader = ct.ClobTrader, ct.clob_trader
    undo = {}

    def there_and_back(act, kind="ledger"):
        return SimClob._there_and_back(types.SimpleNamespace(sim=sim), "rest_ms", act, kind)

    def _init_clients(self):
        self.clob = SimClob(sim)
        self.gasless = SimGasless(sim)
        self.funder = SIM_ADDR
        self.signature_type = 3
        self._signer_mode = "eoa"
        self._rust_ready = True
        self._rust_can_switch = True
        self._approvals_done = True
        self.ready = True
        self.last_error = None
        self._log("LIVE WALLET: simulated wallet (no key is used, no order leaves this machine)")

    def ensure_setup(self):
        return {"ok": True, "simulated": True}

    def _setup_in_background(self):
        self._approvals_done = True

    def get_order(self, order_id):
        if not order_id or not self.ensure_ready():
            return None
        try:
            return there_and_back(lambda: sim.exchange.order_json(order_id))
        except Exception:                              # as the bot's own get_order: an answer that is not 200 is no answer
            return None

    def redeem(self, condition_id, amounts, neg_risk=False):
        if not condition_id:
            return {"ok": False, "error": "missing_condition_id"}
        try:
            return there_and_back(lambda: sim.exchange.redeem(condition_id, amounts), "relayer")
        except Exception as e:                         # as the bot's own redeem: a failed call is a refusal with its reason
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def enable_auto_redeem(self):
        return {"ok": True, "simulated": True}

    def withdraw_pusd(self, recipient, amount):
        return {"ok": False, "error": "the simulator sends nothing anywhere"}

    def is_tx_confirmed(self, tx_hash):
        return sim.exchange.tx_done(tx_hash)

    def get_eoa_address(self):
        return SIM_ADDR

    def get_funder(self):
        return SIM_ADDR

    def _ensure_v2_approvals(self):
        return 0

    def test_connection(self):
        return {"ok": True, "simulated": True}

    if sim.cfg["record"].get("balance_csv") and hasattr(CT, "get_usdc_balance"):
        asked_bot = CT.get_usdc_balance

        def get_usdc_balance(self):                    # the bot's own function, with a note of each call (record.balance_csv)
            t, n0 = sim.clock.now, len(sim.balance_seen)
            kept = getattr(self, "_last_balance_ts", None)
            val = asked_bot(self)
            real = len(sim.balance_seen) > n0
            # (2.4) where the number came from: Polymarket's own read; the chain (that read failed and the bot asked its
            # node); "none" (both failed: the bot's code then counts 0.00 and keeps it for 15 s); "" (its client's kept answer)
            last = len(sim.balance_seen) - 1
            src = ("chain" if last in sim.balance_from_chain else "polymarket") if real else (
                "none" if getattr(self, "_last_balance_ts", None) != kept else "")
            sim.balance_reads.append((t, sim.clock.now, real, sim.balance_seen[last] if real else None, val, src))
            return val
        undo["get_usdc_balance"] = asked_bot
        CT.get_usdc_balance = get_usdc_balance

    for name, fn in (("_init_clients", _init_clients), ("ensure_setup", ensure_setup), ("_setup_in_background", _setup_in_background),
                     ("get_order", get_order), ("redeem", redeem), ("enable_auto_redeem", enable_auto_redeem),
                     ("withdraw_pusd", withdraw_pusd), ("is_tx_confirmed", is_tx_confirmed), ("get_eoa_address", get_eoa_address),
                     ("get_funder", get_funder), ("get_funder_address", get_funder), ("_ensure_v2_approvals", _ensure_v2_approvals),
                     ("test_connection", test_connection)):
        if hasattr(CT, name):
            undo[name] = getattr(CT, name)
            setattr(CT, name, fn)
    trader._approvals_done = True
    return trader
