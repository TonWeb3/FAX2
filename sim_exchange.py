"""Simulated Polymarket exchange, world friction (outages, rate limits, proxy, chain), other traders, Chainlink feed, and operator."""
"""(2.4) The other traders, as a part you can swap.

A recording cannot say what the other traders would have done after YOUR order: your order was not there. What they do
is therefore a model, and from 2.4 the model is a class in a file: this one's Builtin as it comes, or a file of your
own. The simulator's exchange (exchange.py) and the sweep's exact lane (live.py) ask the SAME class the same questions
at the same moments with the same numbers, so a run and its replay stay equal whatever the model says.

The two questions (the two places where other traders act on an order of yours):

    after_take(now, market, up, side, plan)
        An order of yours has just taken from a book. market: the market's slug; up: its Up token (True) or its Down
        token; side: "a" your buy took asks, "b" your sell took bids; plan: [(price, shares you took, the level's whole
        size)], in the order taken.
        -> None (nobody moves), or a Pull: makers pull back between two prices of that side: `share` of the size there
           is gone until `until`; after that `keep` of it stays gone until `until2`. Gone for your next orders and in the
           book your bot is sent (reaction.footprint). One Pull stands per token and side: a new one takes its place.

    ahead(now, market, up, buy, price, rested_s, size, how)
        An order of yours that RESTS at `price` (buy: a bid) is about to be given `size` shares of what the recording
        says reached its price (how: "trade" a recorded trade against it, "book" the other side's best price crossing
        it). rested_s: how long your order has rested.
        -> the share of it (0 to 1) that goes to OTHERS who stepped in front of you.

What the recording itself decides is not asked here and stays the exchange's: what was on the book, the trades that
happened, your place in the queue behind what was there before you (exchange.queue_model), and how long what you took
stays gone (exchange.impact, impact_forget_s).

Settings ([reaction]):
    others = "builtin"            this file's Builtin: the rules of [reaction] pull_share ... undercut_after_s (2.3's own)
    others = "none"               nobody reacts (Others itself)
    others = "my_file.py"         the class named Others in that file  ("my_file.py:Name": another class of it)
    args   = {name = value}       your model's own settings: it gets them as self.args

A model of your own (examples/others/size_aware.py is one to start from):

    from sim_exchange import Others, Pull
    class Others(Others):
        def after_take(self, now, market, up, side, plan):
            took = sum(p * q for p, q, _ in plan)
            if took < self.args.get("least_usd", 50.0):
                return None
            last = plan[-1][0]
            return Pull(lo=plan[0][0], hi=last + 0.03, share=0.5, until=now + 10.0) if side == "a" else \
                Pull(lo=last - 0.03, hi=plan[0][0], share=0.5, until=now + 10.0)

Rules for a model: the same question must get the same answer in the simulator and in the lane, so it may use only what
it is handed, its settings, and self.chance(...) for luck (a number from 0 to 1 that depends on the run's seed and on
what you hand it, never on the order things were asked in). It may keep notes of its own between questions (both sides
ask in the order of time, each order of yours once)."""
import hashlib
import importlib.util
import os
import struct


class Pull:
    """Makers pulling back from a side of a book: between lo and hi, `share` of the size is gone until `until`, then
    `keep` of it until `until2`."""
    __slots__ = ("lo", "hi", "share", "until", "keep", "until2")

    def __init__(self, lo, hi, share, until, keep=0.0, until2=None):
        self.lo, self.hi = float(lo), float(hi)
        self.share = max(0.0, min(1.0, float(share)))
        self.until = float(until)
        self.keep = max(0.0, min(1.0, float(keep)))
        self.until2 = float(until2) if (until2 is not None and self.keep > 0) else self.until

    def row(self):
        """As the exchange keeps it: [until, lo, hi, share, until2, keep]."""
        return [self.until, self.lo, self.hi, self.share, self.until2, self.keep]


class Others:
    """Nobody reacts. The base of every model: settings is the [reaction] section, args its `args`."""

    def __init__(self, settings=None, seed=1, args=None):
        self.settings, self.seed, self.args = dict(settings or {}), int(seed), dict(args or {})

    def after_take(self, now, market, up, side, plan):
        return None

    def ahead(self, now, market, up, buy, price, rested_s, size, how):
        return 0.0

    def chance(self, *key):
        """A number from 0 to 1 (never 1) that hangs on the run's seed and on `key` alone: the same in the simulator and in
        the lane, in whatever order it is asked."""
        h = hashlib.blake2b(repr((self.seed,) + tuple(key)).encode("utf-8"), digest_size=8).digest()
        return struct.unpack(">Q", h)[0] / 18446744073709551616.0


class Builtin(Others):
    """The rules of the [reaction] settings, as the simulator and the lane have had them since 2.1."""

    def __init__(self, settings=None, seed=1, args=None):
        super().__init__(settings, seed, args)
        rc = self.settings
        self.share = float(rc.get("pull_share", 0.0) or 0.0)
        self.cents, self.pull_s = float(rc.get("pull_cents", 2.0)), float(rc.get("pull_s", 5.0))
        self.per100, self.most = float(rc.get("pull_cents_per_100usd", 0.0) or 0.0), float(rc.get("pull_max_cents", 10.0))
        self.keep = max(0.0, min(1.0, float(rc.get("pull_keep_share", 0.0) or 0.0)))
        self.keep_s = float(rc.get("pull_keep_s", 60.0) or 0.0)
        self.under = max(0.0, min(1.0, float(rc.get("undercut_share", 0.0) or 0.0)))
        self.under_after = float(rc.get("undercut_after_s", 2.0))

    def after_take(self, now, market, up, side, plan):
        if not plan or not self.share > 0:
            return None
        took = sum(p * q for p, q, _ in plan)          # the reach grows with the dollars taken, up to pull_max_cents
        c = min(self.most, self.cents + self.per100 * took / 100.0) / 100.0
        lo, hi = (plan[0][0], plan[-1][0] + c) if side == "a" else (plan[-1][0] - c, plan[0][0])
        share = min(1.0, self.share)
        keep = share * self.keep
        until = now + self.pull_s
        return Pull(lo, hi, share, until, keep, until + (self.keep_s if keep > 0 else 0.0))

    def ahead(self, now, market, up, buy, price, rested_s, size, how):
        return self.under if rested_s >= self.under_after else 0.0


def load(cfg, seed=1):
    """The model a run's settings name ([reaction] others, args) -> an instance. With the part switched off
    (parts.reaction = false) nobody reacts."""
    rc = dict((cfg or {}).get("reaction") or {})
    if not bool(((cfg or {}).get("parts") or {}).get("reaction", True)):
        return Others(rc, seed, rc.get("args"))
    name = str(rc.get("others", "builtin") or "builtin").strip()
    args = rc.get("args") if isinstance(rc.get("args"), dict) else {}
    if name == "builtin":
        return Builtin(rc, seed, args)
    if name == "none":
        return Others(rc, seed, args)
    path, cls = name, ""
    i = name.rfind(":")
    if i > 1 and name[i + 1:].isidentifier() and name[:i].endswith(".py"):      # "file.py:Name" (a drive letter's colon is no such one)
        path, cls = name[:i], name[i + 1:]
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise ValueError(f"[reaction] others = {name!r}: no file at {path} (\"builtin\", \"none\", or a file of your own: tog_sim/others.py says how)")
    spec = importlib.util.spec_from_file_location("tog_others_" + hashlib.sha1(path.encode()).hexdigest()[:10], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    klass = getattr(mod, cls or "Others", None)
    if klass is None or not callable(klass):
        raise ValueError(f"[reaction] others = {name!r}: {path} has no class {cls or 'Others'}")
    try:
        obj = klass(rc, seed, args)
    except TypeError as e:
        raise ValueError(f"[reaction] others = {name!r}: its class could not be made with (settings, seed, args): {e} (tog_sim/others.py says how)")
    for need in ("after_take", "ahead"):
        if not callable(getattr(obj, need, None)):
            raise ValueError(f"[reaction] others = {name!r}: its class has no {need}() (tog_sim/others.py says what each is asked)")
    return obj


def pull_row(answer):
    """What after_take gave, as the exchange keeps it ([until, lo, hi, share, until2, keep]) or None. A Pull, a dict with
    its names, or a row itself are taken; a share of 0 is nobody moving."""
    if answer is None:
        return None
    if isinstance(answer, Pull):
        row = answer.row()
    elif isinstance(answer, dict):
        row = Pull(answer["lo"], answer["hi"], answer["share"], answer["until"], answer.get("keep", 0.0), answer.get("until2")).row()
    else:
        row = Pull(*answer).row()
    return row if row[3] > 0 else None


# ==== world
"""The rest of the world: what stood under "not modelled" up to version 1.7.

  Outages      Polymarket's matching engine restarts, Polymarket refuses orders, an address or a feed is down
  RateLimits   Polymarket's request limits, counted in sliding windows as Polymarket counts them
  Proxy        connections that go through a proxy take longer and are lost now and then
  Chain        a trade is matched first and settled on the chain later; a transaction can be retried or fail
(The other two of the six are where they act: a taker order as several trade records is in exchange.trades_json,
and the market's answer to your orders is in exchange._avail and services.MarketSource.)

Each is a small class that knows nothing of the bot and nothing of the other three: build it from its settings and
ask it. `World` ties them to one run: the simulator's seams (an order at Polymarket's door, a read, a web request, a
socket being opened) each ask it one question.

EVERYTHING HERE LIVES IN SIMULATED TIME. An outage starts and ends at simulated moments, a limit's window slides over
simulated seconds, a trade is mined so many simulated seconds after its match. Nothing looks at the real clock, so a
run is the same at any --speed, on a plan of paces, with the dial, and in real time.
"""
import bisect
import collections
import json
import math
import random

import sim_settings as S
from sim_clock import parse_time

INF = float("inf")
FEEDS = {"book_feed": ("book",), "price_feed": ("rtds", "bolt"), "binance": ("trade", "quote", "kline"),
         "book_stall": ("book",), "price_stall": ("rtds", "bolt"), "binance_stall": ("trade", "quote", "kline"),
         "hl_feed": ("hl",), "hl_stall": ("hl",), "node": ("chain",),
         # (2.4) one of Polymarket's two price sockets alone: the price stream (its 60-second average and live price), or
         # the live-data socket (the bot's own strike and settlement prices come over it)
         "stream_feed": ("bolt",), "stream_stall": ("bolt",), "live_feed": ("rtds",), "live_stall": ("rtds",)}
KINDS = ("engine", "post_only", "cancel_only", "disabled", "orders", "rest", "book_feed", "price_feed", "binance",
         "book_stall", "price_stall", "binance_stall", "relayer", "all", "hl", "hl_feed", "hl_stall", "node",
         "stream_feed", "stream_stall", "live_feed", "live_stall")
KINDS_HELP = ("engine (the matching engine restarts: orders and cancels get HTTP 425, and for outages.post_only_s after it "
              "only post-only orders and cancels are taken), post_only (that mode by itself), cancel_only (new orders 503, "
              "cancels taken), disabled (orders and cancels 503), orders (the order address is down: outages.orders_as), "
              "rest (Polymarket's reads fail), book_feed / price_feed / binance (those sockets are dropped and cannot be "
              "opened again until it is over), book_stall / price_stall / binance_stall (the sockets stay open and go "
              "quiet: nothing comes on them again, and a new one cannot be opened until it is over), relayer (redeems "
              "fail), all (all of Polymarket: orders, reads, its sockets, the relayer), hl (all of Hyperliquid: its "
              "requests and actions get HTTP 502 and its sockets are dropped), hl_feed / hl_stall (Hyperliquid's "
              "sockets dropped / gone quiet), node (2.4: the Polygon node the bot reads the chain through: its socket is "
              "dropped and cannot be opened, its calls fail, and so does the bot's read of its balance from the chain; "
              "Polymarket itself is not touched, and \"all\" does not take the node), stream_feed / stream_stall (2.4: "
              "Polymarket's price stream alone, dropped / gone quiet: your bot then has its own strike and no 60-second "
              "average until the stream is back), live_feed / live_stall (2.4: Polymarket's live-data socket alone; "
              "price_feed and price_stall take both of these sockets at once)")
TOO_EARLY = "Too Early"                                 # the matching engine is restarting (HTTP 425)
# Polymarket's own words (docs.polymarket.com/resources/error-codes and /trading/matching-engine, read 2026-12-16)
POST_ONLY = "post-only mode: only post-only orders and cancels are allowed"
CANCEL_ONLY = "Trading is currently cancel-only. New orders are not accepted, but cancels are allowed."
DISABLED = "Trading is currently disabled. Check polymarket.com for updates"
TOO_MANY = "Too Many Requests"


def _iso(t):
    import datetime as dt
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------------ outages
class Outages:
    """When Polymarket (or a feed) is not there. spans: [start, end, kind, where it came from], in simulated time."""

    def __init__(self, cfg, t0, t_stop, rng_for):
        self.cfg, self.spans = cfg, []
        self.post_only_s = float(cfg.get("post_only_s", 120.0))
        for item in cfg.get("plan") or []:
            if isinstance(item, str):                  # "2026-12-09T14:00=90=engine" (sim_run.py --outage)
                item = item.split("=")
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise S.SettingsError(f"outages.plan: {item!r} is not [when, seconds, kind]")
            when, secs, kind = item
            kind = str(kind).strip().lower()
            if kind not in KINDS:
                raise S.SettingsError(f"outages.plan: no kind '{kind}'. Kinds: {KINDS_HELP}")
            try:
                at, secs = parse_time(str(when).strip()), S.parse_duration(secs)
            except (TypeError, ValueError):
                raise S.SettingsError(f"outages.plan: '{when}' is not a time")
            self.spans.append([at, at + secs, kind, "the plan"])
        week = 7 * 86400.0
        for kind, n in sorted((cfg.get("per_week") or {}).items()):
            kind = str(kind).strip().lower()
            if kind not in KINDS:
                raise S.SettingsError(f"outages.per_week: no kind '{kind}' (kinds: {', '.join(KINDS)})")
            if float(n) <= 0:
                continue
            r = rng_for("outages:" + kind)             # its own dice: adding a kind does not move the others
            mean = float((cfg.get("seconds") or {}).get(kind, 30.0))
            t = t0
            while True:
                t += r.expovariate(float(n) / week)
                if t >= t_stop:
                    break
                self.spans.append([t, t + mean * (0.5 + r.random()), kind, "drawn (per_week)"])
        self.spans.sort()
        self.hits = collections.Counter()              # what met an outage, by kind of thing

    def at(self, kinds, t):
        """The span of one of these kinds that holds moment t, or None."""
        for sp in self.spans:
            if sp[0] > t:
                break
            if t < sp[1] and sp[2] in kinds:
                return sp
        return None

    def kinds_at(self, t):
        return {sp[2] for sp in self.spans if sp[0] <= t < sp[1]}

    def post_only(self, t):
        """Seconds of post-only mode left at t: a post_only outage, or the stretch after an engine restart. 0: none."""
        left = 0.0
        for sp in self.spans:
            if sp[0] > t:
                break
            if sp[2] == "post_only" and t < sp[1]:
                left = max(left, sp[1] - t)
            elif sp[2] == "engine" and sp[1] <= t < sp[1] + self.post_only_s:
                left = max(left, sp[1] + self.post_only_s - t)
        return left

    def order(self, t, post_only=False):
        """An order reaching Polymarket at t: None (the door is open) or (http, body) as Polymarket answers.
        http 0 with {"transport_error": ...}: the connection failed; http -1: no answer at all (the bot's own timeout)."""
        ks = self.kinds_at(t) if self.spans else ()
        if "all" in ks or "orders" in ks:
            self.hits["orders"] += 1
            how = str(self.cfg.get("orders_as", "502")).lower()
            if how == "timeout":
                return -1, {}
            if how == "refused":
                return 0, {"transport_error": "simulated outage: the connection was refused"}
            return 502, {"error": "Bad Gateway"}
        if "engine" in ks:
            self.hits["orders"] += 1
            return 425, {"error": TOO_EARLY}
        if "disabled" in ks:
            self.hits["orders"] += 1
            return 503, {"error": DISABLED}
        if "cancel_only" in ks:
            self.hits["orders"] += 1
            return 503, {"error": CANCEL_ONLY}
        left = self.post_only(t) if self.spans else 0.0
        if left > 0 and not post_only:
            self.hits["orders"] += 1
            return 503, {"error": POST_ONLY, "code": "post_only_mode", "retry_after_seconds": int(math.ceil(left))}
        return None

    def cancel(self, t):
        ks = self.kinds_at(t) if self.spans else ()
        if not ks:
            return None
        if "all" in ks or "orders" in ks:
            hit = (502, {"error": "Bad Gateway"})
        elif "engine" in ks:
            hit = (425, {"error": TOO_EARLY})
        elif "disabled" in ks:
            hit = (503, {"error": DISABLED})
        else:
            return None
        self.hits["cancels"] += 1
        return hit

    def read(self, t):
        """A read of Polymarket (an order, the trade list, the balance, a book over REST, Gamma)."""
        if not self.spans or self.at(("rest", "all"), t) is None:
            return None
        self.hits["reads"] += 1
        return 502, {"error": "Bad Gateway"}

    def feed_down(self, name, t):
        """Can a socket of this name ("book", "rtds", "bolt", "trade", "quote", "kline_1m", ...) not be opened at t?"""
        if not self.spans:
            return False
        ks = self.kinds_at(t)
        if not ks:
            return False
        base = "kline" if str(name).startswith("kline") else name
        if "all" in ks and base in ("book", "rtds", "bolt"):
            return True
        if "hl" in ks and base == "hl":
            return True
        return any(k in ks and base in names for k, names in FEEDS.items())

    def relayer_down(self, t):
        return bool(self.spans) and self.at(("relayer", "all"), t) is not None

    def node_down(self, t):
        """(2.4) The Polygon node the bot reads the chain through is out ([outages] node)."""
        return bool(self.spans) and self.at(("node",), t) is not None

    def feed_edges(self):
        """(moment, socket names, "drop" or "stall") for the start of every outage that takes a feed."""
        out = []
        for a, _, kind, _ in self.spans:
            if kind == "all":
                out.append((a, ("book", "rtds", "bolt"), "drop"))
            elif kind == "hl":
                out.append((a, ("hl",), "drop"))
            elif kind in FEEDS:
                out.append((a, FEEDS[kind], "stall" if kind.endswith("_stall") else "drop"))
        return out

    def report(self):
        return {"outages": [{"from": _iso(a), "seconds": round(b - a, 1), "kind": k, "why": w} for a, b, k, w in self.spans],
                "met_an_outage": dict(self.hits)}


# ------------------------------------------------------------------------------------------------ rate limits
class RateLimits:
    """Polymarket's limits. The windows: for each group of addresses a list of [requests, seconds] that slide (the limits
    Cloudflare keeps for it, by address of the sender). ask() counts one request and says whether it is inside every
    window of its groups; when it is not, how long until it would be. The buckets: one for orders and one for
    cancels per signer; tokens drip in at a rate up to a burst, a request takes one."""

    def __init__(self, cfg):
        self.rules = {}
        for group, wins in (cfg.get("limits") or {}).items():
            wins = [wins] if wins and not isinstance(wins[0], (list, tuple)) else wins
            self.rules[str(group)] = [(int(n), float(sec), []) for n, sec in wins]      # [.., the moments its requests were let in]
        self.over = str(cfg.get("over", "throttle")).lower()
        self.max_hold = float(cfg.get("throttle_max_s", 10.0) or 0.0)
        self.count = collections.Counter()             # requests asked, by group
        self.peak = {}                                 # (group, seconds) -> the most requests one window held
        self.refused = collections.Counter()
        self.held = collections.Counter()
        self.held_s = 0.0
        self.buckets = {}                              # "order" / "cancel" -> [rate, burst, tokens, when last looked at]
        for name, rate, burst in (("order", cfg.get("signer_orders_per_s"), cfg.get("signer_order_burst")),
                                  ("cancel", cfg.get("signer_cancels_per_s"), cfg.get("signer_cancel_burst"))):
            if float(rate or 0.0) > 0 and float(burst or 0.0) > 0:
                self.buckets[name] = [float(rate), float(burst), float(burst), None]     # full at the start
        self.low = {}                                  # the fewest tokens each bucket held

    @staticmethod
    def group_of(method, host, path):
        """The groups one web request counts in: its own address's, then the wider ones it also falls under."""
        h, p, m = str(host).lower(), str(path), str(method).upper()
        if "clob.polymarket" in h:
            first = p.strip("/").split("/")[0]
            if first in ("book", "price", "midpoint", "books", "prices", "midpoints"):
                return (first, "clob", "general")
            if p.startswith("/data/orders"):
                return ("data_orders", "clob", "general")
            if p.startswith("/data/trades"):
                return ("data_trades", "clob", "general")
            if p.startswith("/balance-allowance"):
                return ("balance_update" if "update" in p else "balance", "clob", "general")
            if p.startswith("/notifications"):
                return ("notifications", "ledger", "clob", "general")
            if p.startswith(("/order", "/trades", "/orders", "/data/order", "/cancel")):
                return (("order" if m == "POST" else "cancel" if m == "DELETE" else "ledger"), "clob", "general")
            return ("clob", "general")
        if "gamma-api" in h:
            if p.startswith("/markets"):
                return ("gamma_markets", "gamma_lists", "gamma", "general")
            if p.startswith("/events"):
                return ("gamma_events", "gamma_lists", "gamma", "general")
            return ("gamma", "general")
        if "data-api" in h:
            return ("data_api_trades", "data_api", "general") if p.startswith("/trades") else ("data_api", "general")
        if "relayer" in h and "polymarket" in h:
            return ("relayer", "general")
        return ("general",) if "polymarket" in h else ()

    def earliest(self, groups, t):
        """The first moment from t on at which one more request fits into every window of these groups: a window of N
        in S seconds has room once the N-th last request let in is S seconds old."""
        a = t
        for g in groups:
            for n, sec, times in self.rules.get(g, ()):
                if len(times) >= n and times[-n] + sec > a:
                    a = times[-n] + sec
        return a

    def admit(self, groups, a):
        """Lets a request in at moment a (now, or later for one that was held back)."""
        for g in groups:
            for n, sec, times in self.rules.get(g, ()):
                if times and a < times[-1]:
                    bisect.insort(times, a)
                else:
                    times.append(a)
                k = bisect.bisect_right(times, a) - bisect.bisect_right(times, a - sec)
                if k > self.peak.get((g, sec), 0):
                    self.peak[(g, sec)] = k
                if len(times) > 2 * n + 64:
                    del times[:len(times) - n]         # only the last N can ever matter

    def ask(self, groups, t):
        """One request at simulated moment t in these groups. (True, 0.0) when it is inside every limit, and it is
        counted in; else (False, seconds until it would be), and it is not."""
        for g in groups:
            self.count[g] += 1
        a = self.earliest(groups, t)
        if a > t:
            return False, a - t
        self.admit(groups, t)
        return True, 0.0

    def signer(self, t, which="order"):
        """The signer's bucket for orders or for cancels: (True, 0.0) when the request has a token, else (False, the
        seconds until one is there)."""
        b = self.buckets.get(which)
        if b is None:
            return True, 0.0
        if b[3] is not None:
            b[2] = min(b[1], b[2] + (t - b[3]) * b[0])
        b[3] = t
        if b[2] >= 1.0:
            b[2] -= 1.0
            if b[2] < self.low.get(which, b[1]):
                self.low[which] = b[2]
            return True, 0.0
        self.low[which] = 0.0
        return False, (1.0 - b[2]) / b[0]

    def report(self):
        out = {}
        for g, wins in sorted(self.rules.items()):
            if not self.count.get(g):
                continue
            out[g] = {"requests": int(self.count[g]),
                      "most_in_a_window": {f"{sec:g}s": f"{self.peak.get((g, sec), 0)} of {n}" for n, sec, _ in wins},
                      "refused": int(self.refused.get(g, 0)), "held_back": int(self.held.get(g, 0))}
        sig = {w: {"a_second": b[0], "at_once": b[1], "fewest_tokens_left": round(self.low.get(w, b[1]), 2),
                   "refused": int(self.refused.get("signer " + w + "s", 0))} for w, b in sorted(self.buckets.items())}
        return {"by_group": out, "held_back_s": round(self.held_s, 3), "signer_buckets": sig}


# ------------------------------------------------------------------------------------------------ a proxy
class Proxy:
    """Which connections go through a proxy, what that costs each way, and whether one is lost there."""

    def __init__(self, cfg, seed, env=None):
        import os
        self.cfg, self.seed = cfg, seed
        self.use = str(cfg.get("use", "bot")).lower()
        if self.use not in ("bot", "all", "none"):
            raise S.SettingsError('proxy.use is "bot", "all" or "none"')
        self.only = [str(x).lower() for x in (cfg.get("only") or [])]
        env = os.environ if env is None else env
        self.env_names = [n for n in ("HTTPS_PROXY", "ALL_PROXY", "HTTP_PROXY") if env.get(n) or env.get(n.lower())]
        self.env = bool(self.env_names)                # the environment the run was started in names a proxy
        self.calls = collections.Counter()

    def via(self, asked, address, what="requests"):
        """Does this connection go through the proxy? asked: the bot itself handed a proxy to the call."""
        if self.use == "none" or (self.use == "bot" and not asked):
            return False
        if self.only and not any(w in str(address).lower() for w in self.only):
            return False
        self.calls[what] += 1
        return True

    def orders(self):
        """The order sender (rust_clob) reads the environment's proxy by itself."""
        return bool(self.cfg.get("orders", True)) and self.via(self.env, "clob.polymarket.com", "orders")

    def leg(self, which, now):
        """Extra seconds on the way out ("out_ms") or back ("back_ms"). Its luck: the seed and the simulated ms."""
        ms, sd = float(self.cfg.get(which, 0.0)), float(self.cfg.get("sd_ms", 0.0))
        if ms <= 0:
            return 0.0
        z = random.Random(f"{self.seed}:proxy:{which}:{int(now * 1000)}").gauss(0.0, 1.0) if sd > 0 else 0.0
        return max(ms / 3.0, ms + sd * z) / 1000.0

    def lost(self, now, what="requests"):
        rate = float(self.cfg.get("fail_rate", 0.0))
        if rate <= 0 or random.Random(f"{self.seed}:proxy:lost:{what}:{int(now * 1000)}").random() >= rate:
            return False
        self.calls["lost"] += 1
        return True

    def next_drop(self, address, now):
        """The simulated moment the proxy next drops a socket to this address (drops_per_day), or None."""
        per_day = float(self.cfg.get("drops_per_day", 0.0))
        if per_day <= 0:
            return None
        return now + random.Random(f"{self.seed}:proxy:drop:{address}:{int(now * 1000)}").expovariate(per_day / 86400.0)

    def tell_bot(self, settings):
        """The network guard sets the environment's proxy variables aside for the run, so that no library can slip out
        through one; the bot reads them when it is loaded and so finds none. With proxy.use = "bot" the bot is told
        again that it has a proxy, with an address that is never connected to, and hands its calls one as on the
        server. Returns the names set."""
        told = []
        if self.use == "bot" and settings is not None:
            for name in self.env_names:
                try:
                    if hasattr(settings, name) and not getattr(settings, name):
                        setattr(settings, name, "http://proxy.simulated.invalid:9")
                        told.append(name)
                except Exception:
                    pass
        return told

    def report(self):
        return {"use": self.use, "the_environment_names_a_proxy": bool(self.env), "through_the_proxy": dict(self.calls)}


# ------------------------------------------------------------------------------------------------ the chain
class Chain:
    """A trade after its match: MATCHED, then MINED, then CONFIRMED; or RETRYING on the way; or FAILED for good."""

    def __init__(self, cfg, rng_for):
        self.cfg, self.rng_for = cfg, rng_for
        self.at_match = str(cfg.get("wallet_at", "match")).lower() != "mined"
        self.n = collections.Counter()
        self.gas = 0.0

    def _draw(self, r, name):
        lo, hi = self.cfg.get(name) or (0.0, 0.0)
        return float(lo) + (float(hi) - float(lo)) * r.random()

    def stamp(self, key, t, x=1.0):
        """What becomes of the trade matched at t. key names the trade (its luck is its own, as an order's is); x: how
        many times longer the chain takes just now (chain.slow).
        Returns {"mined": moment or inf, "confirmed": ..., "retry_from": moment or None, "failed_at": moment or None}."""
        r = self.rng_for("chain:" + str(key))
        u_retry, u_fail = r.random(), r.random()
        first = t + self._draw(r, "mine_s") * x
        again, conf = self._draw(r, "retry_s") * x, self._draw(r, "confirm_s") * x
        self.n["trades"] += 1
        if u_fail < float(self.cfg.get("fail_rate", 0.0)):
            self.n["failed"] += 1
            return {"mined": INF, "confirmed": INF, "retry_from": first, "failed_at": first + again}
        if u_retry < float(self.cfg.get("retry_rate", 0.0)):
            self.n["retried"] += 1
            return {"mined": first + again, "confirmed": first + again + conf, "retry_from": first, "failed_at": None}
        return {"mined": first, "confirmed": first + conf, "retry_from": None, "failed_at": None}

    @staticmethod
    def state(st, now):
        if st is None:
            return "CONFIRMED"
        if st["failed_at"] is not None and now >= st["failed_at"]:
            return "FAILED"
        if now >= st["confirmed"]:
            return "CONFIRMED"
        if now >= st["mined"]:
            return "MINED"
        if st["retry_from"] is not None and now >= st["retry_from"]:
            return "RETRYING"
        return "MATCHED"

    def redeem_fails(self, key):
        if self.rng_for("chain:redeem:" + str(key)).random() < float(self.cfg.get("redeem_fail_rate", 0.0)):
            self.n["redeems_failed"] += 1
            return True
        return False

    def paid_gas(self, what):
        g = float(self.cfg.get("gas_usd", 0.0))
        if g > 0:
            self.gas += g
            self.n["gas_" + what] += 1

    def report(self):
        return {"trades": int(self.n["trades"]), "retried": int(self.n["retried"]), "failed_for_good": int(self.n["failed"]),
                "redeems_the_relayer_failed": int(self.n["redeems_failed"]), "gas_usd": round(self.gas, 4),
                "balance_moves_at": "the match" if self.at_match else "the mining"}


# ------------------------------------------------------------------------------------------------ one run's world
class Connections:
    """The services' limits on sockets ([connections]), as each documents them (read 17 Dec 2026):
      Binance      developers.binance.com/docs/binance-spot-api-docs/web-socket-streams: 5 frames a second from the client on a
                   connection (past it: disconnected), 1024 streams a connection, 300 connections per 5 minutes per address,
                   a connection lives 24 hours
      Polymarket   docs.polymarket.com/nex/websocket-feeds.md: /ws/market and /ws/user have no connection limit; the beta
                   addresses 50 (market) and 20 (user) per address; the client pings every 10 s, idle connections close.
                   Live-data (docs.polymarket.com/api-reference/websockets/live-data-channel): 64 subscriptions and 20
                   subscribe frames a second per connection, 64 kB a frame; an error, then closed with code 4008
      Hyperliquid  hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/rate-limits-and-user-limits, per address: 10
                   sockets, 30 new connections a minute, 1000 subscriptions, 2000 frames a minute
    A limit set to 0 is off. Each run is one program on one address; others_open says what other programs there hold."""
    GROUP = {"trade": "binance", "quote": "binance", "book": "polymarket", "user": "polymarket", "rtds": "live", "bolt": "live", "hl": "hyperliquid"}

    def __init__(self, cfg, sim):
        self.c, self.sim = cfg, sim
        self.open = collections.defaultdict(set)       # service -> its open sockets
        self.new = collections.defaultdict(collections.deque)      # service -> when each recent connection was made
        self.sent = {}                                 # socket -> the times of its recent frames
        self.hl_sent = collections.deque()
        self.subs = collections.Counter()              # socket (live) or "hyperliquid" -> subscriptions held
        self.streams = {}                              # Binance socket -> the streams it carries (its address's, and the subscribed)
        self.last = {}                                 # socket -> when the bot last sent anything on it
        self.hits = collections.Counter()              # what met a limit
        self.others = {str(k).lower(): int(v) for k, v in (cfg.get("others_open") or {}).items()}
        self.on = any(float(v or 0) > 0 for k, v in cfg.items() if k != "others_open")

    def group(self, kind, url=""):
        g = self.GROUP.get(kind) or ("binance" if str(kind).startswith("kline_") else None)
        u = str(url).lower()
        if g == "polymarket" and "/beta/ws/" in u:
            return "polymarket_beta_user" if u.split("?")[0].rstrip("/").endswith("/user") else "polymarket_beta_market"
        return g

    @staticmethod
    def _url_streams(url):
        """The streams a Binance address itself names: /ws/<stream> or /stream?streams=a/b/c."""
        u = str(url)
        if "streams=" in u:
            return [x for x in u.split("streams=", 1)[1].split("&")[0].split("/") if x]
        tail = u.split("?")[0].rstrip("/").rsplit("/ws", 1)
        return [tail[1].strip("/")] if len(tail) == 2 and tail[1].strip("/") else []

    def refused(self, kind, url, now):
        """A new connection: None to let it in, or (status, words) of the refusal."""
        if not self.on:
            return None
        g, c = self.group(kind, url), self.c
        if g == "binance" and int(c["binance_streams"]) > 0 and len(self._url_streams(url)) > int(c["binance_streams"]):
            self.hits["binance: too many streams on one connection"] += 1
            return 400, f"too many streams in one address (the limit is {int(c['binance_streams'])} on one connection)"
        most = {"hyperliquid": int(c["hl_open"]), "polymarket_beta_market": int(c["polymarket_beta_market"]),
                "polymarket_beta_user": int(c["polymarket_beta_user"])}.get(g, 0)
        if most > 0 and len(self.open[g]) + self.others.get(g, 0) >= most:
            self.hits[g + ": too many open"] += 1
            return 429, f"too many connections ({most} at once from one address)"
        per, span = {"binance": (int(c["binance_new_per_5min"]), 300.0), "hyperliquid": (int(c["hl_new_per_min"]), 60.0)}.get(g, (0, 0.0))
        if per > 0:
            q = self.new[g]
            while q and q[0] <= now - span:
                q.popleft()
            if len(q) >= per:
                self.hits[g + ": connecting too fast"] += 1
                return 429, f"too many new connections ({per} in {span:g} s from one address)"
        return None

    def opened(self, ws, kind, now):
        if not self.on:
            return
        g = self.group(kind, ws.url)
        if g is None:
            return
        ws.conn_group = g
        self.open[g].add(ws)
        self.new[g].append(now)
        self.last[ws] = now
        loop, c = self.sim.loop, self.c
        if g == "binance" and float(c["binance_life_h"]) > 0:
            loop.call_at(now + float(c["binance_life_h"]) * 3600.0, self._end, ws, "binance: 24 hours old", 1001)
        if g == "polymarket" and float(c["polymarket_idle_s"]) > 0:
            loop.call_at(now + float(c["polymarket_idle_s"]), self._idle, ws)

    def _end(self, ws, why, code):
        if not ws.closed:
            self.hits[why] += 1
            self.sim.world.dropped[why] += 1
            self._note_end(ws, why)
            self.closed(ws)
            ws.drop(code)
            if ws.handler is not None:                 # (2.4) the far end has let go of it: nothing is made for it any more
                ws.handler.on_close(ws)

    def _note_end(self, ws, why):
        """sockets.csv: this service's own limit ended the socket (services.note_socket)."""
        ws.why_ended = why
        if not getattr(ws, "end_noted", False) and ws.handler is not None:
            ws.end_noted = True
            self.sim.services.note_socket(ws.handler.name, "end", why, ws)

    def _idle(self, ws):
        if ws.closed:
            return
        idle, now = float(self.c["polymarket_idle_s"]), self.sim.clock.now
        if now - self.last.get(ws, now) >= idle - 1e-9:
            return self._end(ws, "polymarket: silent too long", 1001)
        self.sim.loop.call_at(self.last[ws] + idle, self._idle, ws)

    def said(self, ws, text):
        """The bot sent a frame on a socket. -> None, or an error object the far end sends back before it closes."""
        g = getattr(ws, "conn_group", None)
        if not self.on or g is None or ws.closed:
            return None
        c, now = self.c, self.sim.clock.now
        self.last[ws] = now
        t = str(text)
        if g == "binance":
            per = float(c["binance_msgs_per_s"])
            q = self.sent.setdefault(ws, collections.deque())
            q.append(now)
            while q and q[0] <= now - 1.0:
                q.popleft()
            if per > 0 and len(q) > per:
                return self._end(ws, "binance: too many frames a second", 1008)
            most = int(c["binance_streams"])
            if most > 0 and '"method"' in t:           # SUBSCRIBE / UNSUBSCRIBE: the streams this one connection carries
                try:
                    msg = json.loads(t)
                    names = [str(x) for x in (msg.get("params") or [])]
                    method = str(msg.get("method") or "").upper()
                except (ValueError, AttributeError):
                    names, method, msg = [], "", {}
                have = self.streams.setdefault(ws, set(self._url_streams(ws.url)))
                if method == "SUBSCRIBE":
                    if len(have | set(names)) > most:
                        self.hits["binance: too many streams on one connection"] += 1
                        ws.feed_obj({"error": {"code": 2, "msg": f"Invalid request: more than {most} streams on one connection (simulated: "
                                                                 "Binance documents the limit, the words are the simulator's)"}, "id": msg.get("id")})
                        return "refused"
                    have |= set(names)
                elif method == "UNSUBSCRIBE":
                    have -= set(names)
        elif g == "live":
            if float(c["live_frame_kb"]) > 0 and len(t.encode("utf-8", "replace")) > float(c["live_frame_kb"]) * 1024.0:
                return self._kick(ws, "frame_too_large", "live-data: frame too large")
            low = t.lower()
            if "subscribe" in low:
                per = float(c["live_frames_per_s"])
                q = self.sent.setdefault(ws, collections.deque())
                q.append(now)
                while q and q[0] <= now - 1.0:
                    q.popleft()
                if per > 0 and len(q) > per:
                    return self._kick(ws, "rate_limited", "live-data: too many subscribe frames a second")
                if "unsubscribe" not in low:
                    self.subs[ws] += max(1, low.count('"topic"') or low.count('"channel"'))
                    if int(c["live_subs"]) > 0 and self.subs[ws] > int(c["live_subs"]):
                        return self._kick(ws, "sub_limit", "live-data: too many subscriptions")
        elif g == "hyperliquid":
            per = float(c["hl_msgs_per_min"])
            q = self.hl_sent
            q.append(now)
            while q and q[0] <= now - 60.0:
                q.popleft()
            if per > 0 and len(q) > per:
                return self._end(ws, "hyperliquid: too many frames a minute", 1008)
            low = t.lower()
            if '"subscribe"' in low and '"unsubscribe"' not in low:
                self.subs["hyperliquid"] += 1
                if int(c["hl_subs"]) > 0 and self.subs["hyperliquid"] + self.others.get("hyperliquid_subs", 0) > int(c["hl_subs"]):
                    self.hits["hyperliquid: too many subscriptions"] += 1
                    ws.feed_obj({"channel": "error", "data": "Cannot track more than %d total subscriptions" % int(c["hl_subs"])})
                    return "refused"
        return None

    def _kick(self, ws, code, why):
        self.hits[why] += 1
        ws.feed_obj({"v": 1, "type": "error", "code": code, "message": why})
        self.sim.world.dropped[why] += 1
        self._note_end(ws, why)
        self.closed(ws)
        ws.drop(4008)
        return "closed"

    def closed(self, ws):
        g = getattr(ws, "conn_group", None)
        if g is not None:
            self.open[g].discard(ws)
        self.sent.pop(ws, None)
        self.last.pop(ws, None)
        self.subs.pop(ws, None)

    def report(self):
        return {"met_a_limit": dict(self.hits), "open_at_the_end": {g: len(v) for g, v in self.open.items() if v}}


class World:
    """The four above for one run, and the one question each seam of the simulator asks."""

    def __init__(self, sim):
        self.sim = sim
        cfg = sim.cfg
        self.outages = Outages(cfg["outages"], sim.t0, sim.t_stop, sim.rng_for)
        self.limits = RateLimits(cfg["rate_limits"])
        self.proxy = Proxy(cfg["proxy"], sim.seed)
        self.chain = Chain(cfg["chain"], sim.rng_for)
        self.conn = Connections(cfg["connections"], sim)       # (2.1) the services' limits on sockets
        self.dropped = collections.Counter()           # sockets closed from the far end, by why
        self.silenced = 0                              # messages a stalled socket never got
        if str(cfg["rate_limits"].get("over", "throttle")).lower() not in ("429", "throttle"):
            raise S.SettingsError('rate_limits.over is "429" or "throttle"')
        if str(cfg["chain"].get("states", "nex")).lower() not in ("nex", "clob"):
            raise S.SettingsError('chain.states is "nex" or "clob"')
        if str(cfg["chain"].get("wallet_at", "match")).lower() not in ("match", "mined"):
            raise S.SettingsError('chain.wallet_at is "match" or "mined"')
        if str(cfg["outages"].get("orders_as", "502")).lower() not in ("502", "refused", "timeout"):
            raise S.SettingsError('outages.orders_as is "502", "refused" or "timeout"')

    # --- an order at Polymarket's door (exchange._arrive)
    def order(self, o, now, counted=False):
        """None: the door is open. (http, body): what answers it instead of the book. ("hold", seconds): it is held back
        in front of Polymarket that long (rate_limits.over = "throttle") and comes again, counted already."""
        hit = self.outages.order(now, bool(o.post_only))
        if hit is not None or counted:
            return hit
        ok, wait = self.limits.signer(now, "order")
        if not ok:                                     # the signer's own bucket: always a refusal
            self.limits.refused["signer orders"] += 1
            return 429, {"error": TOO_MANY, "retry_after_seconds": int(math.ceil(wait))}
        http, body, hold = self._limit(("order", "clob", "general"), now)
        if http is not None:
            return http, body
        return ("hold", hold) if hold > 0 else None

    # --- a cancel or a read through the order client (trader.SimClob)
    def client_call(self, kind, now):
        """kind: "cancel", "ledger" (an order, the trade list) or "balance". Returns (http, body, seconds to hold it
        back): http None when it goes through."""
        if kind == "relayer":                          # (a relayer outage answers in exchange.redeem, with the relayer's words)
            return self._limit(("relayer", "general"), now)
        hit = self.outages.cancel(now) if kind == "cancel" else self.outages.read(now)
        if hit is not None:
            return hit[0], hit[1], 0.0
        if kind == "cancel":
            ok, wait = self.limits.signer(now, "cancel")
            if not ok:
                self.limits.refused["signer cancels"] += 1
                return 429, {"error": TOO_MANY, "retry_after_seconds": int(math.ceil(wait))}, 0.0
        return self._limit((kind, "clob", "general"), now)

    # --- a web request through one of the three libraries (services.http)
    def request(self, method, host, path, now):
        h = str(host).lower()
        if "polymarket" in h:
            hit = self.outages.read(now)
            if hit is not None:
                return hit[0], hit[1], 0.0
        elif "binance" in h and self.outages.at(("binance",), now) is not None:
            self.outages.hits["reads"] += 1
            return 502, {"error": "Bad Gateway"}, 0.0
        elif "hyperliquid" in h and self.outages.at(("hl",), now) is not None:
            self.outages.hits["reads"] += 1
            return 502, {"error": "Bad Gateway"}, 0.0
        elif self.outages.spans and self.outages.node_down(now) and self.sim.services is not None and self.sim.services.is_node(h + str(path)):
            self.outages.hits["node_calls"] += 1         # (2.4) [outages] node: a call to the bot's Polygon node
            return 502, {"error": "Bad Gateway"}, 0.0
        return self._limit(RateLimits.group_of(method, host, path), now)

    def _limit(self, groups, now):
        """(None, None, 0.0): let in. (None, None, seconds): held back that long and then let in (over = "throttle").
        (429, body, 0.0): refused (over = "429", or it would have been held back longer than throttle_max_s)."""
        if not groups:
            return None, None, 0.0
        ok, wait = self.limits.ask(groups, now)
        if ok:
            return None, None, 0.0
        if self.limits.over == "throttle" and wait <= self.limits.max_hold:
            self.limits.admit(groups, now + wait)      # its place in the queue: nothing asked later gets in before it
            self.limits.held[groups[0]] += 1
            self.limits.held_s += wait
            return None, None, wait
        self.limits.refused[groups[0]] += 1
        return 429, {"error": TOO_MANY, "retry_after_seconds": int(math.ceil(wait))}, 0.0

    # --- a socket
    def socket_refused(self, name, now):
        return self.outages.feed_down(name, now)

    def start(self):
        """Books what happens to the bot's open sockets at the start of every outage that takes a feed: dropped (closed
        from the far end; the bot's reconnect then meets a refused connection until the outage is over) or stalled."""
        loop = self.sim.loop
        notice = float((self.sim.cfg.get("connections") or {}).get("binance_shutdown_notice_s", 0.0) or 0.0)
        for at, names, how in self.outages.feed_edges():
            if self.sim.t0 <= at < self.sim.t_stop:
                loop.call_at(at, self._drop, names, how)
                # (2.4) Binance says so first when a server is about to shut down: its serverShutdown event
                if notice > 0 and how == "drop" and "trade" in names and at - notice >= self.sim.t0:
                    from sim_services import Beat         # a step of the replay's (a message of Binance's), not a timer of the bot's loop
                    b = Beat(at - notice, None, ())
                    b.fn, b.args, b.kind, b.feed = self._shutdown_notice, (names, b), "binance", "Binance's serverShutdown notices"
                    self.sim.services.replay.add(b)

    def _shutdown_notice(self, names, beat=None):
        """connections.binance_shutdown_notice_s: every open Binance socket is sent Binance's serverShutdown event (a raw
        stream: the event itself; a combined stream: under "stream": "!serverShutdown"), over that connection's own path
        like every message; the bot's work for it is a Binance message's (a candle socket's: a candle message's). A socket
        that has gone silent gets nothing. -> False when no socket was open (the replay then counts no message)."""
        svc, now = self.sim.services, self.sim.clock.now
        ms, sent = int(round(now * 1000.0)), 0
        for name in list(svc.socks):
            base = "kline" if name.startswith("kline") else name
            if base not in names:
                continue
            for ws in list(svc.socks[name]):
                if ws.closed or ws.dead:
                    continue
                ev = '{"e":"serverShutdown","E":%d}' % ms
                svc.send(ws, ('{"stream":"!serverShutdown","data":%s}' % ev) if "streams=" in str(getattr(ws, "url", "")) else ev, now)
                svc.charge("kline" if base == "kline" else "binance")
                sent += 1
                try:
                    svc.note_socket(name, "notice", "serverShutdown", ws)
                except Exception:
                    pass
        return bool(sent)

    def _drop(self, names, how):
        self.sim.free = True                           # the far end's doing: it costs the bot no thinking time
        svc = self.sim.services
        for name in list(svc.socks):
            base = "kline" if name.startswith("kline") else name
            if base not in names:
                continue
            for ws in list(svc.socks[name]):
                if ws.closed or ws.dead:
                    continue
                self.dropped["an outage" if how == "drop" else "stalled, not closed"] += 1
                ws.why_ended = "an outage" if how == "drop" else "stalled, not closed"
                if how == "stall":
                    ws.dead = True                     # open, and silent from now on: only the bot's own watch can notice
                    if hasattr(ws, "went_dead"):       # (2.4: ... or the library's own: aiohttp's heartbeat, websockets' keepalive)
                        ws.went_dead()
                        ws.went_dead_keepalive()
                else:
                    ws.drop(1006)
                if ws.handler is not None:
                    ws.handler.on_close(ws)            # the far end has let go of it: nothing is made for it any more

    def proxied_socket(self, ws):
        """proxy.drops_per_day: books the moment the proxy drops this socket."""
        t = self.proxy.next_drop(ws.url, self.sim.clock.now)
        if t is not None and t < self.sim.t_stop:
            self.sim.loop.call_at(t, self._drop_one, ws)

    def _drop_one(self, ws):
        self.sim.free = True
        if not ws.closed and not ws.dead:
            self.dropped["the proxy"] += 1
            ws.why_ended = "the proxy"
            ws.drop(1006)
            if ws.handler is not None:
                ws.handler.on_close(ws)

    def report(self):
        out = dict(self.outages.report())
        fr = dict(getattr(self.sim.services, "frames", None) or {})
        if fr:                                         # (2.4) frames that are no messages
            out["pings_and_pongs"] = {k: int(v) for k, v in sorted(fr.items())}
        out["sockets_dropped"] = dict(self.dropped)
        out["messages_a_stalled_socket_never_got"] = int(self.silenced)
        out["rate_limits"] = self.limits.report()
        out["proxy"] = self.proxy.report()
        out["chain"] = self.chain.report()
        out["connections"] = self.conn.report()
        return out


# ==== chainfeed
"""The chain's price feed (2.4): Chainlink's BTC/USD answer on Polygon, as a Polygon node answers for it.

The bot keeps a websocket open to a Polygon node (its chainlink.polygon_wss_url) and asks the price feed's contract for
its latest answer when it connects and every 5 seconds after (eth_call latestRoundData); it also asks to be sent the
contract's AnswerUpdated logs (eth_subscribe). Every answer wakes its entry check, and while Polymarket's own price
sockets have given it no price the chain's answer IS its price and its windows' strike.

What is here
  rounds      the feed's answers over time: (the block's own time, the answer, its round number)
                from DATA   <prepared data>/chain/<symbol>_rounds.csv, the rounds as the chain has them
                            (sim_chain.py download reads them from a Polygon node of yours)
                from a MODEL of how the feed is written, over the settlement-price recording: a new answer is due when the
                            price is deviation_pct away from the last answer or heartbeat_s have passed since it; it is on
                            the chain write_s later, at the next block (block_s)
  the node    what a node says to eth_call (latestRoundData, decimals, aggregator, description, latestAnswer, latestRound,
              latestTimestamp, version, getRoundData), eth_chainId, eth_blockNumber, eth_subscribe, eth_unsubscribe; and
              the logs it sends a subscription whose filter matches

Two facts of the real chain this keeps, because a bot's filter either matches them or hears nothing:
  * the event is AnswerUpdated(int256 indexed current, uint256 indexed roundId, uint256 updatedAt); its topic is the
    Keccak-256 of "AnswerUpdated(int256,uint256,uint256)" (TOPIC_ANSWER below);
  * the address a bot reads (the feed's PROXY) forwards reads to the aggregator contract behind it and writes no logs of
    its own: the logs carry the AGGREGATOR's address (what the proxy's aggregator() returns). [chainlink] logs_from =
    "proxy" makes them carry the proxy's address instead, to try a bot against that.
"""
import csv
import math
import os
import random

import numpy as np

# Keccak-256 of the events' signatures (written in groups of eight digits)
TOPIC_ANSWER = "0x" + "0559884f" "d3a460db" "3073b7fc" "896cc779" "86f16e37" "8210ded4" "3186175b" "f646fc5f"      # AnswerUpdated(int256,uint256,uint256)
TOPIC_NEW_ROUND = "0x" + "0109fc6f" "55cf4068" "9f02fbaa" "d7af7fe7" "bbac8a3d" "2186600a" "fc7d3e10" "cac60271"   # NewRound(uint256,address,uint256)
SELECTORS = {"feaf968c": "latestRoundData", "313ce567": "decimals", "245a7bfc": "aggregator", "7284e416": "description",
             "50d25bcd": "latestAnswer", "8205bf6a": "latestTimestamp", "668a0f02": "latestRound", "54fd4d50": "version",
             "9a6fc8f5": "getRoundData", "58303b10": "phaseId", "b5ab58dc": "getAnswer", "b633620c": "getTimestamp"}
STAND_IN_WSS = "wss://polygon-node.sim.invalid/ws"            # what the run's copy of the bot's config gets in place of your node's
STAND_IN_RPC = "https://polygon-node.sim.invalid/rpc"         # address ([chainlink] socket); nothing leaves the machine
UNDERLYING = "0x" + "00" * 17 + "a66e6a"                      # the made-up address of the aggregator behind the proxy
PHASE = 1                                                     # the proxy's phase: a proxy round id is (phase << 64) | the aggregator's
CHAIN_ID = 137                                                # Polygon
HOSTS = ("polygon", "alchemy", "matic", "ankr.com", "1rpc.io", "llamarpc", "publicnode", "drpc.org", "infura", "quiknode",
         "quicknode", "chainstack", "sim.invalid")


def word(n):
    """One 32-byte word of a contract's answer, as hex (a number below zero in two's complement)."""
    return "%064x" % (int(n) % (1 << 256))


def model_rounds(t, p, deviation_pct=0.1, heartbeat_s=27.0, write_s=6.0, block_s=2.0, spread_s=0.0, seed=0, first=None):
    """The feed's answers as its rules write them over a price series (t rising, in unix seconds; p the price).
    -> (block time, answer, round number) arrays. The first answer is the first price, on the chain from before the
    series (first: (block time, price) of an answer already there). A new answer is DUE at the first price that is
    deviation_pct percent away from the last answer, or heartbeat_s after the last answer's block; it carries the price
    of that moment and is on the chain at the first block at least write_s (plus up to spread_s, drawn per answer) later.
    While one is on its way no other starts."""
    t, p = np.asarray(t, dtype=np.float64), np.asarray(p, dtype=np.float64)
    tb, ans = [], []
    if not len(t):
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    dev, hb, blk = float(deviation_pct) / 100.0, float(heartbeat_s), max(1e-3, float(block_s))
    last_t, last_p = (float(first[0]), float(first[1])) if first else (math.floor(t[0] / blk) * blk, float(p[0]))
    tb.append(last_t)
    ans.append(last_p)
    rnd = random.Random(f"{seed}:chain:write")
    due_at, due_p = None, None
    for i in range(len(t)):
        ti, pi = float(t[i]), float(p[i])
        if due_at is not None and ti >= due_at:                # (it is on the chain by now)
            last_t, last_p = due_at, due_p
            tb.append(last_t)
            ans.append(last_p)
            due_at = None
        if due_at is None and (abs(pi - last_p) >= dev * last_p or ti - last_t >= hb):
            extra = rnd.random() * float(spread_s) if spread_s > 0 else 0.0
            due_at, due_p = math.ceil((ti + float(write_s) + extra) / blk) * blk, pi
    if due_at is not None:                                     # the last one on its way lands after the series' end
        tb.append(due_at)
        ans.append(due_p)
    return np.asarray(tb), np.asarray(ans), np.arange(1, len(tb) + 1, dtype=np.int64)


def rounds_file(data, symbol="BTCUSDT"):
    return os.path.join(data, "chain", str(symbol).lower().replace("usdt", "usd") + "_rounds.csv")


def load_rounds(data, symbol="BTCUSDT"):
    """<data>/chain/<symbol>_rounds.csv (unix, price, round[, block]) -> (block time, answer, round number) arrays, or None."""
    path = rounds_file(data, symbol)
    if not os.path.isfile(path):
        return None
    tb, ans, rid = [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                tb.append(float(row["unix"]))
                ans.append(float(row["price"]))
                rid.append(int(row.get("round") or len(rid) + 1))
            except (KeyError, ValueError):
                continue
    if not tb:
        return None
    o = np.argsort(np.asarray(tb), kind="stable")
    return np.asarray(tb)[o], np.asarray(ans)[o], np.asarray(rid, dtype=np.int64)[o]


def rounds_for(cfg, store, seed, t_from, t_to):
    """The rounds a run or a layout of [t_from, t_to] goes by -> (block time, answer, round number, where they are from).
    [chainlink] source: "data" (the prepared file; an error when it does not cover the span), "model", or "auto" (the
    file when it covers the span, else the model)."""
    ck = cfg["chainlink"]
    src = str(ck.get("source", "auto"))
    symbol = str(cfg["bot"]["symbol"])
    got = load_rounds(store.folder, symbol) if src in ("auto", "data") else None
    if got is not None:
        tb, ans, rid = got
        covers = len(tb) and tb[0] <= t_from + 60.0 and tb[-1] >= t_to - 120.0
        if covers or src == "data":
            if not covers:
                raise ValueError(f"chainlink.source = \"data\": {rounds_file(store.folder, symbol)} does not cover the run "
                                 "(sim_chain.py download --from ... --to ...)")
            return tb, ans, rid, "data"
    elif src == "data":
        raise ValueError(f"chainlink.source = \"data\": no {rounds_file(store.folder, symbol)} (sim_chain.py download)")
    from sim_clock import day_of
    ts, ps = [], []
    d = int((t_from - 900.0) // 86400) * 86400
    while d <= t_to + 600.0:
        o = store.oracle(day_of(d)) if store.has_day("oracle", day_of(d)) else None
        if o is not None and len(o["t_src"]):
            ts.append(np.asarray(o["t_src"], dtype=np.float64) / 1e6)
            ps.append(np.asarray(o["px"], dtype=np.float64))
        d += 86400
    if not ts:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), "model (no settlement-price recording: no answers)"
    t, p = np.concatenate(ts), np.concatenate(ps)
    o = np.argsort(t, kind="stable")
    t, p = t[o], p[o]
    tb, ans, rid = model_rounds(t, p, ck["deviation_pct"], ck["heartbeat_s"], ck["write_s"], ck["block_s"], ck.get("write_spread_s", 0.0), seed)
    return tb, ans, rid, "model"


class ChainFeed:
    """The feed as one node knows it: the rounds, and what the node answers at a moment."""

    def __init__(self, cfg, tb, ans, rid, where):
        ck = cfg["chainlink"]
        self.tb, self.ans, self.rid, self.where = np.asarray(tb, dtype=np.float64), np.asarray(ans, dtype=np.float64), np.asarray(rid, dtype=np.int64), where
        self.decimals = int(ck.get("decimals", 8))
        self.seen_s = max(0.0, float(ck.get("seen_ms", 0.0))) / 1000.0        # a node has a block this long after the block's own time
        self.block_s = max(1e-3, float(ck.get("block_s", 2.0)))
        self.logs_from = str(ck.get("logs_from", "aggregator"))
        self.t_seen = self.tb + self.seen_s
        self.calls = {}                                         # what was asked, by name: the run's summary

    def latest(self, t):
        """The index of the newest round the node has at moment t (-1: none yet)."""
        return int(np.searchsorted(self.t_seen, t, side="right")) - 1

    def price(self, t):
        i = self.latest(t)
        return float(self.ans[i]) if i >= 0 else None

    def _round_id(self, i):
        return (PHASE << 64) | int(self.rid[i])

    def block_number(self, t):
        return int(t // self.block_s)

    def call(self, to, data, t):
        """eth_call's result at moment t: the hex string a node returns, or None for a call the feed's contract has not
        (the node then answers "execution reverted")."""
        sel = str(data or "")[2:10].lower()
        name = SELECTORS.get(sel)
        self.calls[name or "another call"] = self.calls.get(name or "another call", 0) + 1
        i = self.latest(t)
        if name is None:
            return None
        if name == "decimals":
            return "0x" + word(self.decimals)
        if name == "aggregator":
            return "0x" + word(int(UNDERLYING, 16))
        if name == "description":                               # a string: offset, length, the bytes
            s = b"BTC / USD"
            return "0x" + word(32) + word(len(s)) + s.hex().ljust(64, "0")
        if name == "version":
            return "0x" + word(4)
        if name == "phaseId":
            return "0x" + word(PHASE)
        if i < 0:
            return None                                         # no data present: the contract reverts
        answer, when = int(round(float(self.ans[i]) * 10 ** self.decimals)), int(self.tb[i])
        if name == "latestRoundData":
            return "0x" + word(self._round_id(i)) + word(answer) + word(when) + word(when) + word(self._round_id(i))
        if name == "latestAnswer":
            return "0x" + word(answer)
        if name == "latestTimestamp":
            return "0x" + word(when)
        if name == "latestRound":
            return "0x" + word(self._round_id(i))
        arg = str(data or "")[10:74]
        try:
            want = int(arg, 16) & ((1 << 64) - 1)
        except ValueError:
            return None
        j = int(np.searchsorted(self.rid, want))
        if j > i or j >= len(self.rid) or int(self.rid[j]) != want:
            return None
        a_j, w_j = int(round(float(self.ans[j]) * 10 ** self.decimals)), int(self.tb[j])
        if name == "getRoundData":
            return "0x" + word(self._round_id(j)) + word(a_j) + word(w_j) + word(w_j) + word(self._round_id(j))
        if name == "getAnswer":
            return "0x" + word(a_j)
        if name == "getTimestamp":
            return "0x" + word(w_j)
        return None

    def rpc(self, method, params, now, proxy=None, over_socket=True):
        """A node's answer to one JSON-RPC method at moment `now` -> ("ok", result), ("err", code, text), or None for a
        method that is not the feed's business here (subscriptions live with the socket: services.chain_rpc).
        proxy: the address this caller reads the feed at, when known (logs_from = "proxy")."""
        params = params or []
        if method == "eth_call":
            call = params[0] if params and isinstance(params[0], dict) else {}
            res = self.call(call.get("to"), call.get("data") or call.get("input"), now)
            return ("ok", res) if res is not None else ("err", 3, "execution reverted")
        if method == "eth_chainId":
            return "ok", hex(CHAIN_ID)
        if method == "net_version":
            return "ok", str(CHAIN_ID)
        if method == "eth_blockNumber":
            return "ok", hex(self.block_number(now - self.seen_s))
        if method == "web3_clientVersion":
            return "ok", "tog-sim/chain"
        if method == "eth_getBlockByNumber":
            n = self.block_number(now - self.seen_s)
            if params and isinstance(params[0], str) and params[0].startswith("0x"):
                n = min(n, int(params[0], 16))
            return "ok", {"number": hex(n), "timestamp": hex(int(n * self.block_s)), "hash": "0x" + word(n * 7919 + 1),
                          "parentHash": "0x" + word((n - 1) * 7919 + 1), "transactions": []}
        if method == "eth_getLogs":
            flt = params[0] if params and isinstance(params[0], dict) else {}
            head = self.block_number(now - self.seen_s)

            def blk(v, default):
                return int(v, 16) if isinstance(v, str) and v.startswith("0x") else default
            lo, hi = blk(flt.get("fromBlock"), head), min(head, blk(flt.get("toBlock"), head))
            addr = flt.get("address")
            out = []
            a, b = int(np.searchsorted(self.tb, lo * self.block_s, side="left")), int(np.searchsorted(self.tb, (hi + 1) * self.block_s, side="left"))
            for i in range(a, min(b, self.latest(now) + 1)):
                log = self.log(i, proxy or (addr if isinstance(addr, str) else None))
                if self.matches(flt, log):
                    out.append(log)
                if len(out) > self.max_logs:
                    return "err", -32005, f"query returned more than {self.max_logs} results"
            return "ok", out
        return None

    max_logs = 10000                                            # (a node refuses a logs query with more results than its limit)

    def log(self, i, proxy):
        """Round i's AnswerUpdated log as a node hands it to a subscription. proxy: the address the bot reads (the logs
        carry the aggregator's address behind it, unless [chainlink] logs_from = "proxy")."""
        answer, when = int(round(float(self.ans[i]) * 10 ** self.decimals)), int(self.tb[i])
        blk = self.block_number(float(self.tb[i]))
        return {"address": (str(proxy).lower() if self.logs_from == "proxy" and proxy else UNDERLYING),
                "topics": [TOPIC_ANSWER, "0x" + word(answer), "0x" + word(int(self.rid[i]))], "data": "0x" + word(when),
                "blockNumber": hex(blk), "blockHash": "0x" + word(blk * 7919 + 1), "transactionHash": "0x" + word(blk * 104729 + int(self.rid[i])),
                "transactionIndex": "0x0", "logIndex": "0x0", "removed": False}

    @staticmethod
    def matches(flt, log):
        """Does a subscription's filter take this log? As a node: the address (one, or a list) must be the log's, and
        each topic the filter names (None: any; a list: any of them) must be the log's topic at that place."""
        flt = flt or {}
        addr = flt.get("address")
        if addr:
            addrs = [addr] if isinstance(addr, str) else list(addr)
            if str(log["address"]).lower() not in [str(a).lower() for a in addrs]:
                return False
        for k, want in enumerate(flt.get("topics") or []):
            if want is None:
                continue
            if k >= len(log["topics"]):
                return False
            wants = [want] if isinstance(want, str) else list(want)
            if str(log["topics"][k]).lower() not in [str(w).lower() for w in wants]:
                return False
        return True


# ==== withdraw
"""The hand at the wallet ([withdrawals]): money taken out, money put in, START and Reset pressed.

What the bot does about its own balance is the bot's code and runs as it is: its balance alert (a Telegram message when
the equity reaches withdraw_trigger_balance; it moves nothing), its Balance Limits (an alert and, if set, a pause at an
upper or lower amount), its halt and Daily Stop-Loss on the equity it reads, a day stop that follows deposits and
withdrawals. Nothing in the bot takes money out. A person does, and that person is this file: when to act (a plan of
moments, an amount reached, the bot's own alert, the bot's own pause), how long that takes (the person, then the
transfer), what can go wrong (a transfer that fails and is tried again), and what the person presses afterwards (START
when the bot paused itself; Reset Active Halt, which also gives the Daily Stop-Loss a fresh start-of-day balance).

It matters because the bot reads its balance from Polymarket: money that leaves looks like a loss to everything that
measures the balance. A withdrawal of a fifth of the wallet trips a 20 % Daily Stop-Loss unless Reset is pressed, and
pressed late enough: the bot asks Polymarket for its balance every 15 seconds, and a Reset pressed before the bot has
read the new balance gives the stop-loss the OLD balance as its fresh start, so the next read trips it all the same
(reset_s 5 does that; 30, as it comes, does not).

Every piece is a setting ([withdrawals] in settings.py) and a part (--off withdrawals: none of it). The older [cycles]
(a peak reached: the money is gone at once, on both books) stays as the quick stand-in; this is the real course of it.
The record: withdrawals.csv in the run's folder, and "withdrawals" in summary.json.
"""
import asyncio
import random

from sim_clock import iso, parse_time

WITHDRAW_KINDS = ("out", "to", "in", "all", "share")
PLAN_HELP = ('a move is TIME=WHAT: "2026-05-02T07:30=out:250" (take $250 out), "=out:25%" (a quarter of the dollars in the wallet '
             'when the transfer goes through), "=to:1000" (out, down to $1,000 left), "=all" (everything but min_left_usd), '
             '"=in:500" (put $500 in). TIME is UTC')


class PlanError(Exception):
    pass


def parse_plan(items):
    """["TIME=out:250", ...] -> [(seconds since 1970, kind, dollars)], in time order."""
    out = []
    for item in items or []:
        text = str(item)
        if "=" not in text:
            raise PlanError(f"withdrawals.plan: '{text}': {PLAN_HELP}")
        when, what = text.split("=", 1)
        kind, _, amount = what.strip().partition(":")
        kind = kind.strip().lower()
        if kind not in WITHDRAW_KINDS:
            raise PlanError(f"withdrawals.plan: '{text}': the move is one of {', '.join(WITHDRAW_KINDS)}. {PLAN_HELP}")
        amount = amount.strip()
        if amount.endswith("%"):                       # "out:25%": a share of the wallet's dollars (kept as the kind "share", the number its percent)
            if kind != "out":
                raise PlanError(f"withdrawals.plan: '{text}': a percent goes with out (\"out:25%\"). {PLAN_HELP}")
            kind, amount = "share", amount[:-1].strip()
        elif kind == "share":
            raise PlanError(f"withdrawals.plan: '{text}': write a share as \"out:25%\". {PLAN_HELP}")
        try:
            usd = float(amount) if amount else 0.0
            t = parse_time(when.strip())
        except Exception:
            raise PlanError(f"withdrawals.plan: '{text}': {PLAN_HELP}")
        if kind != "all" and usd < 0:
            raise PlanError(f"withdrawals.plan: '{text}': the dollars cannot be negative")
        if kind == "share" and usd > 100:
            raise PlanError(f"withdrawals.plan: '{text}': more than 100% cannot be taken out")
        out.append((t, kind, usd))
    return sorted(out)


def chain_transfer(chain, key, now, slow_x=1.0, fail_rate=0.0, retry_rate=0.0):
    """withdrawals.via = "chain": what becomes of a transfer asked for at `now`. Its times are the chain's (mine_s,
    retry_s, confirm_s, each longer by slow_x in a chain.slow stretch), its luck its own (the seed and its key), its
    rates the person's ([withdrawals] fail_rate, chain_retry_rate: a transfer is not a trade), and it pays the gas.
    -> {"mined", "confirmed", "retry_from", "failed_at"} as world.Chain.stamp gives for a trade. One routine for the
    simulator and the exact lane."""
    r = chain.rng_for("chain:withdraw:" + str(key))
    u_retry, u_fail = r.random(), r.random()
    first = now + chain._draw(r, "mine_s") * slow_x
    again, conf = chain._draw(r, "retry_s") * slow_x, chain._draw(r, "confirm_s") * slow_x
    chain.paid_gas("withdraw")
    chain.n["transfers"] += 1
    if u_fail < float(fail_rate):
        chain.n["transfers_failed"] += 1
        return {"mined": float("inf"), "confirmed": float("inf"), "retry_from": first, "failed_at": first + again}
    if u_retry < float(retry_rate):
        chain.n["transfers_retried"] += 1
        return {"mined": first + again, "confirmed": first + again + conf, "retry_from": first, "failed_at": None}
    return {"mined": first, "confirmed": first + conf, "retry_from": None, "failed_at": None}


def amount_for(kind, usd, cash, min_left):
    """The dollars a move takes out of (negative: puts into) a wallet holding `cash` free dollars."""
    free = max(0.0, cash - max(0.0, min_left))
    if kind == "in":
        return -usd
    if kind == "all":
        return free
    if kind == "to":
        return max(0.0, min(free, cash - usd))
    if kind == "share":                                # (usd is a percent here: "out:25%")
        return max(0.0, min(free, cash * usd / 100.0))
    return max(0.0, min(free, usd))


class Hand:
    """One run's hand. sim: the run; main: the bot's own module (its state, start_trading, reset_halt_state); rec: the run's record."""

    def __init__(self, sim, main, rec):
        self.sim, self.main, self.rec = sim, main, rec
        self.c = c = sim.cfg["withdrawals"]
        self.rng = random.Random(f"{sim.seed}:withdrawals")
        self.plan = parse_plan(c["plan"])
        self.rows = []                                 # every move, as withdrawals.csv has it
        self.busy = False                              # a move is on its way (one at a time)
        self.msgs = 0                                  # the bot's Telegram messages already read
        self.ran = False                               # the bot was trading at the last look
        self.armed = True                              # the at_usd rule may act (again once the wallet has been under it)
        self.words = [w.lower() for w in (c["alert_words"] or [])]
        self.first_look = None                         # when the person first looked inside the run's span

    # ---------------------------------------------------------------- looking
    async def run(self):
        step = max(0.25, float(self.c["check_s"]))
        while True:
            await asyncio.sleep(step)
            now = self.sim.clock.now
            if self.sim.t_start <= now < self.sim.t_end:
                if self.first_look is None:
                    self.first_look = now              # (for the record: its looks come every check_s from here)
                try:
                    self.look(now)
                except Exception as e:                 # the hand never stops a run
                    self.rec["notes"].append(f"withdrawals: {type(e).__name__}: {e}")

    def worth(self):
        return float(self.sim.exchange.equity())

    def look(self, now):
        c, ex = self.c, self.sim.exchange
        while self.plan and self.plan[0][0] <= now:    # the plan's moments come whatever else is going on
            _, kind, usd = self.plan.pop(0)
            self.ask(now, "plan", kind, usd, react=0.0, queue=True)
        running = bool(self.main.state.get("running"))
        paused = self.ran and not running              # the bot stopped trading by itself (a limit's pause, its own STOP)
        self.ran = running
        tg = self.sim.services.telegram if self.sim.services is not None else []
        new, self.msgs = [m for m in tg[self.msgs:] if m[0] >= self.sim.t_start], len(tg)     # (what the bot said in the warm-up is not acted on)
        alert = any(any(w in str(text).lower() for w in self.words) for _, text in new) if self.words else bool(new)
        worth = self.worth()
        if c["at_usd"] > 0 and worth < c["at_usd"]:
            self.armed = True
        if self.busy:
            return
        if c["on_pause"] and paused:
            return self.ask(now, "the bot paused itself", "to", c["to_usd"])
        if c["on_alert"] and new and alert:
            return self.ask(now, "the bot's alert", "to", c["to_usd"])
        if c["at_usd"] > 0 and worth >= c["at_usd"] and self.armed:
            self.armed = False
            return self.ask(now, f"the wallet reached ${c['at_usd']:,.2f}", "to", c["to_usd"])
        if c["below_usd"] > 0 and worth < c["below_usd"] and c["topup_to_usd"] > worth:
            return self.ask(now, f"the wallet fell under ${c['below_usd']:,.2f}", "in", c["topup_to_usd"] - worth)
        del ex

    # ---------------------------------------------------------------- one move
    def ask(self, now, why, kind, usd, react=None, queue=False):
        """The person decides to move money; it is asked for react_s later."""
        c = self.c
        if self.busy and not queue:
            return
        delay = max(0.0, self.rng.gauss(float(c["react_s"]), float(c["react_sd_s"]))) if react is None else react
        row = {"decided": now, "why": why, "kind": kind, "asked_usd": float(usd), "tries": 0, "waited_open_s": 0.0, "claimed": 0, "usd": 0.0,
               "fee_usd": 0.0, "requested": None, "landed": None, "result": "", "wallet_before": None, "wallet_after": None, "start_pressed": None,
               "reset_pressed": None, "bot_running_at_request": None, "held_s": 0.0, "confirmed": None, "n": len(self.rows)}
        self.rows.append(row)
        self.busy = True
        self.sim.loop.call_at(now + delay, self.request, row)

    def _won(self, ex, token, now):
        """Shares of this token: None while its market has no result, True when they won, False when they lost."""
        m, o = ex.store.by_token.get(token, (None, None))
        if m is None or not ex.resolved(m, now):
            return None
        w = ex.winner(m)
        return (w == "UP" and o == "u") or (w == "DOWN" and o == "d")

    def _open(self):
        """Money that is not free: shares of a market that has no result yet, shares that won and are not paid yet, and a
        redeem with dollars in it that is on its way. Shares that lost are nothing to wait for."""
        ex, now = self.sim.exchange, self.sim.clock.now
        ex.advance()
        ex.settle()
        for token, sh in ex.pos.items():
            if sh > 1e-9 and self._won(ex, token, now) is not False:
                return True
        return any(not r[2] and r[1] > 0 for r in ex.redeems.values())

    def _claim(self, row):
        """withdrawals.claim: the person presses Claim (Polymarket's site) for every market that has its result and winning
        shares of theirs in it. It is the redeem the bot could ask for, asked by hand: paid redeem_s later."""
        ex, now = self.sim.exchange, self.sim.clock.now
        ex.advance()
        ex.settle()
        for token, sh in list(ex.pos.items()):
            if sh > 1e-9 and self._won(ex, token, now):
                m = ex.store.by_token[token][0]
                res = ex.redeem(m.cid)
                row["claimed"] += 1 if res.get("ok") else 0
                if not res.get("ok"):
                    self.rec["notes"].append(f"withdrawals, claim {m.slug}: {res.get('error')}")

    def request(self, row):
        c, ex, now = self.c, self.sim.exchange, self.sim.clock.now
        if now >= self.sim.t_stop:
            return self.finish(row, "the run ended first")
        if c.get("claim") and row["kind"] != "in":
            self._claim(row)                                               # wins that wait for a redeem: claimed by hand first
        if c["wait_open"] and row["kind"] != "in" and self._open():
            row["waited_open_s"] += float(c["check_s"])                    # bets are open: the person waits until they are paid
            return self.sim.loop.call_at(now + float(c["check_s"]), self.request, row)
        via_chain = str(c.get("via", "direct")).lower() == "chain"
        world = ex.world
        if via_chain and row["kind"] != "in" and world.outages.relayer_down(now):      # the relayer is out: nothing can be asked for
            row["held_s"] += float(c["check_s"])
            world.outages.hits["withdrawal"] += 1
            return self.sim.loop.call_at(now + float(c["check_s"]), self.request, row)
        if row["requested"] is None:
            row["requested"], row["bot_running_at_request"] = now, bool(self.main.state.get("running"))
        row["tries"] += 1
        if via_chain:                                                      # a transaction of its own, with a trade's luck on the chain
            st = chain_transfer(world.chain, f"{row['n']}:{row['tries']}", now, ex._chain_x(now), c["fail_rate"], c.get("chain_retry_rate", 0.0))
            if st["failed_at"] is not None:                                # failed for good: nothing moved, and the person sees it then
                if row["tries"] >= max(1, int(c["tries"])):
                    return self.sim.loop.call_at(st["failed_at"], self.finish, row, "failed")
                return self.sim.loop.call_at(st["failed_at"] + float(c["retry_s"]), self.request, row)
            row["confirmed"] = st["confirmed"]
            return self.sim.loop.call_at(st["mined"], self.land, row)
        if self.rng.random() < float(c["fail_rate"]):                      # the transfer fails: nothing moved
            if row["tries"] >= max(1, int(c["tries"])):
                return self.finish(row, "failed")
            return self.sim.loop.call_at(now + float(c["retry_s"]), self.request, row)
        lo, hi = (list(c["confirm_s"]) + [0.0, 0.0])[:2] if isinstance(c["confirm_s"], (list, tuple)) else (float(c["confirm_s"]), float(c["confirm_s"]))
        wait = lo + (max(hi, lo) - lo) * self.rng.random()
        self.sim.loop.call_at(now + wait, self.land, row)
        del ex

    def land(self, row):
        """The transfer is done: the dollars are out of (or in) the wallet as Polymarket reports it."""
        c, ex, now = self.c, self.sim.exchange, self.sim.clock.now
        ex.advance()
        ex.settle()
        cash = float(ex.cash)
        take = amount_for(row["kind"], row["asked_usd"], cash, float(c["min_left_usd"]))
        fee = float(c["fee_usd"]) if take > 0 else 0.0
        row["wallet_before"] = round(cash, 4)
        if take > 0:
            take = max(0.0, min(take, cash - fee))
            ex.cash -= take + fee
            ex.withdrawn += take
            ex.fees_other = getattr(ex, "fees_other", 0.0) + fee
        elif take < 0:
            ex.cash += -take
            ex.deposited += -take
        if str(c["paper"]).lower() == "same" and take:                     # the paper balance moved by the same dollars (as [cycles] does)
            st = self.main.state
            st["paper_balance"] = max(0.0, float(st.get("paper_balance", 0.0)) - take)
        row.update(usd=round(take, 4), fee_usd=round(fee, 4), landed=now, wallet_after=round(float(ex.cash), 4),
                   result="out" if take > 0 else "in" if take < 0 else "nothing to move")
        self.rec["cycles"].append((now, "live", "withdraw" if take > 0 else "deposit", round(abs(take), 2)))
        if c["reset_halt"] and take:
            self.sim.loop.call_at(now + max(0.0, float(c["reset_s"])), self.press, row, "reset")
        if float(c["restart_s"]) >= 0:
            self.sim.loop.call_at(now + float(c["restart_s"]), self.press, row, "start")
        self.finish(row, row["result"])

    def press(self, row, what):
        """START (only when the bot is stopped and the run's own trading span is on), or Reset Active Halt."""
        now, main = self.sim.clock.now, self.main
        if what == "start":
            if main.state.get("running") or not (self.sim.t_start <= now < self.sim.t_end):
                return
            fn, key = main.start_trading, "start_pressed"
        else:
            fn, key = getattr(main, "reset_halt_state", None), "reset_pressed"
            if fn is None:
                return
        row[key] = now

        async def go():
            try:
                await fn()
            except Exception as e:
                self.rec["notes"].append(f"withdrawals, {what}: {type(e).__name__}: {e}")
        asyncio.ensure_future(go())

    def finish(self, row, result):
        row["result"] = result
        self.busy = False

    # ---------------------------------------------------------------- the record
    COLS = ("decided", "why", "kind", "asked_usd", "requested", "tries", "waited_open_s", "landed", "result", "usd", "fee_usd", "wallet_before",
            "wallet_after", "bot_running_at_request", "start_pressed", "reset_pressed", "claimed", "held_s", "confirmed")

    def close(self):
        """The run is over: a move that was still waiting (for open bets, for a retry, for the transfer) says so."""
        for r in self.rows:
            if not r["result"]:
                r["result"] = "the run ended first"

    def table(self):
        times = ("decided", "requested", "landed", "start_pressed", "reset_pressed", "confirmed")
        us = lambda t: iso(t)[:-1] + ".%06d" % min(999999, int(round((t - int(t)) * 1e6))) + "Z"       # to the microsecond
        return [[(us(r[k]) if (k in times and r[k] is not None) else "" if r[k] is None else r[k]) for k in self.COLS] for r in self.rows]

    def summary(self):
        done = [r for r in self.rows if r["landed"] is not None]
        return {"moves": len(self.rows), "first_look_unix": None if self.first_look is None else repr(self.first_look),
                "claimed": sum(int(r.get("claimed") or 0) for r in self.rows),
                "out_usd": round(sum(r["usd"] for r in done if r["usd"] > 0), 2),
                "in_usd": round(-sum(r["usd"] for r in done if r["usd"] < 0), 2), "fees_usd": round(sum(r["fee_usd"] for r in done), 2),
                "failed": sum(1 for r in self.rows if r["result"] == "failed"), "tries": sum(r["tries"] for r in self.rows),
                "starts_pressed": sum(1 for r in self.rows if r["start_pressed"] is not None),
                "resets_pressed": sum(1 for r in self.rows if r["reset_pressed"] is not None),
                "by_why": {w: sum(1 for r in self.rows if r["why"] == w) for w in sorted({r["why"] for r in self.rows})}}


# ==== exchange
"""The simulated Polymarket: what happens to an order after it leaves the bot.

  delay      an order reaches the book net_out + front later; one that can match is then held (taker_hold) and waits its
             turn (queue, longer right after a BTC jump); it is matched against the book as recorded at THAT moment
  matching   a fill-and-kill order walks the recorded asks up to its limit and is killed for the rest; an order that rests
             takes what is there and waits at its price for the rest
  impact     what your orders took stays gone from that price until the recorded book shows it refilled
  queue      a resting order starts behind the size recorded at its price; recorded trades use up the size ahead first
  fees       takers pay shares x coefficient x price x (1 - price); makers pay nothing
  money      a simulated wallet: dollars leave when shares are bought, come back when a won market is redeemed
  the world  (1.8) an order can meet an outage or a rate limit at the door and a proxy on its way (world.py); a trade is
             one or several records in the trade list, each with its own life on the chain; what the bot's orders did
             to the book is written down for the book feed (shown), and makers can pull back after a take
Every number is a setting ([latency], [exchange], [chain], [pieces], [reaction]). Nothing here knows the bot: trader.py
translates.
"""
import hashlib
import math

import numpy as np

import sim_exchange as OT
from sim_clock import parse_time

EPS = 1e-9                  # sizes
PEPS = 1e-6                 # prices: they are stored as 4-byte numbers, so 0.40 can read as 0.4000000060
NO_MATCH = "no orders found to match with FAK order. FAK orders are partially filled or killed if no match is found."
NO_MATCH_FOK = "order couldn't be fully filled. FOK orders are fully filled or killed."
NO_FUNDS = "not enough balance / allowance"
TOO_MUCH_WORK = "order exceeded the matching work limit"
NOT_READY = "the market is not yet ready to process new orders"
OWN = "self-trade prevention"
STP_MODES = ("off", "cancel_incoming", "cancel_resting", "cancel_both")
INF = float("inf")


def by_date(cfg, name, t, before, after):
    """A setting of [exchange] that says "auto": `before` up to exchange.nex_from (Polymarket's move to NEX), `after`
    from then on. live.py reads the same settings with the same rule."""
    v = cfg[name]
    if isinstance(v, str) and v.lower() == "auto":
        return after if t >= parse_time(str(cfg["nex_from"])) else before
    return v


class Order:
    __slots__ = ("id", "token", "side", "otype", "price", "shares", "usd", "post_only", "expiration", "t_send", "t_arrive",
                 "t_match", "t_answer", "status", "filled", "spent", "fee", "fills", "queue", "seen_us", "rest_us", "why",
                 "future", "http", "body", "market", "outcome", "reserved", "kind", "last_size", "done_at", "wait_kind",
                 "again", "px_send", "px_match", "u_fail", "u_lost", "u_wait", "z_out", "z_back", "z_wait", "key", "x_out",
                 "x_back", "recs", "held", "own_cut", "lost_answer")

    def __init__(self):
        self.fills = []
        self.filled = self.spent = self.fee = 0.0
        self.queue = 0.0
        self.status = "pending"
        self.why = ""
        self.lost_answer = False                       # the bot never hears this order's answer (latency.timeout_rate), whatever the answer is
        self.reserved = 0.0
        self.t_arrive = self.t_match = self.t_answer = None
        self.seen_us = self.rest_us = None
        self.last_size = None
        self.done_at = None
        self.wait_kind = ""
        self.again = False
        self.px_send = self.px_match = None           # the best price on the other side when it was sent / matched
        self.key = ""                                 # which order this is on its market: its luck is drawn from it
        self.x_out = self.x_back = 0.0                # a proxy's extra seconds on the way out and back
        self.recs = []                                # its trade records
        self.held = 0.0                               # seconds a rate limit held it back in front of Polymarket
        self.own_cut = None                           # exchange.self_match: the id of its own resting order it reached

    def remaining(self):
        return max(0.0, self.shares - self.filled)


def _our_address():
    import sim_trader as trader
    return trader.SIM_ADDR



def resolves_other(exc, seed, slug, start):
    """exchange.resolve_other / resolve_other_share: does Polymarket resolve this market the other way from the
    recording? exc: the [exchange] settings. One rule for the simulator and for the sweep's exact wallet."""
    import random
    for name in (exc.get("resolve_other") or ()):
        name = str(name).strip()
        if name == slug:
            return True
        if name[:2].isdigit() and "T" in name:        # a window's start
            try:
                if abs(parse_time(name) - float(start)) < 0.5:
                    return True
            except Exception:
                pass
    share = float(exc.get("resolve_other_share", 0.0) or 0.0)
    return share > 0 and random.Random(f"{int(seed)}:other:{slug}").random() < share

class Exchange:
    # (2.0) set here as well as in __init__, so an exchange made without it (gpu_check.py makes the matching alone) has them
    listen = None                               # told of every order and trade event: the user socket of clobapi.py
    gate = None                                 # gate.Gate: the switches of a run of any bot
    _advancing = False

    def __init__(self, sim):
        self.sim = sim
        self.cfg = sim.cfg["exchange"]
        self.lat = sim.cfg["latency"]
        self.store = sim.store
        self.rng = sim.rng
        self.cash = float(sim.cfg["bot"]["live_balance"])
        self.pos = {}                       # token -> shares
        self.orders = {}
        self.live = []                      # resting orders
        self.fills = []                     # every fill: dict
        self.taken = {}                     # token -> {price: [qty, size_ref, when]}
        self.last_send = {}                 # market slug -> when the order before was sent
        self.count = {}                     # market slug -> orders sent on it so far (each order's luck is keyed by it)
        self._due = {}                      # (time, step) -> orders, so orders due at one instant go first come, first served
        self.n = 0
        self.redeems = {}                   # tx -> (t_paid, amount)
        self._other = {}                    # market -> does Polymarket resolve it the other way (exchange.resolve_other)
        self.paid = set()                   # (cid) redeemed
        self.withdrawn = 0.0
        self.deposited = 0.0
        self.fee_sched = sorted((parse_time(a), float(b)) for a, b in self.cfg["fee_schedule"])
        self.stats = {"orders": 0, "taker_fills": 0, "maker_fills": 0, "refused": 0, "no_match": 0, "fees": 0.0,
                      "turned_away": 0, "failed_on_chain": 0}
        self.world = sim.world                  # outages, rate limits, a proxy, the chain (world.py)
        self.chain = sim.world.chain
        self.ccfg, self.pcfg, self.rcfg = sim.cfg["chain"], sim.cfg["pieces"], sim.cfg["reaction"]
        self.others = OT.load(sim.cfg, sim.seed)       # (2.4) the other traders: a part you can swap (others.py; [reaction] others)
        self.nex = str(self.ccfg.get("states", "nex")).lower() != "clob"
        self.records = []                       # every trade record, as the trade list shows them
        self.unsettled = []                     # records whose dollars and shares the chain has not moved yet
        self.pulled = {}                        # (token, side) -> [until, from price, to price, share]: makers pulled back
        self.shown = {}                         # token -> what the bot's own orders did to its book, in time order (the feed reads it)
        self._ticking = {}                      # (2.4) token -> the exchange's own moments of its recorded trades and book rows
        self.note_log = [] if sim.cfg["record"].get("feed_csv") else None
        self.listen = None                      # (2.0) told of every order and trade event: the user socket of clobapi.py
        self._advancing = False
        self.gate = None                        # (2.0) gate.Gate: the switches of a run of any bot (sim_bot.py --plugin)
        self.approved_at = sim.t0 + float(self.ccfg.get("approve_s") or 0.0)
        self.slow = []                          # chain.slow: [from, to, times]
        for item in self.ccfg.get("slow") or []:
            when, secs, x = item
            a = parse_time(str(when))
            self.slow.append((a, a + float(secs), float(x)))

    # ---------------------------------------------------------------- helpers
    def fee_rate(self, t):
        r = 0.0
        for t0, rate in self.fee_sched:
            if t >= t0:
                r = rate
        return r

    def share_decimals(self, t):
        """How finely a taking order's fill is counted, in decimals of a share (exchange.share_decimals)."""
        return int(by_date(self.cfg, "share_decimals", t, 2, 6))

    def dust(self, t):
        """A remainder at or under this many shares ends an order (exchange.dust_shares)."""
        return float(by_date(self.cfg, "dust_shares", t, 0.005, 0.01))

    def stp(self, t):
        """What happens when an order reaches one of your own resting orders (exchange.self_match)."""
        mode = str(by_date(self.cfg, "self_match", t, "off", "cancel_incoming")).lower()
        if mode not in STP_MODES:
            raise ValueError(f'exchange.self_match is "auto" or one of {", ".join(STP_MODES)}')
        return mode

    def ready_at(self, m):
        """From when a market takes orders (exchange.not_ready). None: always."""
        v = self.cfg["not_ready"]
        if isinstance(v, str):
            if v.lower() != "book":
                return None
            z = self.store.market_data(m.slug)
            first = [int(z[o].bt_ex[0]) for o in ("u", "d") if z is not None and z[o].n] if z is not None else []
            return min(first) / 1e6 if first else INF
        return m.start + float(v)

    def _own_ahead(self, o, mode):
        """exchange.self_match: your own resting orders that this incoming order could reach, nearest first:
        [(the price it stands at in this order's book, the resting order)]. A resting order of the other outcome on the
        same side stands in this book at 1 - its price (exchange.self_match_mirror: Polymarket pairs a buy of Up with a
        buy of Down)."""
        if mode == "off" or not self.live:
            return []
        m, buy, out = o.market, o.side == "BUY", []
        other = None if m is None else (m.down if o.token == m.up else m.up)
        for x in self.live:
            if x is o or x.status != "live" or x.remaining() <= EPS:
                continue
            if x.token == o.token and x.side != o.side:
                px = x.price
            elif self.cfg["self_match_mirror"] and x.token == other and x.side == o.side:
                px = round(1.0 - x.price, 6)
            else:
                continue
            if (px <= o.price + PEPS) if buy else (px >= o.price - PEPS):
                out.append((px, x))
        out.sort(key=lambda z: z[0] if buy else -z[0])
        return out

    def _new_id(self):
        self.n += 1
        return "0x" + ("%064x" % (0x51D0000000000000 + self.n))

    def _gauss_leg(self, ms, z):
        """One network leg in seconds: ms plus its spread times the order's own draw z (never under a third of ms)."""
        return max(ms / 3.0, ms + float(self.lat["net_sd_ms"]) * z) / 1000.0 if ms > 0 else 0.0

    def _luck(self, o):
        """The order's luck, drawn once, from the run's seed and which order this is on its market (1st, 2nd, ...).
        So the same order has the same luck in two versions that differ elsewhere: switching the hold off, or another
        cap, changes what happens to the order and not the dice it is given."""
        slug = o.market.slug if o.market is not None else o.token
        k = self.count[slug] = self.count.get(slug, 0) + 1
        o.key = f"{slug}:{k}"
        r = self.sim.rng_for(f"order:{slug}:{k}")
        o.u_fail, o.u_lost, o.u_wait = r.random(), r.random(), r.random()
        o.z_out, o.z_back, o.z_wait = r.gauss(0.0, 1.0), r.gauss(0.0, 1.0), r.gauss(0.0, 1.0)

    def _wait_table(self, o):
        """The measured table for this kind of order: its own kind, else the kind without _again, else without minutes."""
        lat = self.lat
        tabs = lat["wait_ms"] or {}
        band = "low" if o.price <= float(lat["wait_low_price"]) + PEPS else "mid"
        tf = f"{o.market.tf}m_" if o.market is not None else ""
        again = o.again
        names = ([tf + band + "_again"] if again else []) + [tf + band] + ([band + "_again"] if again else []) + [band]
        for n in names:
            t = tabs.get(n)
            if t and len(t) >= 2:
                return n, t
        return None, None

    def _queue_wait(self, o, t):
        """ms inside Polymarket after the hold, before the order is matched."""
        lat = self.lat
        model = str(lat["wait_model"]).lower()
        if model == "none":
            return 0.0
        name, tab = self._wait_table(o) if model == "table" else (None, None)
        if tab:
            pos = o.u_wait * (len(tab) - 1)
            i = min(len(tab) - 2, int(pos))
            w = float(tab[i]) + (float(tab[i + 1]) - float(tab[i])) * (pos - i)
            o.wait_kind = name
        else:
            med = float(lat["wait_median_ms"])
            w = med * math.exp(float(lat["wait_sigma"]) * o.z_wait) if med > 0 else 0.0
            o.wait_kind = "lognormal"
        bx = float(lat["busy_x"])
        if bx > 1:
            mv = self.store.move_over(t, float(lat["busy_window_s"]))
            w *= 1.0 + (bx - 1.0) * min(1.0, mv / max(1e-9, float(lat["busy_move_usd"])))
        return w * float(lat["wait_x"]) / 1000.0

    def book(self, token, t):
        m, side = self.store.side(token)
        if side is None:
            return [], [], -1
        i = side.row_at(int(t * 1e6))
        bids, asks = side.book(i)
        return bids, asks, i

    def _avail(self, token, price, size, side="a", now=None):
        """side: "a" an ask (a buy takes it), "b" a bid (a sell takes it). What was taken of the asks at a price says
        nothing about the bids that stand at that price later: up to version 1.4 the two shared one memory, so a sell
        resting where the bot had bought earlier was filled for less than the bids that came to it.
        now: the moment asked about (2.4: a resting order's fill is worked out at its own moment, whenever the exchange
        gets to it; up to 2.3 "now" was the moment the exchange was asked, so makers pulling back and
        impact_forget_s could end a little later for a resting order than for an order arriving at that moment)."""
        size *= float(self.cfg["take_share"])
        pl = self.pulled.get((token, side)) if self.pulled else None
        gone = 0.0
        now = self.sim.clock.now if now is None else now
        if pl is not None:                           # reaction.pull_share: makers pulled back after the bot's last take here
            if now >= pl[4]:
                del self.pulled[(token, side)]
            elif pl[1] - PEPS <= price <= pl[2] + PEPS:
                gone = pl[3] if now < pl[0] else pl[5]         # (pull_s, then the part that stays: pull_keep_share for pull_keep_s)
        left = 1.0 - gone
        if not self.cfg["impact"]:
            return size * left
        tk = self.taken.get(token)
        if not tk:
            return size * left
        key = (round(price, 4), side)
        rec = tk.get(key)
        if rec is None:
            return size * left
        forget = float(self.cfg["impact_forget_s"])
        if size > rec[1] + EPS or (forget > 0 and now - rec[2] >= forget):
            del tk[key]                              # the recorded level grew since we took from it (refilled), or long ago
            self._note(token, "forget", key, t=now)
            return size * left
        return max(0.0, size - rec[0]) * left

    def _take(self, token, price, qty, size, side="a", now=None):
        if not self.cfg["impact"]:
            return
        now = self.sim.clock.now if now is None else now
        size *= float(self.cfg["take_share"])          # (2.1) as _avail and the feed count a level: the part of it your orders may take
        rec = self.taken.setdefault(token, {}).setdefault((round(price, 4), side), [0.0, size, 0.0])
        rec[0] += qty
        rec[1] = min(rec[1], size) if rec[1] else size
        rec[2] = now
        self._note(token, "take", (round(price, 4), side), rec[0], rec[1], rec[2], t=now)

    def _note(self, token, what, key, *more, t=None):
        """Writes down what the bot's own orders did to a book, for the book feed to show (reaction.footprint):
        ("take", (price, side), taken so far, the size it was taken from, when), ("forget", (price, side)),
        ("rest", (price, side), the bot's own size resting there now), ("trade", (price, side), size),
        ("pull", side, until, from price, to price, share). Times never go back."""
        if not self.rcfg["footprint"]:
            return
        log = self.shown.setdefault(token, [])
        t = self.sim.clock.now if t is None else t
        if log and t < log[-1][0]:
            t = log[-1][0]
        log.append((t, what, key) + more)
        if self.note_log is not None:                  # record.feed_csv: the notes themselves, with the moment each was written
            self.note_log.append((self.sim.clock.now, t, token, what, key) + more)
        svc = self.sim.services
        if svc is not None and svc.sources:
            svc.poke(token, t)

    def _note_rest(self, o, t=None):
        """The bot's own size resting at this order's price, after something changed it."""
        if not self.rcfg["footprint"]:
            return
        sd = "b" if o.side == "BUY" else "a"
        mine = sum(x.remaining() for x in self.live if x.status == "live" and x.token == o.token and x.side == o.side
                   and abs(x.price - o.price) < 5e-7)
        self._note(o.token, "rest", (round(o.price, 4), sd), mine, t=t)

    def _back(self, o, t):
        """The moment an answer that leaves Polymarket at t is with the bot (through the proxy when there is one)."""
        return t + self._gauss_leg(float(self.lat["net_back_ms"]), o.z_back) + o.x_back

    def _chain_x(self, t):
        """chain.slow: how many times longer the chain takes at t."""
        for a, b, x in self.slow:
            if a <= t < b:
                return x
        return 1.0

    def _at(self, t, fn, o):
        key = (t, fn.__name__)
        q = self._due.get(key)
        if q is None:
            self._due[key] = [o]
            self.sim.loop.call_at(t, self._run_due, key, fn)
        else:
            q.append(o)

    def _run_due(self, key, fn):
        self.sim.free = True                           # Polymarket's side of the story costs the bot no thinking time
        for o in self._due.pop(key, ()):
            fn(o)

    def _touch(self, o, t):
        bids, asks, _ = self.book(o.token, t)
        lv = asks if o.side == "BUY" else bids
        return lv[0][0] if lv else None

    def _book_time(self, o, now):
        """The moment whose recorded book the order meets: now (match_book = "match"), or when the bot sent it ("send")."""
        return o.t_send if str(self.cfg["match_book"]).lower() == "send" else now

    def marketable(self, o, t):
        bids, asks, _ = self.book(o.token, t)
        if o.side == "BUY":
            return bool(asks) and asks[0][0] <= o.price + PEPS
        return bool(bids) and bids[0][0] >= o.price - PEPS

    # ---------------------------------------------------------------- an order's life
    def submit(self, token, maker_amount, taker_amount, side_int, otype, expiration="0", neg_risk=False, post_only=False):
        """The bot's order leaves now. Returns the Order; its .future resolves with (http_status, body dict) when the
        answer is back."""
        sim, loop = self.sim, self.sim.loop
        if getattr(sim, "_hang", None) is not None:    # (2.4: a hung piece of the bot's work on its way out reaches nothing)
            sim.gone()
        o = Order()
        o.id = self._new_id()
        o.token = str(token)
        o.side = "BUY" if int(side_int) == 0 else "SELL"
        o.otype = str(otype).upper()
        ma, ta = float(maker_amount) / 1e6, float(taker_amount) / 1e6
        if o.side == "BUY":
            o.usd, o.shares = ma, ta
        else:
            o.shares, o.usd = ma, ta
        o.price = round(o.usd / o.shares, 6) if o.shares > 0 else 0.0
        o.kind = "market" if o.otype in ("FAK", "FOK") else "limit"
        o.post_only = bool(post_only)
        try:
            o.expiration = float(expiration or 0)
        except (TypeError, ValueError):
            o.expiration = 0.0
        m, _ = self.store.side(o.token)
        o.market = m
        o.outcome = "Up" if m is not None and m.up == o.token else "Down"
        o.t_send = sim.clock.now + float(sim.cfg["think"]["order_us"]) / 1e6
        o.future = loop.create_future()
        self.orders[o.id] = o
        self.stats["orders"] += 1
        o.px_send = self._touch(o, o.t_send)
        if self.gate is not None:                      # a switch of the run holds it: it never leaves, and the bot is told at once
            why = self.gate.polymarket(o)
            if why:
                o.status, o.why, o.done_at = "held", why, sim.clock.now
                self.stats["held"] = self.stats.get("held", 0) + 1
                loop.call_at(o.t_send, self._answer, o, 400, {"error": why})
                return o
        self._luck(o)
        if o.u_fail < float(self.lat["fail_rate"]):
            o.status, o.why = "lost", "transport"
            loop.call_at(o.t_send + 0.05, self._answer, o, 0, {"transport_error": "simulated: the request never reached Polymarket"})
            return o
        px = self.world.proxy
        if px.orders():                                # the order sender goes through the proxy ([proxy])
            o.x_out, o.x_back = px.leg("out_ms", o.t_send), px.leg("back_ms", o.t_send)
            if px.lost(o.t_send, "orders"):
                o.status, o.why = "lost", "proxy"
                loop.call_at(o.t_send + o.x_out + 0.05, self._answer, o, 0, {"transport_error": "simulated: the proxy lost the request"})
                return o
        o.t_arrive = (o.t_send + self._gauss_leg(float(self.lat["net_out_ms"]), o.z_out) + float(self.lat["front_ms"]) / 1000.0
                      + o.x_out)
        if o.u_lost < float(self.lat["timeout_rate"]):
            o.lost_answer, o.why = True, "answer_lost"
        self._at(o.t_arrive, self._arrive, o)
        return o

    def _answer(self, o, http, body):
        o.http, o.body = http, body
        o.t_answer = self.sim.clock.now
        if o.lost_answer:                              # the order acted, or was refused: the bot never hears, and waits out its own timeout
            if "answer_lost" not in o.why:             # (2.1: up to 2.0 a refusal or a kill-without-fill was always heard: the reason written
                o.why = (o.why + "; answer_lost") if o.why else "answer_lost"       # over the mark that kept the answer back)
            return
        if not o.future.done():
            o.future.set_result((http, body))
            self.sim.bot_told("order_answer")          # (2.4) the bot now works through the answer: its work, not the exchange's

    def _refuse(self, o, msg, t_back=None):
        o.status, o.why = "rejected", msg
        o.done_at = self.sim.clock.now
        self.stats["refused"] += 1
        back = self._back(o, t_back if t_back is not None else self.sim.clock.now)
        self.sim.loop.call_at(back, self._answer, o, 400, {"error": msg})

    def _turned_away(self, o, http, body, now):
        """An outage or a rate limit: what stands in front of the matching answers before the order is looked at.
        http 0: the connection failed (nothing came back); below 0: no answer at all, the bot waits out its own timeout."""
        o.done_at = now
        self.stats["turned_away"] += 1
        if http < 0:
            o.status, o.why = "lost", "outage: no answer"
            return
        o.status = "lost" if http == 0 else "rejected"
        if http == 0:
            o.lost_answer = False                      # a connection that fails is known at once: there is no answer to lose
        o.why = body.get("transport_error") or f"HTTP {http}: {body.get('error', '')}"
        self.sim.loop.call_at(now if http == 0 else self._back(o, now), self._answer, o, http, body)

    def _on_chain(self, token, now):
        """Shares of this token bought in trades the chain has not settled yet (chain.wallet_at = "mined")."""
        return sum(r["dpos"] for r in self.unsettled
                   if r["token"] == token and r["dpos"] > 0 and not r["void"] and r["chain"]["mined"] > now)

    def _arrive(self, o):
        now = self.sim.clock.now
        self.advance(now)                              # (2.1) what its own resting orders were filled for up to now comes first
        hit = self.world.order(o, now, counted=o.held > 0)     # an outage, post-only mode, a rate limit ([outages], [rate_limits])
        if hit is not None:
            if hit[0] == "hold":                       # over a limit, and held back until its window has room: it comes again then
                o.held = hit[1]
                return self._at(now + hit[1], self._arrive, o)
            return self._turned_away(o, hit[0], hit[1], now)
        if o.market is None:
            return self._refuse(o, "market not found")
        m = o.market
        door = bool(self.cfg["door_checks"])
        if door and now < self.approved_at:            # chain.approve_s: the wallet's approvals are not on the chain yet
            return self._refuse(o, f"{NO_FUNDS}: the allowance is not enough -> spender: the exchange, missing approvals: all (simulated)")
        if o.shares <= 0 or o.price <= 0 or o.price >= 1:
            return self._refuse(o, "invalid order: price or size out of range")
        if door and (now >= self.resolve_time(m) or now >= m.end + 600):   # (2.1: its result's own moment, whether or not anything has asked for it yet)
            return self._refuse(o, "market is closed")
        if door and self.cfg["not_ready"] != "off":    # exchange.not_ready: Polymarket's own words for a market that takes no orders yet
            ready = self.ready_at(m)
            if ready is not None and now < ready:
                self.stats["not_ready"] = self.stats.get("not_ready", 0) + 1
                return self._refuse(o, NOT_READY)
        if door and self.cfg.get("tick_check") and self.sim.services is not None:      # (2.4) the token's tick of the moment
            tick = self.sim.services.tick_of(o.token, now)
            steps = o.price / tick
            # an order has no price of its own here: it is its two amounts divided, and the bot cuts its amounts to four
            # places, so a price ON the tick comes out a hair off it (84.14 / 84.9898 is 0.990001; 45.33 shares at 0.025
            # are 1.1332 dollars, 0.024999 a share): that much is let through. A price off the tick (0.665 with a tick
            # of 0.01) is half a step out.
            slack = 1e-4 + (1.01e-4 / max(o.shares, 1e-9) + 5e-7) / tick
            if abs(steps - round(steps)) > slack:
                self.stats["off_tick"] = self.stats.get("off_tick", 0) + 1
                return self._refuse(o, f"invalid order: price ({o.price:g}) breaks the minimum tick size rule: {tick:g}")
        if door and o.kind == "limit" and o.shares + EPS < float(self.cfg["min_shares"]):
            return self._refuse(o, f"Size ({o.shares:g}) lower than the minimum: {self.cfg['min_shares']:g}")
        if door and o.kind == "market" and o.side == "BUY" and o.usd + EPS < float(self.cfg["min_usd"]):
            return self._refuse(o, f"invalid amount for a marketable BUY order (${o.usd:.2f}), min size: ${self.cfg['min_usd']:g}")
        if not door:
            pass
        elif o.side == "BUY":
            self.settle()                              # (2.1) dollars that are due by now are in the balance the door checks
            fee_est = o.usd * self.fee_rate(now) * (1 - o.price) if self.cfg["fee_in"] == "usdc" else 0.0
            need = o.usd + fee_est
            free = self.cash - sum(x.reserved for x in self.live)
            if need > free + 1e-6:                     # worded as Polymarket words it (from the bot's own logs)
                u = lambda x: int(round(x * 1e6))
                if o.usd <= free + 1e-6:
                    return self._refuse(o, f"{NO_FUNDS}: the balance is not enough to cover the fee estimate -> balance: {u(free)}, "
                                           f"order amount: {u(o.usd)}, fee estimate: {u(fee_est)}, required total: {u(need)}")
                return self._refuse(o, f"{NO_FUNDS}: the balance is not enough -> balance: {u(free)}, order amount: {u(o.usd)}")
        else:
            have = self.pos.get(o.token, 0.0)
            if self.unsettled:                         # shares of a buy the chain has not settled cannot be sold yet
                have -= self._on_chain(o.token, now)
            if o.shares > have + 1e-6:
                return self._refuse(o, NO_FUNDS)
        can = self.marketable(o, self._book_time(o, now))
        if not can and self.live and self._own_ahead(o, self.stp(now)):
            can = True                                 # exchange.self_match: nothing recorded at its price, but one of its own orders is
        if o.post_only and can and door:
            return self._refuse(o, "invalid post-only order: order crosses book")
        if can and not o.post_only:
            hold = float(self.lat["taker_hold_ms"]) / 1000.0
            o.again = (o.t_send - self.last_send.get(m.slug, -1e18)) <= float(self.lat["wait_again_s"])
            self.last_send[m.slug] = o.t_send
            o.t_match = now + hold + self._queue_wait(o, now)
            self._at(o.t_match, self._match, o)
            if o.kind == "limit" and self.lat["answer_first"]:
                self._reserve(o)
                back = self._back(o, now)
                self.sim.loop.call_at(back, self._answer, o, 200, self._body(o, "delayed"))
            return
        if o.kind == "market":                         # nothing to take at its price
            self.stats["no_match"] += 1
            o.status, o.why = "unmatched", "no_match"
            o.done_at = now
            back = self._back(o, now)
            return self.sim.loop.call_at(back, self._answer, o, 400, {"error": NO_MATCH if o.otype == "FAK" else NO_MATCH_FOK})
        self._rest(o, now)
        back = self._back(o, now)
        self.sim.loop.call_at(back, self._answer, o, 200, self._body(o, "live"))

    def _reserve(self, o):
        if o.side == "BUY":
            o.reserved = o.remaining() * o.price

    def _body(self, o, status):
        body = {"success": True, "errorMsg": "", "orderID": o.id, "status": status, "transactionsHashes": [],
                "takingAmount": "", "makingAmount": ""}
        if o.filled > 0:
            if o.side == "BUY":
                body["makingAmount"], body["takingAmount"] = f"{o.spent:.6f}", f"{o.filled:.6f}"
            else:
                body["makingAmount"], body["takingAmount"] = f"{o.filled:.6f}", f"{o.spent:.6f}"
            body["transactionsHashes"] = ["0x" + ("%064x" % (0x7A00000000 + len(self.fills)))]
        if self.nex:                                   # Polymarket's exchange since 14 December 2026: the trades' ids, no hashes
            del body["transactionsHashes"]
            body["tradeIDs"] = [r["id"] for r in o.recs]
        return body

    def _fill(self, o, price, qty, taker, t):
        if qty <= 0:
            return
        rate = self.fee_rate(t) if taker else 0.0
        fee = qty * rate * price * (1.0 - price)
        usd = qty * price
        got = qty
        if o.side == "BUY":
            if self.cfg["fee_in"] == "shares" and fee > 0:
                got = qty - fee / max(price, 1e-9)
                dcash = -usd
            else:
                dcash = -(usd + fee)
            dpos = got
        else:
            dcash, dpos = usd - fee, -qty
        self.cash += dcash
        self.pos[o.token] = self.pos.get(o.token, 0.0) + dpos
        o.filled += qty if o.side == "SELL" else got
        o.spent += usd
        o.fee += fee
        self.stats["fees"] += fee
        self.stats["taker_fills" if taker else "maker_fills"] += 1
        f = {"id": "t%07d" % (len(self.fills) + 1), "order": o.id, "token": o.token, "slug": o.market.slug if o.market else "",
             "outcome": o.outcome, "side": o.side, "price": price, "shares": got if o.side == "BUY" else qty, "usd": usd,
             "fee": fee, "taker": bool(taker), "t": t, "otype": o.otype, "dcash": dcash, "dpos": dpos}
        o.fills.append(f)
        self.fills.append(f)
        return f

    def _book(self, o, fs, taker, t):
        """The trade records of what one order got at one moment, as the trade list will show them, and each one's life on
        the chain. One record as it comes. [pieces]: makers_per_level resting orders stand behind each price taken, and a
        taker order filled against more than bucket_makers of them is several records (bucket_index 0, 1, ...), each a
        transaction of its own."""
        fs = [f for f in fs if f is not None]
        if not fs:
            return
        pc = self.pcfg
        per = max(1, int(pc["makers_per_level"])) if taker else 1
        parts = [(f, 1.0 / per, j) for f in fs for j in range(per)]
        cap = int(pc["bucket_makers"]) if taker else 0
        groups = [parts[i:i + cap] for i in range(0, len(parts), cap)] if 0 < cap < len(parts) else [parts]
        gap = float(pc["gap_ms"]) / 1000.0
        x = self._chain_x(t)
        for b, g in enumerate(groups):
            st = self.chain.stamp(f"{o.key}:{len(o.recs)}", t, x)
            f0 = g[0][0]
            r = {"id": f0["id"] if b == 0 else f"{f0['id']}b{b}", "order": o.id, "taker": bool(taker), "t": t, "show": t + b * gap,
                 "bucket": b, "parts": g, "token": o.token, "dcash": sum(f["dcash"] * w for f, w, _ in g),
                 "dpos": sum(f["dpos"] * w for f, w, _ in g), "fee": sum(f["fee"] * w for f, w, _ in g), "chain": st, "void": False}
            o.recs.append(r)
            self.records.append(r)
            if not self.chain.at_match and st["mined"] > t:
                self.unsettled.append(r)
            if st["failed_at"] is not None:            # it fails on the chain for good: the trade is undone then
                self.sim.loop.call_at(max(st["failed_at"], self.sim.clock.now), self._void, r)
            if self.listen is not None:
                self.listen("trade", r, o)

    def _void(self, r):
        """A trade that failed on the chain for good (chain.fail_rate): the dollars never left and the shares never came,
        though the order was answered as matched."""
        self.sim.free = True
        if r["void"]:
            return
        r["void"] = True
        self.cash -= r["dcash"]
        self.pos[r["token"]] = max(0.0, self.pos.get(r["token"], 0.0) - r["dpos"])
        self.stats["fees"] -= r["fee"]
        self.stats["failed_on_chain"] += 1
        for f, w, _ in r["parts"]:
            f["failed"] = f.get("failed", 0.0) + w

    def _match(self, o):
        now = self.sim.clock.now
        if o.status in ("canceled", "rejected"):
            return
        self.advance(now)                              # (2.1) resting orders first: a fill of theirs before now is in the books this order meets
        bids, asks, i = self.book(o.token, self._book_time(o, now))
        levels = asks if o.side == "BUY" else bids
        o.px_match = levels[0][0] if levels else None
        sized = bool(self.cfg["sizes"])
        want_sh = o.remaining()
        budget = o.usd - o.spent
        plan = []
        buy = o.side == "BUY"
        unit = 10.0 ** self.share_decimals(now)        # a taking order's fill at a price: whole hundredths of a share up to NEX, millionths since
        mode = self.stp(now)
        own = self._own_ahead(o, mode)                 # exchange.self_match: its own resting orders it could reach, nearest first
        cut = None

        def done():
            return (buy and o.kind == "market" and budget < 0.005) or (want_sh <= EPS and not (buy and o.kind == "market"))

        def meet(p_level, at_too=False):
            """Its own resting orders it reaches before the recorded size at p_level (at_too: and those at that very price;
            p_level None: every one inside its limit)."""
            nonlocal cut
            while own and cut is None:
                px, x = own[0]
                if p_level is not None:
                    nearer = (px < p_level - 5e-7) if buy else (px > p_level + 5e-7)
                    if not (nearer or (at_too and abs(px - p_level) <= 5e-7)):
                        return
                own.pop(0)
                if x.status != "live":
                    continue
                if mode in ("cancel_resting", "cancel_both"):
                    self._close(x, "canceled", OWN, now)
                    self.stats["self_match"] = self.stats.get("self_match", 0) + 1
                if mode in ("cancel_incoming", "cancel_both"):
                    cut = x
        for p, s in levels:
            if (buy and p > o.price + PEPS) or (not buy and p < o.price - PEPS):
                break
            meet(p)                                    # one of its own at a better price than this level: it is reached first
            if cut is not None:
                break
            a = self._avail(o.token, p, s, "a" if buy else "b") if sized else 1e18
            mine = [z for z in own if abs(z[0] - p) <= 5e-7 and z[1].status == "live"]
            if mine and sized:                         # one of its own AT this price: only the size that stood there before it is ahead of it
                a = min(a, max(0.0, min(z[1].queue for z in mine)))
            if a > EPS:
                if buy and o.kind == "market":
                    q = min(a, budget / p)
                else:
                    q = min(a, want_sh)
                q = math.floor(q * unit + 1e-7) / unit if o.kind == "market" else q
                if q > 0:
                    plan.append((p, q, s))
                    want_sh -= q
                    budget -= q * p
            if done():
                break
            if mine:                                   # it wants more, and its own order is next in line at this price
                meet(p, at_too=True)
                if cut is not None:
                    break
        if cut is None and not done():
            meet(None)                                 # its own orders inside its limit beyond the recorded prices it could take
        if cut is not None:
            o.own_cut = cut.id
            self.stats["self_match"] = self.stats.get("self_match", 0) + 1
        got = sum(q for _, q, _ in plan)
        if o.otype == "FOK":
            full = (budget < 0.01) if (o.side == "BUY") else (want_sh <= 0.01)
            if not full:
                plan, got = [], 0.0
        limit = int(self.pcfg.get("work_limit") or 0)
        if limit > 0 and len(plan) * max(1, int(self.pcfg["makers_per_level"])) > limit:
            if o in self.live:                         # pieces.work_limit: it would match more resting orders than allowed
                self.live.remove(o)
            return self._refuse(o, TOO_MUCH_WORK)
        sd = "a" if o.side == "BUY" else "b"
        new = []
        for p, q, s in plan:
            new.append(self._fill(o, p, q, True, now))
            if sized:
                self._take(o.token, p, q, s, sd)
            self._note(o.token, "trade", (round(p, 4), sd), q)
        self._book(o, new, True, now)
        # (2.4) the other traders are asked (others.py: the built-in model is reaction.pull_share and its settings): makers
        # pull back from where the bot just took
        pull = OT.pull_row(self.others.after_take(now, o.market.slug if o.market is not None else "", o.outcome == "Up", sd,
                                                  [(p, q, s) for p, q, s in plan])) if plan else None
        if pull is not None:
            until, lo, hi, share, until2, keep = pull
            self.pulled[(o.token, sd)] = [until, lo, hi, share, until2, keep]
            self._note(o.token, "pull", sd, until, lo, hi, share)
            if keep > 0:                               # ... and the part that stays, in the book the bot is sent too
                self.sim.loop.call_at(until, self._note, o.token, "pull", sd, until2, lo, hi, keep)
        back = self._back(o, now)
        if o.kind == "market":
            o.done_at = now
            if got <= 0:
                self.stats["no_match"] += 1
                o.status, o.why = "unmatched", (OWN if cut is not None else "no_match")
                self.sim.loop.call_at(back, self._answer, o, 400, {"error": NO_MATCH if o.otype == "FAK" else NO_MATCH_FOK})
            else:
                o.status = "matched"
                if cut is not None:
                    o.why = OWN
                self.sim.loop.call_at(back, self._answer, o, 200, self._body(o, "matched"))
            if self.listen is not None and (self.nex or cut is not None):
                # NEX: every accepted order gets an order event. A taker that fills completely: a PLACEMENT with status
                # MATCHED. One whose rest is cancelled: a single CANCELLATION (MATCHED if it traded, CANCELED if not).
                # A FOK that cannot fill is rejected with no event (docs.polymarket.com/nex/trading-reference).
                whole = cut is None and ((budget < 0.005) if buy else (want_sh <= self.dust(now)))
                if got > 0:
                    self.listen("order", o, "PLACEMENT" if whole else "CANCELLATION")
                elif o.otype != "FOK":
                    self.listen("order", o, "CANCELLATION")
            return
        if cut is not None:                            # the rest of it is cancelled, not rested: MATCHED if it traded, CANCELED if not
            was_live = o in self.live
            o.status, o.why, o.reserved, o.done_at = ("matched" if got > 0 else "canceled"), OWN, 0.0, now
            if was_live:
                self.live.remove(o)
                self._note_rest(o, now)
            if self.listen is not None:
                self.listen("order", o, "CANCELLATION")
        elif o.remaining() <= self.dust(now) or (got > 0 and self.cfg["drop_small_rest"]
                                                 and o.remaining() + EPS < float(self.cfg["min_shares"])):
            # filled, or it traded and what is left is under the smallest order that may rest: that rest is dropped
            whole = o.remaining() <= self.dust(now)
            o.status, o.reserved, o.done_at = "matched", 0.0, now
            if not whole:
                o.why = "rest under the minimum, dropped"
            if o in self.live:
                self.live.remove(o)
            if self.listen is not None and self.nex:
                self.listen("order", o, "PLACEMENT" if whole else "CANCELLATION")
        else:
            self._rest(o, now)
        if not self.lat["answer_first"]:
            part = "matched" if (o.filled > 0 and str(self.cfg.get("part_answer", "live")).lower() == "matched") else "live"      # (2.4)
            self.sim.loop.call_at(back, self._answer, o, 200, self._body(o, o.status if o.status in ("matched", "canceled") else part))

    def _rest(self, o, now):
        o.status = "live"
        o.rest_us = o.seen_us = int(now * 1e6)
        self._reserve(o)
        bids, asks, _ = self.book(o.token, now)
        same = bids if o.side == "BUY" else asks
        o.queue = 0.0
        for p, s in same:
            if abs(p - o.price) < 5e-7:
                o.queue = s
                break
        o.last_size = o.queue
        if o not in self.live:
            self.live.append(o)
            if self.listen is not None:
                self.listen("order", o, "PLACEMENT")
        self._note_rest(o, now)
        self._tick_on(o.token)                         # (2.4) from here the exchange looks at it at every recorded moment of its book

    # ---------------------------------------------------------------- resting orders, up to now
    # -- (2.4) reaction.footprint: while the bot rests orders on a token, the exchange looks at them at the moment of every
    # recorded trade and book row of that token and at each one's own end. So what a recorded trade did to one of them is
    # in the notes at its own moment, and the book feed tells the bot the feed's own delay later, as Polymarket's feed
    # would (up to 2.3: when something next asked the exchange, which could be later). What an order gets is the same
    # either way; when the bot's feed shows it is not.
    def _tick_on(self, token):
        if not self.rcfg["footprint"] or token in self._ticking or self.sim.services is None:
            return
        _, side = self.store.side(token)
        if side is None:
            return
        times = np.unique(np.concatenate([np.asarray(side.tt_ex, dtype=np.float64), np.asarray(side.bt_ex, dtype=np.float64)])) / 1e6
        self._ticking[token] = times
        self._tick_next(token)

    def _tick_next(self, token):
        times = self._ticking.get(token)
        mine = [o for o in self.live if o.status == "live" and o.token == token]
        if times is None or not mine:
            self._ticking.pop(token, None)
            return
        now = self.sim.clock.now
        i = int(np.searchsorted(times, now, side="right"))
        cands = [float(times[i])] if i < len(times) else []
        if self.cfg["expire_cancel"]:
            for o in mine:
                ends = [self.resolve_time(o.market)]
                if o.otype == "GTD" and o.expiration > 0:
                    ends.append(o.expiration - 60.0)
                cands.append(max(min(ends), now + 1e-6))
        if not cands:
            self._ticking.pop(token, None)
            return
        self.sim.services.after(min(cands), self._tick, token)

    def _tick(self, token):
        self.sim.free = True
        self.advance()
        self._tick_next(token)
        return False

    def advance(self, now=None):
        if not self.live or self._advancing:           # (not again from inside itself: a listener told of a fill reads the
            return                                     # trade list, which asks for this)
        self._advancing = True
        try:
            self._advance(self.sim.clock.now if now is None else now)
        finally:
            self._advancing = False

    def _advance(self, now):
        now_us = int(now * 1e6)
        for o in list(self.live):
            if o.status != "live":
                self.live.remove(o)
                continue
            m = o.market
            stop_us = now_us
            ends = []
            if self.cfg["expire_cancel"]:
                if o.otype == "GTD" and o.expiration > 0:
                    ends.append(o.expiration - 60.0)        # Polymarket takes a GTD order down a minute before its stamp
                ends.append(self.resolve_time(m))      # (2.1: was "or 120 s after its end" when nothing had asked for the result yet)
            dead_at = min(ends) if ends else None
            if dead_at is not None and dead_at * 1e6 < stop_us:
                stop_us = int(dead_at * 1e6)
            if self.cfg["rest_fills"]:
                self._work(o, stop_us)
            if o.status == "live" and dead_at is not None and now >= dead_at:
                self._close(o, "canceled", "expired" if o.otype == "GTD" else "market closed", dead_at)

    def _work(self, o, to_us):
        _, side = self.store.side(o.token)
        if side is None or to_us <= o.seen_us:
            return
        a_us, buy = o.seen_us, o.side == "BUY"
        events = []
        lo, hi = np.searchsorted(side.tt_ex, a_us, side="right"), np.searchsorted(side.tt_ex, to_us, side="right")
        for k in range(int(lo), int(hi)):
            events.append((int(side.tt_ex[k]), 0, k))
        if self.cfg["cross_fills"] or self.cfg["queue_model"] == "shrink":
            lo, hi = np.searchsorted(side.bt_ex, a_us, side="right"), np.searchsorted(side.bt_ex, to_us, side="right")
            if hi > lo:
                opp = side.ap if buy else side.bp
                opp_s = side.as_ if buy else side.bs
                col = np.asarray(opp[lo:hi, 0])
                hit = (col <= o.price + PEPS) if buy else (col >= o.price - PEPS)
                rows = np.flatnonzero(hit & (np.asarray(opp_s[lo:hi, 0]) > 0)) if self.cfg["cross_fills"] else []
                for r in rows:                         # (every one: up to 2.0 only the first 50 since the last look, so what a
                    events.append((int(side.bt_ex[lo + r]), 1, int(lo + r)))   # resting order got could hang on how often it was looked at)
                if self.cfg["queue_model"] == "shrink" and o.queue > 0:
                    for r in range(int(lo), int(hi)):  # (2.1) every row: which rows were looked at used to hang on how often it was asked
                        events.append((int(side.bt_ex[r]), 2, r))
        events.sort()
        dust = self.dust(to_us / 1e6)
        # (2.4) others stepping in front of an order that rests: the other traders are asked (others.py; the built-in model is
        # reaction.undercut_share once the order has rested undercut_after_s)
        slug_, up_ = (o.market.slug if o.market is not None else ""), o.outcome == "Up"
        ahead = lambda t_, size_, how_: max(0.0, min(1.0, float(self.others.ahead(t_, slug_, up_, buy, o.price, t_ - o.rest_us / 1e6, size_, how_))))
        for t_us, kind, k in events:
            if o.remaining() <= dust:
                break
            t = t_us / 1e6
            if kind == 0:
                px, sz, td = float(side.tp[k]), float(side.ts[k]), int(side.td[k])
                against = (td <= 0) if buy else (td >= 0)        # a seller hitting bids fills a resting bid (0: side not known)
                if not against or sz <= 0:
                    continue
                better = (px < o.price - 5e-7) if buy else (px > o.price + 5e-7)
                at = abs(px - o.price) <= 5e-7
                mine = 1.0 - ahead(t, sz, "trade")
                if better:
                    if sz * mine > EPS:
                        self._book(o, [self._fill(o, o.price, min(o.remaining(), sz * mine), False, t)], False, t)
                        self._note_rest(o, t)
                elif at:
                    use = min(o.queue, sz)
                    o.queue -= use
                    if (sz - use) * mine > EPS:
                        self._book(o, [self._fill(o, o.price, min(o.remaining(), (sz - use) * mine), False, t)], False, t)
                        self._note_rest(o, t)
            elif kind == 1:
                opp_p = float((side.ap if buy else side.bp)[k, 0])
                opp_s = float((side.as_ if buy else side.bs)[k, 0])
                a = self._avail(o.token, opp_p, opp_s, "a" if buy else "b", t)
                q = min(o.remaining(), a * (1.0 - ahead(t, a, "book")))
                if q > EPS:
                    self._book(o, [self._fill(o, o.price, q, False, t)], False, t)
                    self._take(o.token, opp_p, q, opp_s, "a" if buy else "b", t)
                    self._note_rest(o, t)
            else:
                ps = (side.bp if buy else side.ap)[k]
                ss = (side.bs if buy else side.as_)[k]
                cur = 0.0
                for p, s in zip(ps, ss):
                    if p == p and abs(float(p) - o.price) <= 5e-7:
                        cur = float(s)
                        break
                if o.last_size is not None and cur < o.last_size:
                    o.queue = max(0.0, o.queue - float(self.cfg["queue_shrink_share"]) * (o.last_size - cur))
                o.last_size = cur
        o.seen_us = to_us
        self._reserve(o)
        if o.remaining() <= dust:
            self._close(o, "matched", "", to_us / 1e6)

    def _close(self, o, status, why, t):
        o.status, o.why, o.reserved, o.done_at = status, why, 0.0, t
        if o in self.live:
            self.live.remove(o)
            self._note_rest(o, t)
            if self.listen is not None and status == "canceled":
                self.listen("order", o, "CANCELLATION")

    def cancel(self, order_id):
        if getattr(self.sim, "_hang", None) is not None:
            self.sim.gone()
        self.advance()
        o = self.orders.get(str(order_id))
        if o is None:
            return {"canceled": [], "not_canceled": {str(order_id): "order not found"}}
        if o.status == "live":
            self._close(o, "canceled", "by the bot", self.sim.clock.now)
            return {"canceled": [o.id], "not_canceled": {}}
        if o.status == "pending":                      # held: Polymarket lets nobody cancel an order during its hold
            return {"canceled": [], "not_canceled": {o.id: "order can't be canceled while it is delayed"}}
        return {"canceled": [], "not_canceled": {o.id: f"order is {o.status}"}}

    # ---------------------------------------------------------------- what the bot can read back
    def order_json(self, order_id):
        self.advance()
        o = self.orders.get(str(order_id))
        if o is None:
            return None
        st = {"live": "LIVE", "matched": "MATCHED", "canceled": "CANCELED", "pending": "DELAYED", "unmatched": "CANCELED",
              "rejected": "CANCELED", "lost": "CANCELED"}.get(o.status, "LIVE")
        return {"id": o.id, "status": st, "market": o.market.cid if o.market else "", "asset_id": o.token, "side": o.side,
                "original_size": f"{o.shares:.6f}", "size_matched": f"{o.filled:.6f}", "price": f"{o.price:.4f}",
                "outcome": o.outcome, "order_type": o.otype, "expiration": str(int(o.expiration)),
                "associate_trades": [f["id"] for f in o.fills], "created_at": int(o.t_send)}

    def _state(self, r, now):
        """(status, the moment of its last change, has a transaction hash) of a trade record at `now`. chain.states:
        "nex" (Polymarket's exchange since 14 December 2026): MATCHED, then CONFIRMED; FAILED when its transaction
        failed, which a later CONFIRMED can follow. "clob" (before): MATCHED, MINED, CONFIRMED; RETRYING; FAILED."""
        st = r["chain"]
        name = self.chain.state(st, now)
        at = {"CONFIRMED": st["confirmed"], "MINED": st["mined"], "RETRYING": st["retry_from"], "FAILED": st["failed_at"]}.get(name, r["t"])
        hashed = name in ("MINED", "CONFIRMED")
        if self.nex:
            if name == "RETRYING" or (name == "MINED" and st["retry_from"] is not None):
                name, at, hashed = "FAILED", st["retry_from"], False     # (a FAILED that a CONFIRMED will follow)
            elif name == "MINED":
                name, at, hashed = "MATCHED", r["t"], False
        return name, at, hashed

    def trades_json(self, token=None, after=None):
        """Our fills as Polymarket's trade list gives them, newest first, each visible trade_list_lag_ms after it happened.
        A record is the TAKER's trade, as on Polymarket: an order of ours that took several prices at once is ONE record
        (size: all of it; price: one price, [exchange] trade_price says which) whose maker_orders hold each price it
        took; a resting order of ours that someone sold into is one entry in the maker_orders of that someone's record.
        [pieces] can make one order several records; [chain] gives each its status."""
        self.advance()
        now, lag = self.sim.clock.now, float(self.lat["trade_list_lag_ms"]) / 1000.0
        if after is not None and hasattr(after, "timestamp"):
            after = after.timestamp()
        token = None if token is None else str(token)
        out = []
        other = {"BUY": "SELL", "SELL": "BUY"}
        how = str(self.cfg["trade_price"]).lower()
        for r in reversed(self.records):
            if r["show"] + lag > now:
                continue
            if token is not None and r["token"] != token:
                continue
            if after is not None and r["t"] < float(after):
                continue
            g = r["parts"]
            f0 = g[0][0]
            o = self.orders[r["order"]]
            size = sum(f["shares"] * w for f, w, _ in g)
            status, at, hashed = self._state(r, now)
            if r["taker"]:
                px = (g[-1][0]["price"] if how == "last" else o.price if how == "limit"
                      else sum(f["usd"] * w for f, w, _ in g) / max(size, 1e-12) if how == "average" else f0["price"])
                makers = [{"order_id": "0x" + hashlib.sha256(("maker:" + f["id"] + (":%d" % j if j else "")).encode()).hexdigest(),
                           "owner": "someone", "maker_address": "0x" + "0" * 40, "matched_amount": f"{f['shares'] * w:.6f}",
                           "price": f"{f['price']:.4f}", "fee_rate_bps": "0", "asset_id": f["token"], "outcome": f["outcome"],
                           "side": other[f["side"]]} for f, w, j in g]
                taker_id = r["order"]
            else:
                px = f0["price"]
                makers = [{"order_id": r["order"], "owner": "sim", "maker_address": _our_address(),      # (2.1: our own order carries OUR address)
                           "matched_amount": f"{f0['shares']:.6f}", "price": f"{f0['price']:.4f}", "fee_rate_bps": "0",
                           "asset_id": f0["token"], "outcome": f0["outcome"], "side": f0["side"]}]
                taker_id = "0x" + hashlib.sha256(("taker:" + f0["id"]).encode()).hexdigest()
            tx = "0x" + ("%064x" % (0x7A0000 + int(f0["id"][1:]) + (r["bucket"] << 40))) if hashed else ""
            out.append({"id": r["id"], "market": o.market.cid if o.market else "", "asset_id": f0["token"],
                        "side": f0["side"] if r["taker"] else other[f0["side"]], "size": f"{size:.6f}", "price": f"{px:.4f}",
                        "fee_rate_bps": "0", "status": status, "match_time": str(int(r["t"])), "last_update": str(int(at)),
                        "outcome": f0["outcome"], "bucket_index": r["bucket"], "owner": "sim" if r["taker"] else "someone",
                        "maker_address": "0x" + "0" * 40, "transaction_hash": tx,
                        "trader_side": "TAKER" if r["taker"] else "MAKER", "taker_order_id": taker_id, "maker_orders": makers})
        return out

    def balance(self):
        """The dollars Polymarket reports. chain.wallet_at = "mined": a trade's dollars show when it is mined into the
        chain, not at its match."""
        self.advance()
        self.settle()
        if not self.unsettled:
            return max(0.0, self.cash)
        now, keep, gap = self.sim.clock.now, [], 0.0
        for r in self.unsettled:
            if r["void"] or r["chain"]["mined"] <= now:
                continue
            keep.append(r)
            gap += r["dcash"]
        self.unsettled = keep
        return max(0.0, self.cash - gap)

    def balance_on_chain(self):
        """(2.4) The wallet's dollars as the chain holds them now: every trade's dollars move when it is MINED (chain.mine_s
        after its match), and a trade that fails for good never moves any. What Polymarket's own read shows follows
        chain.wallet_at; this does not."""
        self.advance()
        self.settle()
        now, gap = self.sim.clock.now, 0.0
        for r in reversed(self.records):               # (newest first; nothing is mined later than a few minutes after its match)
            if r["t"] < now - 3600.0:
                break
            if not r["void"] and r["chain"]["mined"] > now:
                gap += r["dcash"]
        return max(0.0, self.cash - gap)

    # ---------------------------------------------------------------- results and redeeming
    def winner(self, m):
        """Polymarket's own result for the market: the recording's, or the other outcome for a market named in
        exchange.resolve_other or drawn by resolve_other_share (a close call the bot's own prices get wrong)."""
        w = self._recorded_winner(m)
        if w is None:
            return None
        other = self._other.get(m.slug)
        if other is None:
            other = self._other[m.slug] = resolves_other(self.cfg, self.sim.seed, m.slug, m.start)
        return ("DOWN" if w == "UP" else "UP") if other else w

    def _recorded_winner(self, m):
        if m.winner in ("UP", "DOWN"):
            return m.winner
        z = self.store.market_data(m.slug)
        best = None
        if z is not None:
            for o, name in (("u", "UP"), ("d", "DOWN")):
                s = z[o]
                if s.n:
                    i = s.n - 1
                    bids, asks = s.book(i)
                    mid = None
                    if bids and asks:
                        mid = (bids[0][0] + asks[0][0]) / 2
                    elif bids:
                        mid = bids[0][0]
                    elif asks:
                        mid = asks[0][0] - 0.5 if asks[0][0] < 0.5 else None
                    if len(s.tp):
                        mid = float(s.tp[-1]) if mid is None else mid
                    if mid is not None and (best is None or mid > best[0]):
                        best = (mid, name)
        m.winner = best[1] if best else None
        return m.winner

    def resolve_time(self, m):
        if m.resolve_at is None:
            lo, hi = self.cfg["resolve_s"]
            r = self.sim.rng_for("resolve:" + m.slug)
            m.resolve_at = m.end + lo + (hi - lo) * r.random()
        return m.resolve_at

    def resolved(self, m, now=None):
        now = self.sim.clock.now if now is None else now
        return now >= self.resolve_time(m)

    def settle(self):
        """Pays redeems that are due, and by itself the winning shares nobody redeemed (auto_redeem)."""
        now = self.sim.clock.now
        for tx, rec in list(self.redeems.items()):
            if rec[0] <= now and not rec[2]:
                self.cash += rec[1]
                rec[2] = True
        if not self.cfg["auto_redeem"] or self.world.outages.relayer_down(now):     # (the relayer does Polymarket's own redeeming too)
            return
        for token, sh in list(self.pos.items()):
            if sh <= 1e-9:
                continue
            m, o = self.store.by_token.get(token, (None, None))
            if m is None or now < self.resolve_time(m) + float(self.cfg["auto_redeem_s"]):
                continue
            w = self.winner(m)
            if (w == "UP" and o == "u") or (w == "DOWN" and o == "d"):
                self.cash += sh
            self.pos[token] = 0.0

    def redeem(self, cid, amounts=None):
        m = self.store.by_cid.get(str(cid).lower())
        now = self.sim.clock.now
        if m is None:
            return {"ok": False, "error": "unknown condition"}
        if self.world.outages.relayer_down(now):       # [outages] relayer: nothing can be redeemed until it is back
            self.world.outages.hits["redeems"] += 1
            return {"ok": False, "error": "RelayerError: the relayer is not available (simulated outage)"}
        if not self.resolved(m, now):
            return {"ok": False, "error": "execution reverted: result for condition not received yet"}
        self.settle()                                  # (2.3) what Polymarket has paid by itself by now is paid first: up to 2.2 a win
        # whose own payment was due (auto_redeem_s) and that nobody had looked at since was taken by this redeem and paid redeem_s later
        n = self.count["redeem:" + m.slug] = self.count.get("redeem:" + m.slug, 0) + 1
        if self.chain.redeem_fails(f"{m.slug}:{n}"):   # chain.redeem_fail_rate: this try fails; the shares stay where they are
            return {"ok": False, "error": "RelayerError: the transaction failed (simulated)"}
        self.chain.paid_gas("redeem")
        w = self.winner(m)
        pay = 0.0
        for token, o in ((m.up, "u"), (m.down, "d")):
            sh = self.pos.get(token, 0.0)
            if sh > 0:
                if (w == "UP" and o == "u") or (w == "DOWN" and o == "d"):
                    pay += sh
                self.pos[token] = 0.0
        lo, hi = self.cfg["redeem_s"]
        tx = "0x" + ("%064x" % (0x4ED0000000 + len(self.redeems) + 1))
        wait = (lo + (hi - lo) * self.sim.rng_for("redeem:" + m.slug).random()) * self._chain_x(now)
        self.redeems[tx] = [now + wait, pay, False]
        return {"ok": True, "tx": tx}

    def tx_done(self, tx):
        rec = self.redeems.get(tx)
        return bool(rec and rec[0] <= self.sim.clock.now)

    def equity(self):
        """Dollars plus open shares at cost-free mark: shares of unresolved markets at their last bid."""
        self.advance()
        self.settle()
        eq = self.cash + sum(r[1] for r in self.redeems.values() if not r[2])
        now = self.sim.clock.now
        for token, sh in self.pos.items():
            if sh <= 1e-9:
                continue
            m, o = self.store.by_token.get(token, (None, None))
            if m is None:
                continue
            if self.resolved(m, now):
                w = self.winner(m)
                eq += sh if ((w == "UP" and o == "u") or (w == "DOWN" and o == "d")) else 0.0
            else:
                bids, asks, _ = self.book(token, now)
                eq += sh * (bids[0][0] if bids else 0.5)
        return eq
