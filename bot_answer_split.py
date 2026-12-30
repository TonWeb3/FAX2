"""bot/answer_split.py: the answer split (ANSWER_SPLIT.md). It changes no order and no bet. It splits the answer time
of each live order into the part Polymarket took, the network's part and the bot's own part, and writes them in the log.

Where the numbers come from
  rust_clob (the bot's Rust order library) signs an order, hands it to one of its four sender threads, and that thread
  POSTs it to Polymarket over the kept-open connection and reads the whole answer. Rust times this itself and puts the
  times in the dict it gives back: sign_time_us (the signing) and total_time_us (from the start of the signing until the
  answer was read). So
      rust = total_time_us - sign_time_us
  is the order's time on the wire and inside Polymarket, with nothing of Python in it.

  The times the bot already logs ("net" on the SPEED lines, "Polymarket answered in N ms" on the long-shot lines) are
  timed in Python: from handing the order to Rust until Python has the answer in hand. On top of rust they hold Python's
  part: an order thread picking the answer up, the event loop getting back to the copy, reading Polymarket's answer.

  The order link log (bot/order_link.py, from the GTD Cap kit) times a tiny request (GET /time) over the same connection
  every 8 seconds. Its round trip is the network there and back plus Polymarket's front door, with no order work in it.

  The split of the time T shown on a log line:
      network    = the order link's newest round trip (unknown when that log isn't in the bot, or its number is old)
      Polymarket = rust - network     ("Polymarket+network" = rust, when the network part is unknown)
      bot        = T - rust
  The three add up to T.

Settings (config.json "entry_quote"; Settings page -> Entry Quote Log card):
  split              true / false (false as it comes): the notes on the log lines, the summary line, the trade fields.
  split_summary_min  minutes between ANSWER SPLIT summary lines (10 as it comes; 0 = no summary).
The raw numbers ride along with every order's result whether the switch is on or off (a small dict); the switch only
decides whether anything is written.
"""
import statistics
import sys
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

DEFAULTS: Dict[str, Any] = {"split": False, "split_summary_min": 10.0}
KEEP = 2000                 # the summary looks at the newest this many orders
LINK_MAX_AGE_S = 120.0      # an order link round trip older than this isn't used as "the network now"
_RECENT: deque = deque(maxlen=KEEP)
_STATE: Dict[str, float] = {"last_summary": 0.0}


# ── Settings ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _cfg() -> Dict[str, Any]:
    """The bot's entry_quote settings as they are in use (a Save on the Settings page changes them at once)."""
    try:
        from bot.config import settings
        return dict(getattr(settings, "ENTRY_QUOTE", None) or {})
    except Exception:
        return {}


def on(cfg: Optional[Dict[str, Any]] = None) -> bool:
    """Is the answer split switched on?"""
    c = _cfg() if cfg is None else cfg
    return bool(c.get("split"))


def summary_min(cfg: Optional[Dict[str, Any]] = None) -> float:
    """Minutes between summary lines (0 = none)."""
    c = _cfg() if cfg is None else cfg
    try:
        m = float(c.get("split_summary_min", DEFAULTS["split_summary_min"]))
    except (TypeError, ValueError):
        m = DEFAULTS["split_summary_min"]
    return m if m == m and m >= 0 else DEFAULTS["split_summary_min"]


def read_settings(block: Any, out: Dict[str, Any]) -> List[str]:
    """bot/config.py's entry_quote() hands its block here: "split" (true / false) and "split_summary_min" (a number,
    0 or more) go into out. What can't be read comes back as a list of problems, and the save is refused, as it is for
    the other entry_quote values."""
    bad: List[str] = []
    if not isinstance(block, dict):
        return bad
    v = block.get("split")
    if not (v is None or (isinstance(v, str) and not v.strip())):
        if isinstance(v, str):
            v = {"true": True, "on": True, "yes": True, "1": True,
                 "false": False, "off": False, "no": False, "0": False}.get(v.strip().lower())
        if isinstance(v, (bool, int, float)) and v in (0, 1):
            out["split"] = bool(v)
        else:
            bad.append("entry_quote.split must be true or false")
    v = block.get("split_summary_min")
    if not (v is None or (isinstance(v, str) and not v.strip())):
        try:
            n = float(v)
            if isinstance(v, bool) or n != n or n in (float("inf"), float("-inf")) or n < 0:
                raise ValueError(v)
            out["split_summary_min"] = n
        except (TypeError, ValueError):
            bad.append("entry_quote.split_summary_min must be a number, 0 or more")
    return bad


def status_line(cfg: Optional[Dict[str, Any]] = None) -> str:
    """The ANSWER SPLIT line for the log (at startup, and when a Save changes the two settings)."""
    c = _cfg() if cfg is None else cfg
    if not on(c):
        return "ANSWER SPLIT: off (no line is changed)"
    m = summary_min(c)
    return ("ANSWER SPLIT: on: each live order's answer time split into Polymarket / network / bot on the SPEED "
            "and long-shot order lines" + (f"; summary every {m:g} min" if m > 0 else "; no summary"))


def changed(new: Optional[Dict[str, Any]], old: Optional[Dict[str, Any]]) -> bool:
    """Did a Save change the switch or the summary minutes?"""
    return on(new or {}) != on(old or {}) or summary_min(new or {}) != summary_min(old or {})


# ── The numbers of one order ─────────────────────────────────────────────────────────────────────────────────────────
def _link_ms() -> Optional[float]:
    """The order link log's newest round trip in ms (bot/order_link.py), or None when it isn't there or is old."""
    ol = sys.modules.get("bot.order_link")
    try:
        lt = ol.last() if ol is not None else None
        if not lt:
            return None
        ms, age_s = float(lt[0]), float(lt[1])
        return ms if (ms > 0 and age_s <= LINK_MAX_AGE_S) else None
    except Exception:
        return None


def attach(result: Any, rust: Any, otype: Any, t_wait: float, t_got: Optional[float],
           t_done: Optional[float] = None, key: str = "split") -> Any:
    """The two order senders call this with rust_clob's answer dict (bot/copy_fak.py place_async for FAK / FOK copies,
    bot/clob_trader.py place_limit_buy_async for GTD / GTC copies and every long shot). It puts the raw numbers in
    result[key] and keeps them for the summary, then gives result back. It never raises.
      t_wait  time.perf_counter() when Python started waiting for the answer (the order was with Rust by then)
      t_got   time.perf_counter() when Python had Rust's answer (None: never had it)
      t_done  time.perf_counter() when the result was ready to hand back (None: now)"""
    try:
        if not isinstance(result, dict) or not isinstance(rust, dict):
            return result
        total = rust.get("total_time_us")
        if total is None or float(total) <= 0:
            return result
        sign = float(rust.get("sign_time_us") or 0.0)
        now = time.perf_counter() if t_done is None else t_done
        got = now if t_got is None else t_got
        sp = {
            "rust_ms": round(max(0.0, (float(total) - sign) / 1000.0), 2),   # Rust's own time: the wire and Polymarket
            "sign_ms": round(sign / 1000.0, 3),                              # Rust's signing
            "wait_ms": round(max(0.0, (got - t_wait) * 1000.0), 2),          # Python waiting until it had the answer
            "done_ms": round(max(0.0, (now - t_wait) * 1000.0), 2),          # ... until the result was ready
            "link_ms": _link_ms(),                                           # the order link's newest round trip
            "otype": str(otype or "?").upper(),
            "http": int(rust.get("http_status") or 0),
            "t": time.time(),
        }
        result[key] = sp
        _RECENT.append(sp)
    except Exception:
        pass
    return result


def parts(sp: Any, shown_ms: Any = None) -> Optional[Dict[str, Optional[float]]]:
    """The split of one order: {"polymarket", "network", "bot", "rust"} in ms. shown_ms is the time on the log line
    the split goes with (None: the time until the result was ready). "polymarket" and "network" are None when the
    network part is unknown; "rust" (the two together) is always there."""
    try:
        if not isinstance(sp, dict) or sp.get("rust_ms") is None:
            return None
        rust = float(sp["rust_ms"])
        shown = float(shown_ms) if shown_ms is not None else float(sp.get("done_ms") or rust)
        link = sp.get("link_ms")
        net = min(float(link), rust) if link is not None else None
        return {"polymarket": (rust - net) if net is not None else None, "network": net,
                "bot": max(0.0, shown - rust), "rust": rust}
    except (TypeError, ValueError):
        return None


def note(sp: Any, shown_ms: Any) -> str:
    """The end of a log line: " | split: Polymarket N ms + network N ms + bot N ms". Nothing while the switch is off
    or when the order has no split (sent without rust_clob's own sender threads). Never raises."""
    try:
        if not on():
            return ""
        p = parts(sp, shown_ms)
        if p is None:
            return ""
        if p["network"] is None:
            return f" | split: Polymarket+network {p['rust']:.0f} ms + bot {p['bot']:.0f} ms"
        return f" | split: Polymarket {p['polymarket']:.0f} ms + network {p['network']:.0f} ms + bot {p['bot']:.0f} ms"
    except Exception:
        return ""


def keep(trade: Any, sp: Any, shown_ms: Any) -> None:
    """With the switch on: the split goes on the trade (state_data.json and the trades CSV): live_split_rust_ms,
    live_split_polymarket_ms, live_split_network_ms, live_split_bot_ms. The newest order of the copy wins, as with
    live_answer_ms. Never raises."""
    try:
        if not on() or not isinstance(trade, dict):
            return
        p = parts(sp, shown_ms)
        if p is None:
            return
        r1 = lambda x: None if x is None else round(float(x), 1)
        trade["live_split_rust_ms"] = r1(p["rust"])
        trade["live_split_polymarket_ms"] = r1(p["polymarket"])
        trade["live_split_network_ms"] = r1(p["network"])
        trade["live_split_bot_ms"] = r1(p["bot"])
    except Exception:
        pass


# ── The summary line ─────────────────────────────────────────────────────────────────────────────────────────────────
def summary(window_s: float) -> Optional[str]:
    """The summary text for the orders of the last window_s seconds, one group per order type, or None when there
    were none. Here "bot" is Python's part up to the result being ready (done_ms - rust_ms)."""
    cut = time.time() - float(window_s)
    rows = [sp for sp in list(_RECENT) if sp.get("t", 0) >= cut]
    if not rows:
        return None
    out = []
    for ot in sorted({sp["otype"] for sp in rows}):
        g = [sp for sp in rows if sp["otype"] == ot]
        bot = [max(0.0, sp["done_ms"] - sp["rust_ms"]) for sp in g]
        pm = [sp["rust_ms"] - min(sp["link_ms"], sp["rust_ms"]) for sp in g if sp.get("link_ms") is not None]
        if len(pm) == len(g):
            head = f"Polymarket median {statistics.median(pm):.0f} ms, slowest {max(pm):.0f} ms"
        else:
            rust = [sp["rust_ms"] for sp in g]
            head = f"Polymarket+network median {statistics.median(rust):.0f} ms, slowest {max(rust):.0f} ms"
        out.append(f"{ot} {len(g)}: {head}; bot median {statistics.median(bot):.0f} ms, slowest {max(bot):.0f} ms")
    links = [sp["link_ms"] for sp in rows if sp.get("link_ms") is not None]
    tail = f" | network (order link) median {statistics.median(links):.0f} ms" if links else ""
    return f"{len(rows)} order{'s' if len(rows) != 1 else ''}: " + " | ".join(out) + tail


def maybe_summary(log: Callable[[str], Any]) -> None:
    """main.py's order_conn_keeper calls this about once a second: it writes the ANSWER SPLIT line when one is due.
    The first one comes split_summary_min minutes after the switch is turned on. Never raises."""
    try:
        c = _cfg()
        if not on(c):
            _STATE["last_summary"] = 0.0
            return
        m = summary_min(c)
        if m <= 0:
            return
        now = time.time()
        if _STATE["last_summary"] <= 0:
            _STATE["last_summary"] = now
            return
        if now - _STATE["last_summary"] < m * 60.0:
            return
        _STATE["last_summary"] = now
        text = summary(m * 60.0)
        log(f"ANSWER SPLIT, last {m:g} min: " + (text if text else "no live order went out"))
    except Exception:
        pass
