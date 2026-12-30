"""LS Controls (the LS Controls kit, LS_CONTROLS.md): four long-shot settings. Each is its own part of the kit, and
each works alone or with the others. All four live in config.json's "longshot" block and come off.

  ls_only      part lsonly   LS only: regular bets stay paper (they still happen, and the long shots still see them,
                             for "Require Existing Regular Trade" and Follow); only long shots copy live.
                             Off: every bet copies live, as before.
  regular_only part regonly  Regular only: long shots stay paper (sniper, engine and maker: they still happen, on
                             paper); only regular bets copy live. Off: as before. With LS only on as well, nothing
                             copies live.
  one_per_bet  part onebet   One long shot per bet: at most one long shot per window, of any kind (sniper, engine,
                             maker). The first one taken, or the first maker bid placed, locks the window. While on, it
                             stands in for Exclusive Mode, its lock rule, Max Longshots Per Window and the maker's fill
                             cap; off, those work as before.
  max_orders   part orders   Long-shot Max Orders: the most live orders one long shot sends. 0 = the copy's own Max
                             Orders per Bet, as before; 1 = one order, never re-quoted; 2 to 10 in between. It counts
                             the sniper's re-quotes, the engine's re-sends and a live maker's bids in its window.

Plain functions on numbers and dicts: nothing here sends an order, waits, or reads the network.
"""
import threading
from typing import Any, Dict, List, Optional

DEFAULTS: Dict[str, Any] = {
    "ls_only": False,       # True: only long shots copy live; regular bets stay paper
    "regular_only": False,  # True: only regular bets copy live; long shots stay paper (the maker too)
    "one_per_bet": False,   # True: at most one long shot per window, of any kind
    "max_orders": 0,        # live orders per long shot: 0 = the copy's Max Orders per Bet; 1 to 10
}
MAX_ORDERS = (0, 10)        # the range a Save accepts for max_orders
COVERS = {"engine": True, "maker": True}   # what Long-shot Max Orders covers besides the sniper: the engine's re-sends,
                                           # a live maker's bids (False: that one goes as before, whatever the number)
PARTS = set()               # the parts that are in: each part's own lines add its name when the bot starts

_TRUE = ("true", "1", "yes", "on")
_FALSE = ("false", "0", "no", "off", "")


# ── Reading the settings ────────────────────────────────────────────────────────────────────────────────────────────
def _flag(cfg: Any, key: str) -> bool:
    """A switch: True / False, or "on" / "off", "true" / "false", 1 / 0 from a hand-edited config.json; anything else
    leaves it as it comes."""
    v = cfg.get(key, DEFAULTS[key]) if isinstance(cfg, dict) else DEFAULTS[key]
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in _TRUE:
            return True
        if t in _FALSE:
            return False
    return bool(DEFAULTS[key])


def _whole(v: Any) -> Optional[int]:
    """A whole number from 3, 3.0 or "3"; None for anything else (true / false included)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v.is_integer() else None
    if isinstance(v, str):
        try:
            f = float(v.strip())
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    return None


def ls_only(cfg: Any) -> bool:
    return _flag(cfg, "ls_only")


def regular_only(cfg: Any) -> bool:
    return _flag(cfg, "regular_only")


def one_per_bet(cfg: Any) -> bool:
    return _flag(cfg, "one_per_bet")


def max_orders(cfg: Any) -> int:
    """Long-shot Max Orders: 0 to 10; a value that can't be used reads as it comes (0, the copy's own)."""
    n = _whole(cfg.get("max_orders", DEFAULTS["max_orders"])) if isinstance(cfg, dict) else None
    lo, hi = MAX_ORDERS
    return n if n is not None and lo <= n <= hi else int(DEFAULTS["max_orders"])


def check(cfg: Dict[str, Any], errs: List[str]) -> None:
    """longshot.normalize(), on every load and Save: the three settings as they are written (true / false, a whole
    number 0 to 10; an empty field is 0), or a message in errs (a Save is refused and nothing changes)."""
    for key, label in (("ls_only", "LS only"), ("regular_only", "regular only"), ("one_per_bet", "one long shot per bet")):
        v = cfg.get(key, DEFAULTS[key])
        if isinstance(v, str):
            t = v.strip().lower()
            v = True if t in _TRUE else (False if t in _FALSE else v)
        if v in (True, False):
            cfg[key] = bool(v)
        else:
            errs.append(f"{label} on/off must be true or false")
    lo, hi = MAX_ORDERS
    raw = cfg.get("max_orders", DEFAULTS["max_orders"])
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = DEFAULTS["max_orders"]                   # the field left empty: as it comes
    n = _whole(raw)
    if n is None or not lo <= n <= hi:
        errs.append(f"long-shot max orders must be a whole number from {lo} to {hi}")
    else:
        cfg["max_orders"] = n


# ── LS only (part lsonly) ───────────────────────────────────────────────────────────────────────────────────────────
def live_on(live_on: Any, is_ls: Any, cfg: Any) -> bool:
    """execute_trade: whether this bet copies live. With LS only on, a regular bet doesn't (it stays paper: its
    live_status is PAPER_ONLY); a long shot is as it was. Off: as it was."""
    return bool(live_on) and (bool(is_ls) or not ls_only(cfg))


# ── Regular only (part regonly) ─────────────────────────────────────────────────────────────────────────────────────
def ls_live_on(live_on: Any, is_ls: Any, cfg: Any) -> bool:
    """execute_trade: whether this bet copies live. With regular only on, a long shot doesn't (it stays paper: its
    live_status is PAPER_ONLY); a regular bet is as it was. Off: as it was."""
    return bool(live_on) and (not bool(is_ls) or not regular_only(cfg))


def maker_stays_paper(cfg: Any) -> bool:
    """The maker (main.py _mk_is_live, and its bids on the book): True while regular only is on or longshot.live is False.
    Its new bids are paper, and a live bid still on the book is cancelled."""
    return regular_only(cfg) or not (cfg or {}).get("live", True)


# ── Long-shot Max Orders (part orders) ──────────────────────────────────────────────────────────────────────────────
def max_attempts(is_ls: Any, cfg: Any, n: int) -> int:
    """The resting / re-quote loop (the sniper, and the engine as GTD / GTC): a long shot's most orders. n is the
    copy's own (Max Orders per Bet); a regular bet always keeps it."""
    m = max_orders(cfg)
    return m if (is_ls and m > 0) else n


def resends(cfg: Any, n: Any) -> Any:
    """The engine as FAK / FOK: its first order plus n re-sends, cut to Long-shot Max Orders - 1."""
    m = max_orders(cfg)
    if m <= 0 or not COVERS.get("engine", True):
        return n
    try:
        return max(0, min(int(n), m - 1))
    except (TypeError, ValueError):
        return n


_maker_lock = threading.Lock()
_maker_sent: Dict[int, int] = {}   # window start (ms) -> live maker bids that went on the book in it


def maker_full(cfg: Any, start_ms: Any, live: Any) -> bool:
    """A live maker: True once its window has had Long-shot Max Orders bids on the book. No new bid then, and a
    resting one isn't moved up (that would take a new bid). A paper maker is never limited."""
    m = max_orders(cfg)
    if not live or m <= 0 or not COVERS.get("maker", True):
        return False
    try:
        k = int(start_ms)
    except (TypeError, ValueError):
        return False
    with _maker_lock:
        return _maker_sent.get(k, 0) >= m


def maker_placed(bid: Any, start_ms: Any) -> None:
    """Counts a live maker bid that went on the book (it has an order id). A refused bid, or a paper one, doesn't count."""
    if bid is None or not getattr(bid, "live", False) or not getattr(bid, "order_id", None):
        return
    try:
        k = int(start_ms)
    except (TypeError, ValueError):
        return
    with _maker_lock:
        _maker_sent[k] = _maker_sent.get(k, 0) + 1
        for old in sorted(_maker_sent)[:-64]:          # keep the last 64 windows
            del _maker_sent[old]


# ── One long shot per bet (part onebet) ─────────────────────────────────────────────────────────────────────────────
def exclusive(cfg: Any) -> bool:
    """longshot.one_at_a_time_on(): True makes every place that asks "one long shot at a time?" get yes (execute_trade,
    the engine, the long-shot check, the maker), whatever Exclusive Mode's own switch says."""
    return one_per_bet(cfg)


def placed_locks(cfg: Any) -> bool:
    """longshot.placed_locks(): True makes a maker bid lock the window from when it is placed (not only once it fills),
    whatever What Locks The Window says."""
    return one_per_bet(cfg)


def maker_fill_cap(cfg: Any, own: int) -> int:
    """The maker's fills per window: 1 while one long shot per bet is on (its own bid goes on filling: one bet), else its
    own cap (maker.max_fills_per_window)."""
    return 1 if one_per_bet(cfg) else own


def maker_one_side(cfg: Any) -> bool:
    """True: the maker rests a bid on one side at a time (both sides are wanted only with a minimum chance under 0.5)."""
    return one_per_bet(cfg)


def pick_one(out: Dict[str, Any], bids: Any, start_ms: Any) -> Dict[str, Any]:
    """The maker wants a bid on both sides (possible with a minimum chance under 0.5): the one kept is the side whose
    bid is on the book already, else the side with the higher chance."""
    def rank(item):
        side, val = item
        b = (bids or {}).get(f"{start_ms}:{side}")
        rests = 1 if (b is not None and getattr(b, "state", "") in ("placing", "resting")) else 0
        try:
            p = float(val[1])
        except (TypeError, ValueError, IndexError):
            p = 0.0
        return (rests, p)
    side, val = max(out.items(), key=rank)
    return {side: val}


def other_side_kept(b: Any, bids: Any) -> bool:
    """True when the other side's maker bid of the same window is on the book (the reason one is cancelled)."""
    return any(o is not b and getattr(o, "start_ms", None) == getattr(b, "start_ms", None)
               and getattr(o, "side", None) != getattr(b, "side", None)
               and getattr(o, "state", "") in ("placing", "resting") for o in (bids or {}).values())


# ── The status line ─────────────────────────────────────────────────────────────────────────────────────────────────
def status_note(cfg: Any) -> str:
    """The end of the LONGSHOT status line (startup and every Save): the settings that are on, of the parts that are in."""
    out = []
    if "lsonly" in PARTS and ls_only(cfg):
        out.append("LS only: regular bets stay paper, long shots copy live")
    if "regonly" in PARTS and regular_only(cfg):
        out.append("regular only: long shots stay paper (the maker too), regular bets copy live")
    if {"lsonly", "regonly"} <= PARTS and ls_only(cfg) and regular_only(cfg):
        out.append("nothing copies live: LS only and regular only are both on")
    if "onebet" in PARTS and one_per_bet(cfg):
        out.append("one long shot per bet (any kind; a placed maker bid counts)")
    if "orders" in PARTS and max_orders(cfg) > 0:
        n = max_orders(cfg)
        out.append(f"long-shot max orders {n}" + (" (one order, never re-quoted)" if n == 1 else ""))
    return "".join(" | " + x for x in out)
