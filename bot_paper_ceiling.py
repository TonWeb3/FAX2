"""bot/paper_ceiling.py: the Paper Ceiling (PAPER_CEILING.md), the "core" part of the kit.

What it does: no live order of a regular bet goes out above paper's price + N cents. Paper is not touched: this only
changes the price of the live copy's orders, and whether the copy sends another one.

Where it acts (one call each, just before an order's price is used):
  bot/copy_fak.py  live_copy()   FAK and FOK copies: every order, after the copy has worked out its price (cap, sweep,
                                 the freshest ask, the 1-cent step-up over a refused price)
  bot/gtd_cap.py   live_copy()   GTD and GTC copies: every order, after the price is rounded to the book's tick

The rule, order by order:
  1. The ceiling is paper's price + copy_fak.paper_ceiling_cents (never above 0.99), rounded DOWN: to a tenth of a
     cent for FAK / FOK, to the book's tick for GTD / GTC (whole cents from 4c to 96c), so an order never stands above it.
  2. An order whose price is at or under the ceiling goes out exactly as before.
  3. An order whose price is above the ceiling:
       - the first order of a bet goes out at the ceiling;
       - a later order (a re-quote) whose ask is at or under the ceiling goes out at the ceiling;
       - a re-quote whose ask is above the ceiling (the market has run past it): with copy_fak.paper_ceiling_repeat off
         (as it comes) the copy stops there and keeps what it bought; on, the order goes out at the ceiling anyway (a
         FAK is then refused unless sellers came back down; a GTD waits at the ceiling for its rest), until Max Orders
         per Bet is used up.
  4. A stop is booked like "max attempts reached": nothing bought -> live_status TIMEOUT and copy_status
     <type>_CEILING (FAK_CEILING, FOK_CEILING, GTD_CEILING, GTC_CEILING); something bought -> live_status FILLED and
     <type>_PARTIAL or <type>_FILLED. live_attempts is then the number of orders actually sent. Whenever the ceiling
     held an order back or stopped the copy, trade["live_ceiling"] keeps the ceiling's price.

config.json "copy_fak" (Settings -> Paper ceiling; bot/copy_fak.py checks them with its own RANGES and BOOLS):
  paper_ceiling          false  on: the rule above applies; off (as it comes): orders are priced exactly as before
  paper_ceiling_cents    10     how far above paper's price an order may go, in cents (0 to 99; 0 = never above paper)
  paper_ceiling_repeat   false  a re-quote whose ask is above the ceiling: off = the copy stops; on = sent at the ceiling

Nothing here sends, waits or asks Polymarket anything: limit_for() is arithmetic on numbers the copy already has.
"""
import math
from typing import Any, Callable, Dict, Optional, Tuple

EPS = 1e-9

# The settings and their values as they come (bot/copy_fak.py adds them to its DEFAULTS, RANGES and BOOLS)
DEFAULTS: Dict[str, Any] = {
    "paper_ceiling": False,          # True: no live order above paper's price + paper_ceiling_cents
    "paper_ceiling_cents": 10.0,     # how far above paper's price an order may go (cents)
    "paper_ceiling_repeat": False,   # a re-quote whose ask is above the ceiling: False = stop; True = send at the ceiling
}
RANGES: Dict[str, Tuple[float, float, str]] = {
    "paper_ceiling_cents": (0.0, 99.0, "the paper ceiling must be 0 to 99 cents above paper's price"),
}
BOOLS: Tuple[str, ...] = ("paper_ceiling", "paper_ceiling_repeat")


def _num(x: Any) -> Optional[float]:
    """A float, or None for anything that isn't a usable number."""
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _flag(cfg: Any, key: str) -> bool:
    """A switch: True / False, or the words a hand-edited config.json may have ("on", "off", 1, 0...). Anything else
    (2, null, "maybe") leaves it as it comes."""
    v = cfg.get(key, DEFAULTS[key]) if isinstance(cfg, dict) else DEFAULTS[key]
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        w = v.strip().lower()
        if w in ("1", "true", "yes", "on"):
            return True
        if w in ("0", "false", "no", "off"):
            return False
    elif isinstance(v, (int, float)) and v in (0, 1):
        return v == 1
    return bool(DEFAULTS[key])


def on(cfg: Any) -> bool:
    """True when the ceiling is switched on (copy_fak.paper_ceiling)."""
    return _flag(cfg, "paper_ceiling")


def repeat(cfg: Any) -> bool:
    """True when a re-quote whose ask is above the ceiling still goes out, at the ceiling (copy_fak.paper_ceiling_repeat)."""
    return _flag(cfg, "paper_ceiling_repeat")


def cents(cfg: Any) -> float:
    """How far above paper's price an order may go, in cents (copy_fak.paper_ceiling_cents; 10 when unusable)."""
    c = _num(cfg.get("paper_ceiling_cents")) if isinstance(cfg, dict) else None
    lo, hi, _ = RANGES["paper_ceiling_cents"]
    return c if c is not None and lo <= c <= hi else float(DEFAULTS["paper_ceiling_cents"])


def kind(cfg: Any) -> str:
    """The GTD copy's order type for the copy_status of a stop: "GTC" or "GTD"."""
    ot = str(cfg.get("order_type") or "").strip().upper() if isinstance(cfg, dict) else ""
    return "GTC" if ot == "GTC" else "GTD"


def ceiling(paper: Any, cfg: Any, round_down: Optional[Callable[[float], float]] = None) -> Optional[float]:
    """Paper's price + the cents, at most 0.99, rounded down to a tenth of a cent (then by round_down, when given: the
    GTD copy passes its own rounding down to the book's tick). None when paper's price isn't a usable number."""
    p = _num(paper)
    if p is None or p <= 0:
        return None
    top = min(0.99, p + cents(cfg) / 100.0)
    top = math.floor(top * 1000.0 + 1e-6) / 1000.0
    if round_down is not None:
        top = float(round_down(top))
    return round(top, 4)


def limit_for(limit: Any, ask: Any, paper: Any, attempt_num: Any, cfg: Any,
              round_down: Optional[Callable[[float], float]] = None,
              trade: Optional[Dict[str, Any]] = None) -> Tuple[Optional[float], str]:
    """The price the order goes out at, and a note for the log ("" when the ceiling didn't change anything).

    limit        the price the copy worked out for this order
    ask          the ask that price was built on (the freshest ask for a re-quote; paper's price, or Price Fix's
                 first_ask, for the first order)
    paper        paper's entry price
    attempt_num  1 for the bet's first order, 2 and up for re-quotes
    cfg          the copy's settings (bot/copy_fak.py merged(): copy_fak with its defaults)
    round_down   how the GTD copy rounds a price down to the book's tick (None: a tenth of a cent)
    trade        the bet: when the ceiling acts, trade["live_ceiling"] keeps the ceiling's price

    Returns (limit, "") unchanged, (the ceiling, note) when the order is held to it, or (None, note) when the copy
    stops: a re-quote whose ask is above the ceiling, with paper_ceiling_repeat off."""
    if not on(cfg):
        return limit, ""
    lim = _num(limit)
    top = ceiling(paper, cfg, round_down)
    if lim is None or top is None or lim <= top + EPS:
        return limit, ""
    if isinstance(trade, dict):
        trade["live_ceiling"] = top
    over = f"paper {float(paper):.4f} + {cents(cfg):g}¢ = {top:.4f}"
    a = _num(ask)
    try:
        later = int(attempt_num or 1) > 1
    except (TypeError, ValueError):
        later = False
    if later and a is not None and a > top + EPS and not repeat(cfg):
        return None, f"stopped at the paper ceiling: the ask {a:.4f} is above {over}"
    return top, f"held to the paper ceiling ({over}); the copy's price was {lim:.4f}"


def stop(trade: Dict[str, Any], kind_label: str, note: str, shares: Any, usd: Any, target_usd: Any, slug: Any,
         log: Callable[[str], Any], attempt_num: Any = None) -> None:
    """The copy stops at the ceiling: booked like "max attempts reached", with its own copy_status when nothing filled."""
    if attempt_num is not None:
        try:
            trade["live_attempts"] = max(0, int(attempt_num) - 1)   # the orders actually sent (this one wasn't)
        except (TypeError, ValueError):
            pass
    k = str(kind_label or "FAK").strip().upper()
    got_sh, got_usd, want = _num(shares) or 0.0, _num(usd) or 0.0, _num(target_usd) or 0.0
    if got_sh > 0:
        trade["live_status"] = "FILLED"
        trade["copy_status"] = f"{k}_PARTIAL" if got_usd < want * 0.99 else f"{k}_FILLED"
        log(f"LIVE copy {note} for {slug}: covered ${got_usd:.2f} of ${want:.2f} ({got_sh:.2f} shares)")
    else:
        trade["live_status"], trade["copy_status"] = "TIMEOUT", f"{k}_CEILING"
        log(f"LIVE copy {note} for {slug}: nothing filled")


def status_note(c: Any) -> str:
    """The end of the copy's status line (startup and every Save): "" when the ceiling is off or the copy is off."""
    if not isinstance(c, dict) or not c.get("enabled", True) or not on(c):
        return ""
    then = ("a re-quote whose ask is above it still goes out, at it" if repeat(c)
            else "a re-quote whose ask is above it stops the copy")
    return f" | paper ceiling: no order above paper + {cents(c):g}¢ ({then})"
