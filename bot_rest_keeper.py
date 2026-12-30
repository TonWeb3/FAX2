"""bot/rest_keeper.py: the rest of a partly filled order, kept on the book on purpose (UPDATE_1_FIXES.md, part keep_rest).

A GTD or GTC order that fills only in part leaves its rest on the book as a bid at the order's price. This file is for
the choice "let it stay there". The part that filled is booked by the code that sent the order (main.py's own order
loop, or bot/gtd_cap.py) as soon as it knows of it: from Polymarket's answer when the answer carries the amounts, or
from the order's record while it rests when the answer came without them. The rest is handed to keep() below, and
from then on:

  * every KEEP_POLL_S seconds Polymarket's own record of the order is read (one request). Shares it has matched since
    the last look are booked on the bet at the order's price: a resting order fills at its own price, and Polymarket
    charges a resting order no taker fee;
  * the rest is cancelled when KEEP_REST_S seconds have passed since the order's answer (0: when its window ends, less
    KEEP_END_MARGIN_S), or when the bet is no longer open. What it bought up to then is booked;
  * the bet's record carries "live_rest" (the order, its price, the shares booked from it so far, when it ends).
    main.py's pass over the open bets calls on_pass() for such a bet: a rest whose keeper is gone (the bot was
    restarted) is taken up again, and a rest is never left on the book past its window's end;
  * when trading is stopped (the Stop button), main.py calls end_all(): every kept rest is cancelled and booked
    (KEEP_END_ON_STOP off: they stay to their time). A shutdown of the bot cancels nothing: the next start takes the
    rests up again.

Nothing here starts unless one of the two switches below is on. A rest that is on the book is watched and ended whatever
the switches say afterwards. Paper trading never comes here."""
import asyncio
import time
from typing import Any, Dict, Optional

KEEP_REST_LOOP = False      # U1 FIX keep_rest: main.py's own order loop: True = a partly filled GTD / GTC order is booked at once and its rest is kept on the book
KEEP_REST_GTD = False       # U1 FIX keep_rest: the regular bet's GTD / GTC copy (bot/gtd_cap.py): True = the same there
KEEP_REST_S = 0.0           # U1 FIX keep_rest: seconds the rest stays on the book after the order's answer (0 = until its window ends)
KEEP_POLL_S = 1.0           # U1 FIX keep_rest: how often the rest is looked at; what it bought is booked at the next look
KEEP_END_MARGIN_S = 1.0     # U1 FIX keep_rest: a rest that stays to its window's end is cancelled this long before the end
KEEP_FULL_AT = 0.99         # U1 FIX keep_rest: an order filled to this share of its shares or of its dollars has no rest worth keeping
KEEP_GIVE_UP_S = 60.0       # U1 FIX keep_rest: a rest that cannot be shown to be off the book is given up this long after its end (a cancel went out at every try)
KEEP_END_ON_STOP = True     # U1 FIX keep_rest: True = kept rests are cancelled and booked when trading is stopped (the Stop button); False = they stay on the book to their time
KEEP_LIST_WAITS_S = (0.0, 0.25, 0.5)   # U1 FIX keep_rest: a part fill first seen in the order's record: seconds waited before each read of the trade list for what it cost; () = booked at once at the order's own price

_kept: Dict[str, Dict[str, Any]] = {}     # order id -> what the keeper needs while it runs: the bet, the trader, the log ...
_ending: set = set()                      # the orders that are being ended right now
_task: Optional["asyncio.Task"] = None    # the keeper, while there is a rest to keep
_wake: Optional["asyncio.Event"] = None   # set when a new rest arrives, so the keeper does not sleep through its start
_IO = ("trader", "state", "settings", "log", "save", "sync", "broadcast")


def is_part(got_shares: float, got_usd: float, order_shares: float, order_usd: float) -> bool:
    """True when what an order got is only a part of it: neither its shares nor its dollars, to within KEEP_FULL_AT.
    (Either one is enough for "in full": an order can be used up by its shares or by its dollars.)"""
    at = float(KEEP_FULL_AT)
    return not (float(got_shares) >= float(order_shares) * at or float(got_usd) >= float(order_usd) * at)


async def first_part(trader: Any, order_id: str, token_id: Any, matched: float, limit: float) -> tuple:
    """What a partly filled order has bought so far, as (shares, dollars, exact). The order's record says how many
    shares; what each of them cost is in the trade list, which can run late: it is read after each wait of
    KEEP_LIST_WAITS_S until it shows them. Shares it does not show are counted at the order's own price, the most they
    can have cost; exact is then False, and the cost is set right when the rest ends (_true_up)."""
    matched, limit = float(matched), float(limit)
    sh = usd = 0.0
    for wait in tuple(KEEP_LIST_WAITS_S):
        if wait:
            await asyncio.sleep(float(wait))
        try:
            fills = await asyncio.to_thread(trader.get_order_fills, order_id, token_id) or []
            a = sum(float(f["size"]) for f in fills)
            b = sum(float(f["size"]) * float(f["price"]) for f in fills)
        except Exception:
            a = b = 0.0
        if a > sh:
            sh, usd = a, b
        if sh >= matched * 0.99:
            break
    exact = sh >= matched * 0.99
    if not exact:                          # the list is behind: the shares it does not show, at the order's price
        usd += (matched - sh) * limit
        sh = matched
    return sh, usd, exact


def _off_book(status: str) -> bool:
    """True when an order's record says the order is no longer on the book."""
    return status in ("MATCHED", "INVALID", "EXPIRED") or status.startswith("CANCEL")


def _stake(balance: float, settings: Any) -> float:
    """The bot's stake for its next bet from a balance, as bot/copy_fak.py bot_stake() works it out."""
    if balance < 1.0:
        return 0.0
    if str(getattr(settings, "RISK_TYPE", "percent") or "percent").lower() == "fixed":
        stake = float(settings.RISK_VALUE)
    else:
        stake = float(settings.RISK_VALUE) / 100.0 * balance
    return round(max(1.0, min(stake, balance)), 2)


def _add(trade: Dict[str, Any], shares: float, usd: float, state: Dict[str, Any], settings: Any) -> None:
    """Adds shares the rest bought to the bet's record, in the record's own shape, and takes their cost off the balance
    in memory."""
    rest = trade.get("live_rest") or {}
    had = float(trade.get("live_shares") or 0.0)
    if "live_raw_usd" in trade:           # a record kept by bot/copy_fak.py or bot/gtd_cap.py: the dollars without the fee, the fee on its own
        fee = float(trade.get("live_fee") or 0.0)
        tot_sh, tot_usd = had + shares, float(trade.get("live_raw_usd") or 0.0) + usd
        trade["live_shares"], trade["live_raw_usd"] = round(tot_sh, 4), round(tot_usd, 4)
        trade["live_entry_price"] = round(tot_usd / tot_sh, 4)
        trade["live_amount"] = round(tot_usd + fee, 2)
        paper = float(trade.get("paper_entry_price") or 0.0)
        if paper > 0:
            trade["live_slippage"] = round(tot_usd / tot_sh - paper, 4)
        if rest.get("target_usd"):
            partial = tot_usd < float(rest["target_usd"]) * 0.99
            trade["copy_status"] = f"{rest.get('otype') or 'GTD'}_{'PARTIAL' if partial else 'FILLED'}"
            trade["ls_partial"] = partial
        if isinstance(trade.get("live_fills"), list):
            trade["live_fills"].append({"attempt": int(trade.get("live_attempts") or 1), "role": "maker", "shares": round(shares, 4),
                                        "usd": round(usd, 4), "price": round(usd / shares, 4), "match_ts": None,
                                        "rested_s": round(time.time() - float(rest.get("since") or time.time()), 2), "exact": True})
    else:                                  # a record kept by main.py's own loop: shares, dollars, the price paid on average
        was = float(trade.get("live_entry_price") or 0.0)
        trade["live_shares"] = had + shares
        trade["live_amount"] = float(trade.get("live_amount") or 0.0) + usd
        trade["live_entry_price"] = trade["live_amount"] / trade["live_shares"]
        if was > 0 and isinstance(trade.get("live_slippage"), (int, float)):      # (slippage = price paid - the ask the bet was sent at)
            trade["live_slippage"] = float(trade["live_slippage"]) + trade["live_entry_price"] - was
    balance = max(0.0, float(state.get("live_balance") or 0.0) - usd)
    state["live_balance"] = balance
    state["precomputed_live_stake"] = _stake(balance, settings)


async def _tell(*fns: Any) -> None:
    """save, sync, broadcast: whatever was handed over, each called the way it wants, none allowed to stop the keeper."""
    for fn in fns:
        if fn is None:
            continue
        try:
            out = fn()
            if asyncio.iscoroutine(out):
                await out
        except Exception:
            pass


async def _true_up(trade: Dict[str, Any], rest: Dict[str, Any], trader: Any, state: Dict[str, Any], settings: Any, log: Any) -> None:
    """A first part that was booked at the order's own price because the trade list was late: now that the rest is
    ending, the list is read once more, and if it shows all the shares booked from this order, the bet's cost is set to
    what those fills cost. (main.py's loop only; the GTD copy reads the list with its own, longer waits.)"""
    if not rest.get("approx") or "live_raw_usd" in trade or trade.get("status") != "OPEN":
        return
    try:
        fills = await asyncio.to_thread(trader.get_order_fills, rest["order_id"], trade.get("token_id")) or []
        sh = sum(float(f["size"]) for f in fills)
        usd = sum(float(f["size"]) * float(f["price"]) for f in fills)
    except Exception:
        return
    seen, spent = float(rest["seen"]), float(rest["spent"])
    if abs(sh - seen) > max(0.011, seen * 0.01):          # the list does not show these shares (yet): the cost stays as booked
        return
    rest["approx"] = False
    diff = usd - spent
    if abs(diff) < 0.005 or float(trade.get("live_shares") or 0.0) <= 0:
        return
    was = float(trade.get("live_entry_price") or 0.0)
    trade["live_amount"] = float(trade.get("live_amount") or 0.0) + diff
    trade["live_entry_price"] = trade["live_amount"] / float(trade["live_shares"])
    if was > 0 and isinstance(trade.get("live_slippage"), (int, float)):
        trade["live_slippage"] = float(trade["live_slippage"]) + trade["live_entry_price"] - was
    balance = max(0.0, float(state.get("live_balance") or 0.0) - diff)
    state["live_balance"] = balance
    state["precomputed_live_stake"] = _stake(balance, settings)
    rest["spent"] = usd
    log(f"REST of order {rest['order_id']}: the trade list now shows what its fills cost, ${usd:.2f} (booked ${spent:.2f} at the order's price); "
        f"the bet's cost is set to that")


def _over(trade: Dict[str, Any], rest: Dict[str, Any], why: str, log: Any) -> None:
    """Marks a rest as over and says so in the log."""
    oid = str(rest.get("order_id"))
    rest["done"], rest["ended"] = True, why
    _kept.pop(oid, None)
    if "live_raw_usd" in trade:           # (the GTD copy keeps the time its orders were on the book)
        trade["live_rest_s"] = round(float(trade.get("live_rest_s") or 0.0) + max(0.0, time.time() - float(rest.get("since") or time.time())), 2)
    log(f"REST of order {oid} is over ({why}): {float(rest['seen']) - float(rest['first']):.2f} shares bought while it rested, "
        f"{float(rest['seen']):.2f} of {float(rest['order_shares']):.2f} by the order in all")


async def _look(trade: Dict[str, Any], trader: Any, state: Dict[str, Any], settings: Any, log: Any) -> str:
    """One look at Polymarket's record of the order: books what it has matched since the last look. Hands back the
    record's status in capitals ("" when the record could not be read, "DONE" when the rest is over already)."""
    rest = trade.get("live_rest")
    if not isinstance(rest, dict) or rest.get("done"):
        return "DONE"
    try:
        rec = await asyncio.to_thread(trader.get_order, rest["order_id"])
    except Exception:
        rec = None
    if rec is not None and not isinstance(rec, dict):
        rec = rec.model_dump() if hasattr(rec, "model_dump") else None
    if not rec:
        return ""
    try:
        matched = float(rec.get("size_matched") or 0.0)
    except (TypeError, ValueError):
        return ""
    rest = trade.get("live_rest")                     # (it can have been ended while the record was being read)
    if not isinstance(rest, dict) or rest.get("done"):
        return "DONE"
    oid, price, seen = rest["order_id"], float(rest["price"]), float(rest["seen"])
    more = matched - seen
    if more >= 0.005:
        # what the rest can still buy, by the order's shares or by its dollars, whichever is more
        room = max(float(rest["order_shares"]) - seen, (float(rest["order_usd"]) - float(rest["spent"])) / price)
        if more > room + 0.011:
            log(f"REST of order {oid}: its record says {more:.2f} more shares, the rest can hold {max(0.0, room):.2f}; {max(0.0, room):.2f} are booked")
            more = max(0.0, room)
    if more >= 0.005:
        usd = more * price
        rest["seen"], rest["spent"] = seen + more, float(rest["spent"]) + usd
        if trade.get("status") == "OPEN":
            _add(trade, more, usd, state, settings)
            log(f"REST of order {oid}: +{more:.2f} shares @ {price:.4f} (${usd:.2f}) while it rested; the bet now has {float(trade.get('live_shares') or 0.0):.2f} shares")
        else:
            log(f"REST of order {oid}: {more:.2f} shares bought after the bet was closed; they are in the wallet and not on the bet's record")
    status = str(rec.get("status") or "").upper()     # LIVE, MATCHED, CANCELED ... (the docs also show ORDER_STATUS_LIVE ...)
    if status.startswith("ORDER_STATUS_"):
        status = status[len("ORDER_STATUS_"):]
    return status or "LIVE"


async def end_rest(trade: Dict[str, Any], *, trader: Any, state: Dict[str, Any], settings: Any, log: Any, why: str = "",
                   save: Any = None, sync: Any = None, broadcast: Any = None, waits: Any = (0.0, 0.25, 0.75)) -> bool:
    """Ends a kept rest: cancels the order, books what it bought up to the cancel, and marks the rest as over once the
    order's record says it is off the book. Safe to call again and again (main.py's pass and the keeper can both want
    to). True when the rest is over."""
    rest = trade.get("live_rest")
    if not isinstance(rest, dict) or rest.get("done"):
        return True
    oid = str(rest["order_id"])
    if oid in _ending:
        return False
    _ending.add(oid)
    try:
        note = ""
        try:
            ans = await asyncio.to_thread(trader.cancel_order, oid)
            if isinstance(ans, dict) and ans.get("ok") is False:
                note = str(ans.get("error") or "not accepted")
        except Exception as e:
            note = f"{type(e).__name__}: {e}"
        if note and not rest.get("cancel_note"):      # (said once for a rest, not at every try)
            rest["cancel_note"] = note
            log(f"REST of order {oid}: the cancel did not go through ({note}); it is tried again")
        status = ""
        for wait in waits:
            if wait:
                await asyncio.sleep(wait)
            status = await _look(trade, trader, state, settings, log)
            if status == "DONE" or _off_book(status):
                break
        over = status == "DONE" or _off_book(status)
        if not over and time.time() >= float(rest.get("until") or 0.0) + float(KEEP_GIVE_UP_S):
            over = True
            why = (f"GIVEN UP {float(KEEP_GIVE_UP_S):g}s after its end: its record "
                   + ("could not be read" if not status else f"still says {status}") + "; look at this order on Polymarket")
        if over and not rest.get("done"):
            await _true_up(trade, rest, trader, state, settings, log)
            _over(trade, rest, why or "ended", log)
        await _tell(save, sync, broadcast)
        return over
    finally:
        _ending.discard(oid)


async def _run() -> None:
    """The keeper: looks at every kept rest in turn, ends the ones whose time is up, and stops when none is left."""
    global _task, _wake
    _wake = asyncio.Event()
    try:
        while _kept:
            for oid, e in list(_kept.items()):
                trade = e["trade"]
                rest = trade.get("live_rest")
                if not isinstance(rest, dict) or rest.get("done") or str(rest.get("order_id")) != oid:
                    _kept.pop(oid, None)
                    continue
                io = {k: e.get(k) for k in _IO}
                try:
                    if trade.get("status") != "OPEN":
                        await end_rest(trade, why="the bet is closed", **io)
                    elif time.time() >= float(rest["until"]):
                        await end_rest(trade, why="its time on the book is over", **io)
                    else:
                        before = float(rest["seen"])
                        status = await _look(trade, e["trader"], e["state"], e["settings"], e["log"])
                        odd = status == "MATCHED" and is_part(rest["seen"], rest["spent"], rest["order_shares"], rest["order_usd"])
                        if odd and not rest.get("odd"):
                            # the record calls the order matched while its amounts do not cover it. Whether a rest is still on
                            # the book cannot be told from that, so it is watched on as a rest, and cancelled at its time
                            rest["odd"] = True
                            e["log"](f"REST of order {oid}: its record says MATCHED with {float(rest['seen']):.2f} of {float(rest['order_shares']):.2f} "
                                     f"shares; it is watched on and cancelled at its time, so that nothing can be left on the book")
                        if _off_book(status) and not odd:
                            await _true_up(trade, rest, e["trader"], e["state"], e["settings"], e["log"])
                            _over(trade, rest, "filled in full" if status == "MATCHED" else f"Polymarket's record says {status}", e["log"])
                            await _tell(e.get("save"), e.get("sync"), e.get("broadcast"))
                        elif float(rest["seen"]) != before:
                            await _tell(e.get("save"), e.get("sync"), e.get("broadcast"))
                except Exception as ex:
                    e["log"](f"REST of order {oid}: {type(ex).__name__}: {ex}")
            if not _kept:
                break
            now = time.time()
            ahead = [float(e["trade"]["live_rest"]["until"]) - now for e in _kept.values() if isinstance(e["trade"].get("live_rest"), dict)]
            pause = max(0.05, min([float(KEEP_POLL_S)] + [a for a in ahead if a > 0]))
            try:
                await asyncio.wait_for(_wake.wait(), timeout=pause)
            except asyncio.TimeoutError:
                pass
            _wake.clear()
    finally:
        _task, _wake = None, None


def _start() -> None:
    """Starts the keeper if it is not running, or wakes it."""
    global _task
    if _task is None or _task.done():
        _task = asyncio.get_running_loop().create_task(_run())
    elif _wake is not None:
        _wake.set()


def keep(trade: Dict[str, Any], order_id: str, *, price: float, order_shares: float, order_usd: float, got_shares: float,
         got_usd: float, trader: Any, state: Dict[str, Any], settings: Any, log: Any, save: Any = None, sync: Any = None,
         broadcast: Any = None, otype: str = "GTD", target_usd: Optional[float] = None, answer_ts: Optional[float] = None,
         approx: bool = False) -> bool:
    """Takes over the rest of an order whose first part the caller has just booked. Call it from the bot's event loop.
    approx: the first part's cost is the order's own price for now (first_part() could not read it from the trade list)."""
    oid = str(order_id)
    since = float(answer_ts or time.time())
    end = float(trade.get("end_ts") or 0.0)
    ends = [t for t in ((since + float(KEEP_REST_S)) if float(KEEP_REST_S) > 0 else None,
                        (end - float(KEEP_END_MARGIN_S)) if end else None) if t is not None]
    until = min(ends) if ends else since + 300.0          # (no window known and no time set: five minutes, a GTD order's own life)
    trade["live_rest"] = {"order_id": oid, "price": float(price), "order_shares": float(order_shares), "order_usd": float(order_usd),
                          "first": float(got_shares), "seen": float(got_shares), "spent": float(got_usd), "since": since, "until": until,
                          "otype": str(otype), "target_usd": (float(target_usd) if target_usd else None), "approx": bool(approx), "done": False}
    _kept[oid] = {"trade": trade, "trader": trader, "state": state, "settings": settings, "log": log, "save": save, "sync": sync, "broadcast": broadcast}
    log(f"REST KEPT for {trade.get('market_slug')}: order {oid} got {float(got_shares):.2f} of {float(order_shares):.2f} shares on arrival; "
        f"the rest stays on the book at {float(price):.4f} for {max(0.0, until - time.time()):.0f}s more, looked at every {float(KEEP_POLL_S):g}s")
    _start()
    return True


async def on_pass(trade: Dict[str, Any], expired: bool, *, trader: Any, state: Dict[str, Any], settings: Any, log: Any,
                  save: Any = None, sync: Any = None, broadcast: Any = None) -> None:
    """main.py's pass over the open bets calls this, about once a second, for a bet whose record carries a rest that is
    not over. A rest the keeper does not know (the bot was restarted while it was on the book) is taken up again. And
    once the bet's window has ended the rest is ended here, before the bet is settled, whatever the keeper's clock says."""
    rest = trade.get("live_rest")
    if not isinstance(rest, dict) or rest.get("done"):
        return
    oid = str(rest.get("order_id") or "")
    if not oid:
        rest["done"], rest["ended"] = True, "no order on the record"
        return
    io = {"trader": trader, "state": state, "settings": settings, "log": log, "save": save, "sync": sync, "broadcast": broadcast}
    known = _kept.get(oid)
    if known is None or known.get("trade") is not trade:
        _kept[oid] = dict(io, trade=trade)
        if not expired:
            log(f"REST of order {oid} taken up again for {trade.get('market_slug')}: {float(rest.get('seen') or 0.0):.2f} of "
                f"{float(rest.get('order_shares') or 0.0):.2f} shares booked so far; on the book for "
                f"{max(0.0, float(rest.get('until') or 0.0) - time.time()):.0f}s more")
        _start()
    if expired:
        await end_rest(trade, why="its window ended", waits=(0.0,), **io)


async def end_all(why: str = "ended") -> int:
    """Ends every rest the keeper has, now: main.py calls it when trading is stopped (if KEEP_END_ON_STOP is on).
    Hands back how many are over."""
    over = 0
    for oid, e in list(_kept.items()):
        try:
            if await end_rest(e["trade"], why=why, **{k: e.get(k) for k in _IO}):
                over += 1
        except Exception as ex:
            e["log"](f"REST of order {oid}: {type(ex).__name__}: {ex}")
    return over


def reserved() -> float:
    """The dollars the kept rests can still spend. Polymarket holds that much of the balance back from a new order
    for as long as they are on the book. Nothing in the bot calls this; it is here for your own sizing."""
    total = 0.0
    for e in _kept.values():
        rest = e["trade"].get("live_rest")
        if isinstance(rest, dict) and not rest.get("done"):
            total += max(0.0, float(rest["order_usd"]) - float(rest["spent"]),
                         (float(rest["order_shares"]) - float(rest["seen"])) * float(rest["price"]))
    return total
