"""Unified simulated clock, event loop, SubLoop, greenlet Bridge, NetGuard, deterministic dice, and path delays."""
"""The simulated clock and the event loop that runs on it.

The bot's own code is not changed. It asks the time (time.time(), datetime.now(), time.monotonic()) and it waits
(asyncio.sleep, a message on a socket, an answer to an order). Here:
  - every "what time is it" gives the simulated time;
  - when nothing is ready to run, the bot is waiting for the next thing due: the next recorded message or the next
    timer. Every one of them is played, in order, at its own moment. How long that WAITING takes on the wall is
    run.speed: 1 is real time, 24 a day in an hour, 0 no time at all. Nothing the bot would see or do is left out at
    any speed: only the waiting is shorter;
  - the bot's own WORK is never shortened. think.mode says how it is counted: "fixed" (the clock stands still while
    the bot works and the work is then counted at a fixed cost, so the bot is exactly as fast on a crowded 64-core box
    as alone, and a run repeats bet for bet), "measured" (the real time it took here), or "real" (the clock runs with
    the real one while the bot works, as on a real machine). With think.mode "real" and run.speed 1 the simulated
    clock is the real clock, shifted to the recording: nothing is sped up and nothing is modelled about the bot's time;
  - work the bot hands to a thread (asyncio.to_thread, run_in_executor) runs on the loop as a greenlet: when it waits for
    the simulated exchange it is put aside and the clock moves on, as a real thread would wait.
"""
import asyncio
import os
import datetime as _dt
import selectors
import socket
import threading
import time as _time

import greenlet

try:
    import time_machine
except ImportError:                                   # pragma: no cover
    time_machine = None

REAL_TIME = _time.time


def wall_time():
    """The real time of day, also while a run has the process's clock on the simulated time (time-machine turns
    time.time itself, and every name that was taken from it earlier)."""
    hatch = getattr(time_machine, "escape_hatch", None) if time_machine is not None else None
    return hatch.time.time() if hatch is not None else _time.time()
REAL_PERF = _time.perf_counter
REAL_MONO = _time.monotonic
REAL_SLEEP = _time.sleep
REAL_MONO_NS = _time.monotonic_ns
REAL_PERF_NS = _time.perf_counter_ns
REAL_IDENT = threading.get_ident                     # (threads.py gives the bot's threads idents of their own)
INF = float("inf")


class SimEnd(Exception):
    pass


class BotHung(SystemExit):
    """(2.4) Raised by the simulator's watchdog inside a piece of the bot's work that did not come back in think.stuck_s REAL
    seconds: a bot that hangs. (A SystemExit, so that an `except Exception` of the bot's does not take it for an error of its
    own and carry on, and so that asyncio hands it up out of the loop.)"""


KIT_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
STD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(asyncio.__file__))) + os.sep


def task_is_bots(task):
    """Whether a task on the simulator's loop is the bot's own work: its coroutine is not one of the simulator's (the
    simulator's few coroutines that run the bot's code inside them are marked: task._sim_bot = True)."""
    mark = getattr(task, "_sim_bot", None)
    if mark is not None:
        return bool(mark)
    try:
        co = task.get_coro()
        code = getattr(co, "cr_code", None) or getattr(co, "gi_code", None) or getattr(co, "ag_code", None)
        return code is None or not code.co_filename.startswith(KIT_DIR)
    except Exception:
        return True


def leave_be(tasks):
    """(2.4) The tasks of a bot whose loop hung are left exactly as they are, without Python's complaints about them when
    the run is over: no "Task was destroyed but it is pending", and a coroutine that never began is closed (closing one
    that has not begun runs none of its code). -> the tasks that are NOT the bot's."""
    import inspect
    rest = []
    for t in tasks:
        if not task_is_bots(t):
            rest.append(t)
            continue
        try:
            t._log_destroy_pending = False
            co = t.get_coro()
            if inspect.iscoroutine(co) and inspect.getcoroutinestate(co) == inspect.CORO_CREATED:
                co.close()
        except Exception:
            pass
    return rest


def handle_for_bot(h):
    """Whether a thing due on the simulator's loop sets the bot to work: on its own loop (is_bots; a timer that wakes one of
    its tasks), or in one of its threads that the simulator runs (Bridge.run_sync marks the task: _sim_work)."""
    try:
        cb, args = h._callback, h._args
        if is_bots(cb):
            return True
        mine = lambda tk: isinstance(tk, asyncio.Task) and (getattr(tk, "_sim_work", False) or task_is_bots(tk))
        if mine(getattr(getattr(cb, "func", cb), "__self__", None)):
            return True
        if args and isinstance(args[0], asyncio.Future):          # asyncio.sleep: the timer sets a future a task waits on
            for c in (args[0]._callbacks or ()):
                f = c[0] if isinstance(c, tuple) else c
                if mine(getattr(f, "__self__", None)):
                    return True
        if mine(getattr(getattr(cb, "__self__", None), "_task", None)):       # asyncio.timeout, wait_for
            return True
        return str(getattr(cb, "__qualname__", "")).startswith("thread:")     # (a thread's own loop: its next timer)
    except Exception:
        return False


def is_bots(cb):
    """Whether a callback on the simulator's loop is the bot's own work on its loop: a step of one of its tasks, a function
    of its own. What stops when the bot's loop hangs; the simulator's own steps and the bot's threads go on."""
    try:
        cb = getattr(cb, "func", cb)                   # (functools.partial)
        own = getattr(cb, "__self__", None)
        if isinstance(own, asyncio.Task):
            return task_is_bots(own)
        if isinstance(own, asyncio.Future):            # (a future's set_result: it only wakes who waits on it)
            return False
        fn = getattr(cb, "__func__", cb)
        code = getattr(fn, "__code__", None)
        if code is None:                               # (built in: it only wakes who waits)
            return False
        f = code.co_filename
        return not (f.startswith(KIT_DIR) or f.startswith(STD_DIR))
    except Exception:
        return False


class NetworkBlocked(OSError):
    pass


class Clock:
    """Simulated UNIX time, in seconds."""

    def __init__(self, t0, running=False):
        self._now = float(t0)
        self.t0 = float(t0)
        self.running = bool(running)                   # True: it runs with the real clock by itself (think.mode "real")
        self.moved = 0.0                               # seconds it was moved forward by hand (running: the waiting not waited)
        self.same = True                               # think.clock_same: time.time() and the loop's clock are the same number
        self._same_ok = None
        self._coords = None
        self._traveller = None
        self.patched = False

    @property
    def now(self):
        """The simulated time. A running clock is asked, as the bot asks it: time.time()."""
        return _time.time() if (self.running and self.patched) else self._now

    @now.setter
    def now(self, t):
        self.set(t)

    def start(self):
        if time_machine is None:
            raise RuntimeError("the simulator needs the time-machine package: pip install time-machine")
        self._traveller = time_machine.travel(_dt.datetime.fromtimestamp(self._now, _dt.timezone.utc), tick=self.running)
        self._coords = self._traveller.start()
        clock = self
        _time.monotonic = lambda: clock.now
        _time.perf_counter = lambda: clock.now
        _time.monotonic_ns = lambda: int(clock.now * 1e9)
        _time.perf_counter_ns = lambda: int(clock.now * 1e9)
        self.patched = True

    def stop(self):
        if self.patched:
            self._now = self.now                       # where a running clock had got to
            _time.monotonic, _time.perf_counter = REAL_MONO, REAL_PERF
            _time.monotonic_ns, _time.perf_counter_ns = REAL_MONO_NS, REAL_PERF_NS
            self.patched = False
        if self._traveller is not None:
            try:
                self._traveller.stop()
            except Exception:
                pass
            self._traveller = None

    def set(self, t):
        """Forward to t (never back)."""
        if self.running and self.patched:
            now = _time.time()
            if t > now:
                self.moved += t - now
                self._coords.move_to(t, tick=True)
        elif t > self._now:
            self._now = t
            if self._coords is not None:
                self._move(t)

    def _move(self, t):
        """The bot's clock is put at t. With `same` (think.clock_same) to the last digit: time-machine keeps whole
        nanoseconds and takes a float destination times 1e9, which a UNIX time rounds to 256 of them, so that about one
        move in fifteen time.time() came out a quarter of a microsecond before or after the loop's own clock. A bot that
        sleeps to a deadline and then asks "is it time?" was told "not yet" there, which a real timer never does. The
        nanoseconds are worked out exactly here (whole seconds, and the fraction, which a float holds exactly)."""
        c = self._coords
        if self.same:
            sec = int(t)
            try:
                c._destination_timestamp_ns = sec * 1_000_000_000 + round((t - sec) * 1e9)
                if self._same_ok is None:              # the first move: is time.time() the clock now? (another time-machine: no)
                    self._same_ok = _time.time() == t
                if self._same_ok:
                    return
            except AttributeError:
                self._same_ok = False
            self.same = False
        c.move_to(t)

    def advance(self, dt):
        if dt > 0:
            self.set(self.now + dt)

    def hold(self):
        """A clock that runs with the real one stands still (a run that is paused). The other kind stands still anyway."""
        if self.running and self.patched:
            self._coords.move_to(_time.time(), tick=False)

    def release(self):
        """... and runs on from where it stood."""
        if self.running and self.patched:
            self._coords.move_to(_time.time(), tick=True)


class VirtualSelector(selectors.BaseSelector):
    """The event loop's selector. It never waits on the network: when the loop has nothing ready it asks the
    simulation what comes next and moves the clock there."""

    def __init__(self, sim):
        self.sim = sim
        self._keys = {}

    def register(self, fileobj, events, data=None):
        key = selectors.SelectorKey(fileobj, fileobj if isinstance(fileobj, int) else fileobj.fileno(), events, data)
        self._keys[key.fd] = key
        return key

    def unregister(self, fileobj):
        fd = fileobj if isinstance(fileobj, int) else fileobj.fileno()
        return self._keys.pop(fd, None)

    def modify(self, fileobj, events, data=None):
        self.unregister(fileobj)
        return self.register(fileobj, events, data)

    def get_map(self):
        return {k.fileobj: k for k in self._keys.values()}

    def get_key(self, fileobj):
        fd = fileobj if isinstance(fileobj, int) else fileobj.fileno()
        return self._keys[fd]

    def close(self):
        self._keys.clear()

    def select(self, timeout=None):
        sim = self.sim
        if getattr(sim, "_hang", None) is not None:    # (2.4) the piece of work that hung has come back to the loop some other way
            sim.hang_landed()                          # than by the watchdog's exception (it caught it, or waits in its clean-up)
        if timeout is not None and timeout <= 0:       # something is ready: the bot is working
            if getattr(sim, "real", False):            # a running clock moved on meanwhile: what arrived by now is handed
                sim.poll()                             # over between two pieces of work, as a real socket is read
                if sim._watch_on:
                    sim._turn_at = REAL_PERF()
            elif getattr(sim, "runaway_s", 0.0):       # (2.4) a loop that spins without waiting: think.runaway_s
                sim.runaway()
            elif getattr(sim, "_watch_on", False):     # (2.4) the loop has come round: the bot is not stuck (think.stuck_s)
                sim._turn_at = REAL_PERF()
            return []
        self.sim.idle(timeout)
        return []


def _coro_name(task):
    co = task.get_coro()
    return getattr(co, "__qualname__", None) or getattr(co, "__name__", None) or "task"


def timer_name(h):
    """Who a timer wakes: the task that waits on it (asyncio.sleep, a wait with a timeout: the name of the task's
    coroutine, as Python names it), else the callback's own name."""
    try:
        cb, args = h._callback, h._args
        if args and isinstance(args[0], asyncio.Future):          # asyncio.sleep: the timer sets a future a task waits on
            for c in (args[0]._callbacks or ()):
                f = c[0] if isinstance(c, tuple) else c
                tk = getattr(f, "__self__", None)
                if isinstance(tk, asyncio.Task):
                    return _coro_name(tk)
        own = getattr(cb, "__self__", None)
        tk = getattr(own, "_task", None)                          # asyncio.timeout, wait_for: the task it would cancel
        if isinstance(tk, asyncio.Task):
            return _coro_name(tk)
        cb = getattr(cb, "func", cb)                              # (functools.partial)
        return getattr(cb, "__qualname__", None) or type(cb).__name__
    except Exception:
        return "timer"


class SimLoop(asyncio.SelectorEventLoop):
    def __init__(self, sim):
        self.sim = sim
        super().__init__(selector=VirtualSelector(sim))
        self._clock_resolution = 2e-6                  # a UNIX time in a float is exact to about a quarter of a microsecond

    def next_timer(self):
        """When the earliest timer is due (INF: none)."""
        sched = self._scheduled
        return sched[0]._when if sched else INF

    def due_names(self, t):
        """(2.4) Who the timers due by t wake, as names (timer_name), sorted: think.task_us and the fit of the bot's work
        go by them. (The schedule is a heap: only what is due and its children are looked at.)"""
        sched, out, stack = self._scheduled, [], [0]
        n = len(sched)
        while stack:
            i = stack.pop()
            if i < n and sched[i]._when <= t:
                if not sched[i]._cancelled:
                    out.append(timer_name(sched[i]))
                stack.append(2 * i + 1)
                stack.append(2 * i + 2)
        out.sort()
        return out

    def time(self):
        return self.sim.clock.now

    def run_in_executor(self, executor, func, *args):
        return self.create_task(self.sim.run_sync(func, *args))

    def _make_self_pipe(self):
        self._ssock = self._csock = None

    def _close_self_pipe(self):
        self._ssock = self._csock = None

    def _write_to_self(self):
        pass                                           # (nothing waits on the loop's own pipe here: the selector is the simulation)

    def bot_due(self, t):
        """(2.4) Whether anything ready now, or due by t, sets the bot to work (handle_for_bot)."""
        for h in self._ready:
            if not h._cancelled and handle_for_bot(h):
                return True
        sched, stack = self._scheduled, [0]
        n = len(sched)
        while stack:
            i = stack.pop()
            if i < n and sched[i]._when <= t:
                if not sched[i]._cancelled and handle_for_bot(sched[i]):
                    return True
                stack.append(2 * i + 1)
                stack.append(2 * i + 2)
        return False

    # -- (2.4) every task that ends is shown to the simulator (sim.task_done: the bot's tasks that end on an error nobody
    # takes are written down), and so is asyncio's own report of such an error
    def create_task(self, coro, *, name=None, context=None):
        t = super().create_task(coro, name=name, context=context)
        done = getattr(self.sim, "task_done", None)
        if done is not None:
            t.add_done_callback(done)
        if self.frozen and task_is_bots(t):            # (a task one of the bot's threads hands to its hung loop: it never begins)
            self._left.append(t)
            leave_be([t])
        return t

    def call_exception_handler(self, context):
        try:
            if isinstance(context.get("exception"), BotHung):     # (the watchdog's own: written down as a hang, not an error)
                return None
            fut, un = context.get("future") or context.get("task"), getattr(self.sim, "task_untaken", None)
            if un is not None and fut is not None and "never retrieved" in str(context.get("message", "")):
                un(fut, context.get("exception"))
        except Exception:
            pass
        return super().call_exception_handler(context)

    # -- (2.4) the bot's own loop hung (think.stuck_s): nothing of the bot's runs on this loop any more. The simulator's own
    # steps go on (the exchange, the feeds, the world, the recorder), and so do the bot's threads.
    frozen = False
    _left = ()

    def freeze(self):
        self.frozen = True
        self._left = [t for t in asyncio.all_tasks(self) if task_is_bots(t)]     # (kept as they are, to the run's end; taken
        leave_be(self._left)                           # hold of first: a task may hang on nothing but the handle that wakes it)
        for h in list(self._ready) + list(self._scheduled):
            if not h._cancelled and is_bots(h._callback):
                h.cancel()

    def _call_soon(self, callback, args, context):
        h = super()._call_soon(callback, args, context)
        if self.frozen and is_bots(callback):
            h.cancel()
        return h

    def call_at(self, when, callback, *args, context=None):
        h = super().call_at(when, callback, *args, context=context)
        if self.frozen and is_bots(callback):
            h.cancel()
        return h

    def call_soon_threadsafe(self, callback, *args, context=None):
        """A hand-over to this loop from one of the bot's threads that the simulator runs (a thread with a loop of its own:
        SubLoop; thread work started with asyncio.to_thread): it costs the bot think.hop_us."""
        sim = self.sim
        if sim.bridge.in_sync_work():                  # (counted whatever it costs: think.hop_us, fixed mode)
            sim.pending_cost += getattr(sim, "hop_cost", 0.0)
            sim.hops += 1
        return super().call_soon_threadsafe(callback, *args, context=context)


class SubSelector(selectors.BaseSelector):
    """The selector of a second loop (SubLoop): when that loop has nothing ready it waits, in simulated time, on the
    simulator's own loop."""

    def __init__(self, loop):
        self.loop = loop
        self._keys = {}

    def register(self, fileobj, events, data=None):
        key = selectors.SelectorKey(fileobj, fileobj if isinstance(fileobj, int) else fileobj.fileno(), events, data)
        self._keys[key.fd] = key
        return key

    def unregister(self, fileobj):
        fd = fileobj if isinstance(fileobj, int) else fileobj.fileno()
        return self._keys.pop(fd, None)

    def modify(self, fileobj, events, data=None):
        self.unregister(fileobj)
        return self.register(fileobj, events, data)

    def get_map(self):
        return {k.fileobj: k for k in self._keys.values()}

    def close(self):
        self._keys.clear()

    def select(self, timeout=None):
        sim = self.loop.sim
        h = getattr(sim, "_hang", None)
        if h is not None and h.get("thread") is not None:        # (2.4) a callback of this thread's loop hung and came back by
            raise BotHung()                            # catching the watchdog's exception: the thread hung all the same
        cbs = self.loop._when_free
        if cbs:                                        # (2.4) what waited for this loop to come round (a socket library's own
            self.loop._when_free = []                  # timer that fell due while a callback of it was at work: net.py)
            for fn in cbs:
                fn()
        if timeout is not None and timeout <= 0:
            if getattr(sim, "_watch_on", False):       # (the thread's loop has come round: it is not stuck)
                sim._turn_at = REAL_PERF()
            return []
        self.loop._sleep(timeout)
        return []


class SubLoop(asyncio.SelectorEventLoop):
    """A second event loop of the bot's, in a thread of its own (2.4): what asyncio.new_event_loop() gives during a run.
    The bot's thread is run by the simulator on its own loop (as all the bot's thread work is: Bridge), and this loop
    runs inside it: its callbacks run one after another like any loop's; when it has nothing ready, the thread waits in
    simulated time until one of its timers is due or something wakes it (a message for one of its sockets, a
    call_soon_threadsafe from the main loop). Its clock is the simulated clock.
    What this is and is not: two threads of one Python program never run at the same instant (the interpreter's lock),
    so the work of both is counted one piece after another on the one simulated clock, as a real server does it. What
    is not modelled: Python handing the lock from one thread to the other in the MIDDLE of a piece of work that takes
    longer than its switch interval (5 ms); the bot's pieces are tenths of a millisecond."""

    def __init__(self, sim):
        self.sim = sim
        self._wake = None
        self._when_free = []
        self._g = None                                 # the thread (greenlet) it runs in
        super().__init__(selector=SubSelector(self))
        self._clock_resolution = 2e-6

    frozen = False                                     # (2.4) its thread hung (think.stuck_s): it never comes round again

    def at_work(self):
        """(2.4) Is a callback of this loop at work right now (the simulator's loop runs meanwhile: the callback waits in a
        blocking call)? Its timers wait until it comes round, as any loop's do."""
        return self._thread_id is not None and self._wake is None

    def when_free(self, fn):
        self._when_free.append(fn)

    def time(self):
        return self.sim.clock.now

    def _make_self_pipe(self):
        self._ssock = self._csock = None

    def _close_self_pipe(self):
        self._ssock = self._csock = None

    def run_in_executor(self, executor, func, *args):
        return self.create_task(self.sim.run_sync(func, *args))

    # -- waking
    def _wake_up(self):
        w = self._wake
        if w is not None and not w.done():
            w.set_result(None)

    def _write_to_self(self):
        self._wake_up()

    def _call_soon(self, callback, args, context):
        h = super()._call_soon(callback, args, context)
        self._wake_up()                                # (a future of this loop's set from outside it: a socket's message)
        return h

    def call_at(self, when, callback, *args, context=None):
        h = super().call_at(when, callback, *args, context=context)
        self._wake_up()                                # (a timer set from outside while it waits: the wait is worked out again)
        return h

    def _sleep(self, timeout):
        """Nothing ready: the thread waits on the simulator's loop until woken, or `timeout` simulated seconds."""
        sim = self.sim
        main = sim.loop
        fut = main.create_future()
        self._wake = fut

        async def wait():
            if timeout is None:
                await fut
                return
            def thread_timer():
                fut.done() or fut.set_result(None)
            sched = self._scheduled                        # (named for the task this loop's next timer wakes: think.task_us)
            thread_timer.__qualname__ = "thread:" + (timer_name(sched[0]) if sched else "loop")
            h = main.call_later(timeout, thread_timer)
            try:
                await fut
            finally:
                h.cancel()
        try:
            sim.bridge.wait(wait())
        finally:
            self._wake = None

    # -- running (the base class refuses to run while another loop runs in the same thread: here that is the design)
    def run_forever(self):
        self._check_closed()
        if self.is_running():
            raise RuntimeError("This event loop is already running")
        if not self.sim.bridge.in_sync_work():
            raise RuntimeError("a second event loop runs inside one of the bot's threads that the simulator runs: start the thread "
                               "with the loop among its arguments (threading.Thread(target=..., args=(loop,)))")
        from asyncio import events
        self._thread_id = REAL_IDENT()
        self._g = greenlet.getcurrent()
        try:                                           # (any bot: the thread model names the thread this loop runs in)
            import threading as _th
            name = _th.current_thread().name
            if name != "MainThread" and name not in self.sim.sim_threads:
                self.sim.sim_threads.append(name)
        except Exception:
            pass
        events._set_running_loop(self)
        try:
            while True:
                self._run_once()
                if self._stopping:
                    break
        finally:
            self._stopping = False
            self._thread_id = None
            events._set_running_loop(self.sim.loop)

    def run_until_complete(self, future):
        from asyncio import futures, tasks
        self._check_closed()
        new_task = not futures.isfuture(future)
        future = tasks.ensure_future(future, loop=self)
        if new_task:
            future._log_destroy_pending = False
        stop = lambda fut: self.stop()
        future.add_done_callback(stop)
        try:
            self.run_forever()
        except BaseException:
            if new_task and future.done() and not future.cancelled():
                future.exception()
            raise
        finally:
            future.remove_done_callback(stop)
        if not future.done():
            raise RuntimeError("Event loop stopped before Future completed.")
        return future.result()


class Bridge:
    """Work the bot does in threads, run on the loop instead. A blocking wait inside it (an order's answer, a read of
    the simulated exchange) hands an awaitable to the loop and carries on when it is done."""

    def __init__(self, sim):
        self.sim = sim
        self.main = None                               # the loop's own greenlet
        self.thread = REAL_IDENT()            # the thread the loop runs on
        self.keep_tb = False                           # (2.0, any bot) an error raised in a wait keeps the lines it came through
        self.hung_greenlets = []                       # (2.4) pieces of thread work that hung, kept as they are (think.stuck_s)

    async def run_sync(self, func, *args):
        if self.main is None:
            self.main = greenlet.getcurrent()
        sim = self.sim
        g = greenlet.greenlet(func, parent=self.main)
        try:
            asyncio.current_task()._sim_work = True    # (2.4: this task carries a piece of the bot's thread work)
        except Exception:
            pass

        def into(fn, *a):                              # (2.4) the watchdog of think.stuck_s is told whose work runs now
            sim._thread_work = func
            try:
                return fn(*a)
            finally:
                sim._thread_work = None
        res = None
        try:
            res = into(g.switch, *args)
            while not g.dead and getattr(sim, "_hang", None) is None:
                try:
                    val = await res
                except BotHung:                        # what hung ran on the loop itself (a coroutine this work handed over, as
                    self.hung_greenlets.append(g)      # asyncio.run(main()) does): the loop's own hang; this work is left where
                    raise                              # it waits
                except BaseException as e:             # the wait failed: raise it where the sync code waits
                    res = into(g.throw, type(e), e, e.__traceback__) if self.keep_tb else into(g.throw, e)
                else:
                    res = into(g.switch, val)
        except BotHung:
            h = getattr(sim, "_hang", None)
            if h is None or h.get("thread") is None:
                raise
        h = getattr(sim, "_hang", None)
        if h is not None and h.get("thread") is not None:
            # (2.4) this piece of the bot's thread work never came back: a thread that hangs. It is left where it is; who
            # waits for it waits for ever; the rest of the bot goes on
            self.hung_greenlets.append(g)
            for lp in getattr(sim, "sub_loops", ()):   # (a loop of its own that ran in it: none of its timers run any more)
                if getattr(lp, "_g", None) is g:
                    lp.frozen = True
            sim.hang_landed()
            await asyncio.get_running_loop().create_future()
        return res

    def _switch(self, awaitable):
        """Hands an awaitable to the simulator's loop and comes back with what it gave. While the loop works on it, the
        loop that is running is the simulator's own again (the thread may have been inside a loop of its own: SubLoop)."""
        from asyncio import events
        main = getattr(self.sim, "loop", None)
        cur = events._get_running_loop()
        if main is None or cur is main:
            return greenlet.getcurrent().parent.switch(awaitable)
        events._set_running_loop(main)
        try:
            return greenlet.getcurrent().parent.switch(awaitable)
        finally:
            events._set_running_loop(cur)

    def in_sync_work(self):
        cur = greenlet.getcurrent()
        return self.main is not None and cur is not self.main and cur.parent is not None

    def wait(self, awaitable):
        """Called from sync code: wait for an awaitable in simulated time."""
        if not self.in_sync_work():
            raise RuntimeError("a blocking wait on the simulator outside the bot's thread work (a real thread cannot reach the simulated "
                               "services: with sim_bot.py leave threads = \"sim\", as it comes)")
        gone = getattr(self.sim, "gone", None)         # (2.4: a piece of work that hung is being stopped: it waits for nothing)
        if gone is not None:
            gone()
        return self._switch(awaitable)

    def sleep(self, seconds):
        """time.sleep() for the bot: simulated."""
        if seconds is None or seconds <= 0:
            return
        speed = float(getattr(self.sim, "pace", None) or getattr(self.sim, "speed", 0.0) or 0.0)
        if REAL_IDENT() != self.thread:       # a real thread of the bot's (its log writer): it must not move the clock
            REAL_SLEEP(float(seconds) / speed if speed > 0 else min(float(seconds), 0.005))
            return
        if self.in_sync_work():
            self.wait(asyncio.sleep(seconds))
        else:                                          # on the loop itself: the loop stands still that long
            t = self.sim.clock.now + float(seconds)
            if speed > 0:
                REAL_SLEEP(float(seconds) / speed)
            self.sim.clock.set(t)


class ClockOnly:
    """The clock by itself: all that SimLoop needs when there is nothing to replay. Any asyncio program runs on it with
    its waiting skipped (sim_clock.py; run_on_clock below)."""

    def __init__(self, start):
        self.clock = Clock(start)
        self.bridge = Bridge(self)
        self.loop = None
        self.idles = 0
        self.speed = 0.0

    def run_sync(self, func, *args):
        return self.bridge.run_sync(func, *args)

    def idle(self, timeout):
        self.idles += 1
        t = self.loop.next_timer()
        if t == INF:
            if timeout is None:
                raise SimEnd("the program is waiting for something that can never come: no timer is set and nothing is replayed")
            t = self.clock.now + timeout
        self.clock.set(t)


def run_on_clock(main, start=None):
    """Runs the coroutine function main() on a simulated clock that starts at `start` (UNIX seconds; the real time now
    when left out). time.time(), datetime.now(), time.monotonic(), asyncio.sleep and time.sleep all follow it.
    Returns (what main returned, simulated seconds that passed)."""
    sim = ClockOnly(REAL_TIME() if start is None else start)
    loop = sim.loop = SimLoop(sim)
    real_sleep = _time.sleep
    sim.clock.start()
    _time.sleep = sim.bridge.sleep
    asyncio.set_event_loop(loop)
    try:
        t0 = sim.clock.now
        out = loop.run_until_complete(main())
        return out, sim.clock.now - t0
    finally:
        _time.sleep = real_sleep
        sim.clock.stop()
        loop.close()
        asyncio.set_event_loop(None)


class NetGuard:
    """No network at all: any attempt to connect anywhere, this machine included, stops with an error and is written
    down, and so is every name lookup. Proxy settings in the environment are set aside for the run, so no library
    slips out through a local proxy. (Sockets inside one process, which asyncio itself uses, are not connections.)"""
    PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "ws_proxy", "wss_proxy")

    def __init__(self, sim):
        self.sim = sim
        self.tries = []
        self._orig = None
        self._env = {}

    def start(self):
        import os
        guard = self
        self._env = {k: os.environ.pop(k) for k in list(os.environ) if k.lower() in self.PROXY_VARS}
        self._orig = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
        o_connect, o_connect_ex, o_create, o_gai = self._orig

        def inside(sock):
            return sock.family == getattr(socket, "AF_UNIX", -1)

        def connect(self, addr):
            if inside(self):
                return o_connect(self, addr)
            guard.tries.append(str(addr))
            raise NetworkBlocked(f"the simulator makes no network connections (tried {addr})")

        def connect_ex(self, addr):
            if inside(self):
                return o_connect_ex(self, addr)
            guard.tries.append(str(addr))
            return 111

        def create_connection(address, *a, **k):
            guard.tries.append(str(address))
            raise NetworkBlocked(f"the simulator makes no network connections (tried {address})")

        def getaddrinfo(host, *a, **k):
            if host is None or str(host).startswith("127.") or host in ("localhost", "::1", b"localhost"):
                return o_gai(host, *a, **k)                # looking this machine up sends nothing anywhere
            guard.tries.append(f"lookup {host}")
            raise socket.gaierror(f"the simulator looks up no names (tried {host})")

        socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
        socket.create_connection, socket.getaddrinfo = create_connection, getaddrinfo

    def stop(self):
        import os
        if self._orig:
            socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = self._orig
            self._orig = None
        os.environ.update(self._env)
        self._env = {}


def parse_time(text):
    """'2026-05-01', '2026-05-01T12:00:00', '...Z', or a UNIX time: seconds, UTC."""
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip()
    if not s:
        raise ValueError("a time is missing")
    try:
        return float(s)
    except ValueError:
        pass
    s = s.replace("Z", "+00:00").replace(" ", "T")
    d = _dt.datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=_dt.timezone.utc)
    return d.timestamp()


def iso(ts, ms=False):
    d = _dt.datetime.fromtimestamp(ts, _dt.timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S") + (".%03d" % (d.microsecond // 1000) if ms else "") + "Z"


def day_of(ts):
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d")


# ============================================================================== dice
"""(2.4) Dice that do not hang on the order they are thrown in: a number from 0 to 1 for a key.

The simulator's feeds draw each message's extra delay (feeds.jitter_ms) here, by the message's own time stamp, the run's
seed and a number for the stream. The sweep's layout draws the same numbers for the same messages (features.py), so a
sweep hears a jittered feed exactly as the simulator's bot does. (Up to 2.3 the simulator threw them one after another
from one generator: nothing else could know which throw a message got.)"""
import numpy as np

_M64 = (1 << 64) - 1
BINANCE_TRADES = 77                                    # the stream's own number (salt)


def uniform(keys, seed, salt=0):
    """keys: whole numbers (an array, e.g. time stamps in microseconds) -> for each a number in [0, 1), the same for the
    same key, seed and salt wherever and whenever it is asked. (splitmix64's last step over key + a constant.)"""
    k = np.atleast_1d(np.asarray(keys)).astype(np.int64).astype(np.uint64)
    add = np.uint64((int(seed) * 0x9E3779B97F4A7C15 + (int(salt) + 1) * 0xD1B54A32D192ED03) & _M64)
    with np.errstate(over="ignore"):
        x = k + add
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


# ============================================================================== paths
"""Each connection its own path (2.4).

A recording has one arrival time per message. A bot that keeps two connections to one feed gets two copies of every
message, each over a path of its own, and takes the earlier one; which path is ahead changes over time. Here a
connection's path is: a fixed part (its address is further away, feeds.address_ms; it is the bot's second connection to
that feed, feeds.connection_ms; it goes through a proxy) plus a part that WANDERS between 0 and feeds.path_spread_ms: a
new level is drawn every feeds.path_wander_s and the delay moves in a straight line from one level to the next.

Why it wanders and is not drawn afresh for every message: (a) that is what a path does (a queue fills and drains; two
packets a millisecond apart see nearly the same delay); (b) the wander is never faster than time itself (the kit refuses
a spread of more than half the wander's step), so a connection's messages can never overtake one another and nothing has
to be held back to keep them in order; (c) the delay is then a function of the moment alone, so anything that knows the
run's seed and which connections were open can work out when the bot got any message without replaying the feed: the
sweep's layout does exactly that (features.py), which is how a replay stays exact to the millisecond under it.

    Path(seed, "book", 2, lag=0.0025, spread=0.003, wander=1.0).extra(t)     seconds this connection adds at moment t
    first(paths, t)                                                          the earliest copy among open connections
"""
import math
import random
import zlib

import numpy as np


def addr_tag(url):
    """A short stable tag for a socket's address (lower case, without what follows a "?"): eight hex digits. A path is
    known by its feed, this tag and how many connections to that address came before it, so which of two ADDRESSES the bot
    happens to reach first changes no path. (A tag, and never the address itself, is what a run's sockets.csv holds.)"""
    return "%08x" % (zlib.crc32(str(url).lower().split("?")[0].encode("utf-8")) & 0xFFFFFFFF)


def knot(seed, name, n, k):
    """The level (0..1) of connection n of feed `name` at the k-th step of its wander. n: "<address tag>.<which
    connection to that address, counted from the run's start>" (a plain number up to the first builds of 2.4)."""
    return random.Random(f"{seed}:path:{name}:{n}:{k}").random()


class Path:
    def __init__(self, seed, name, n, lag=0.0, spread=0.0, wander=1.0):
        self.seed, self.name, self.n = seed, str(name), str(n)
        self.lag, self.spread = max(0.0, float(lag or 0.0)), max(0.0, float(spread or 0.0))
        self.wander = max(float(wander or 1.0), 2.0 * self.spread, 1e-3)       # never faster than time itself
        self._k = {}

    @property
    def plain(self):
        """Does this path add nothing at all (the message is handed over at its recorded arrival)?"""
        return self.lag <= 0 and self.spread <= 0

    def _knot(self, k):
        v = self._k.get(k)
        if v is None:
            if len(self._k) > 4096:
                self._k.clear()
            v = self._k[k] = knot(self.seed, self.name, self.n, k)
        return v

    def extra(self, t):
        """Seconds this connection adds to a message whose recorded arrival is t."""
        if self.spread <= 0:
            return self.lag
        x = t / self.wander
        k = math.floor(x)
        a, b = self._knot(k), self._knot(k + 1)
        return self.lag + self.spread * (a + (b - a) * (x - k))

    def extra_many(self, t):
        """The same for an array of moments."""
        t = np.asarray(t, dtype=np.float64)
        if self.spread <= 0 or not len(t):
            return np.full(len(t), self.lag)
        x = t / self.wander
        k = np.floor(x).astype(np.int64)
        lo, hi = int(k.min()), int(k.max()) + 1
        lev = np.array([knot(self.seed, self.name, self.n, j) for j in range(lo, hi + 1)], dtype=np.float64)
        a, b = lev[k - lo], lev[k - lo + 1]
        return self.lag + self.spread * (a + (b - a) * (x - k))


def first(paths, t):
    """paths: [(Path, open_from, open_to), ...] of one feed. -> for each moment of `t` (an array of recorded arrivals):
    when the earliest copy reaches the bot over a connection that is open then (inf where none is)."""
    t = np.asarray(t, dtype=np.float64)
    out = np.full(len(t), np.inf)
    for p, a, b in paths:
        at = t + p.extra_many(t)
        ok = (t >= a) & (at < b)                       # sent while it was open, and still open when it arrives
        out = np.where(ok & (at < out), at, out)
    return out
