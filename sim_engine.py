"""Unified GTD-main simulator engine and config-loader inspector (direct in-process, zero subprocess wrappers)."""
"""What the bot's own loader makes of a config. The bot's code is the judge: nothing here knows a range.

A sweep's setting names values of the bot's config.json. The bot does not take every value: its loader checks each block
of the config with that block's own rules, and a block with one value it refuses is thrown away whole (the bot then runs
that block as its code has it, which is not always as the block's defaults read: a refused "copy_fak" block gives FOK and
5 tries). A sweep that used the value as asked would simulate a bot that cannot exist.

So the sweep asks the bot. This module
  1. makes a scratch copy of the bot's code (no config, no state, no keys: sim.copy_bot), with the kits a setting needs;
  2. writes the config.json a simulator run would hand the bot for a setting (sim.build_config: secrets blanked);
  3. runs the bot's own loader on it in a process of its own: bot/config.py load_settings(), every "<module>.merged(
     settings.<BLOCK>)" the bot's code calls when it uses a block, and every module that keeps settings of its own
     (a CFG dict or _S["cfg"], read by its load() or _load());
  4. gives back the VIEW: every setting the loaded bot holds, as a flat {leaf: value}, and what the loader printed.

From views it works out, with no table written by hand:
  landings(paths)    where in the loaded bot each config path lands (found by loading with the path changed and looking
                     at what moved), so a view can be read back as "the value of path X is ...";
  effective(sets)    for a setting: the value the bot would run for every path, which of them are not as asked, and the
                     loader's own words about it;
  consts(names)      the constants of the bot's code (module.NAME) as the code has them.

    python sim_botview.py --bot /path/to/bot                       the bot as its own config loads
    python sim_botview.py --bot ... --set copy_fak.rest_s=900      what the loader makes of that
    python sim_botview.py --bot ... --ranges                       every setting of the sweep: the values the loader takes

Nothing of the bot runs but its loader. The scratch copy holds no key (the simulator's rule) and the view leaves out
every name that looks like a key, a password or an address."""
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

SECRET_WORDS = {"key", "keys", "secret", "password", "passphrase", "hash", "token", "address", "funder", "mnemonic", "seed", "auth",
                "username", "user", "signature", "chat", "chatid", "uid", "userid", "account", "accountid", "wallet", "proxy", "subscribers"}
MAX_TEXT = 200                                         # a text longer than this is not a setting


def _secret(name):
    """A name that says key, password, token, address or who someone is. Whole words only ("AUTHORITATIVE_SETTLE_WAIT_S"
    is a setting; "AUTH_USERNAME" is not for a view)."""
    return any(w in SECRET_WORDS for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w)


def flatten(obj, pre="", out=None):
    """{"a": {"b": 1}, "c": [2, {"d": 3}]} -> {"a.b": 1, "c.#": 2 (the length), "c.0": 2, "c.1.d": 3}; names that look like
    secrets and long texts are left out."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            if _secret(k):
                continue
            flatten(obj[k], f"{pre}.{k}" if pre else str(k), out)
    elif isinstance(obj, (list, tuple)):
        out[f"{pre}.#"] = len(obj)
        for i, v in enumerate(obj):
            flatten(v, f"{pre}.{i}", out)
    elif isinstance(obj, bool) or obj is None:
        out[pre] = obj
    elif isinstance(obj, (int, float)):
        out[pre] = obj if not (isinstance(obj, float) and not math.isfinite(obj)) else str(obj)
    elif isinstance(obj, str):                         # a text: a word of a setting. Never an address on the web or a long id
        if len(obj) <= MAX_TEXT and "://" not in obj and "@" not in obj and not re.search(r"[0-9a-fA-F]{24,}", obj) \
                and not (obj.startswith("0x") and len(obj) >= 10):
            out[pre] = obj
    return out


# ------------------------------------------------------------------------------------------ the child (runs in the copy)
USE_CALL = re.compile(r"\b([A-Za-z_][A-Za-z_0-9]*)\.merged\(\s*\(?\s*(?:getattr\(\s*settings\s*,\s*[\"']([A-Z_0-9]+)[\"']|settings\.([A-Z_0-9]+))")
OWN_CFG = re.compile(r"(?m)^(CFG\b|_S\b[^\n]*[\"']cfg[\"'])")


def discover(root):
    """What the bot's code says about how it reads its settings: {"use": [[module, BLOCK]], "own": [module, ...]}.
    use: "<module>.merged(settings.<BLOCK>" calls (the block as the code uses it); own: modules of bot/ that keep
    settings themselves (a module-level CFG, or _S with a "cfg")."""
    use, own = [], []
    files = [os.path.join(root, "main.py")] + sorted(os.path.join(root, "bot", f) for f in os.listdir(os.path.join(root, "bot")) if f.endswith(".py"))
    for path in files:
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for m in USE_CALL.finditer(text):
            pair = [m.group(1).lstrip("_"), m.group(2) or m.group(3)]
            if pair not in use:
                use.append(pair)
        name = os.path.basename(path)[:-3]
        if path != files[0] and name not in ("config", "__init__") and OWN_CFG.search(text) and re.search(r"(?m)^DEFAULTS\b", text):
            own.append(name)
    return {"use": use, "own": own}


def _module_names(root):
    return {f[:-3] for f in os.listdir(os.path.join(root, "bot")) if f.endswith(".py")}


def list_place(dotted):
    """"main.CONFIRM_WAITS_S[1]" -> ("main.CONFIRM_WAITS_S", 1): a place in a list the bot's code holds; any other name ->
    (the name, None)."""
    s = str(dotted)
    if s.endswith("]") and "[" in s:
        whole, _, i = s[:-1].rpartition("[")
        if i.isdigit():
            return whole, int(i)
    return s, None


def _is_list(v):
    return isinstance(v, (tuple, list)) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)


def _load_view(root, found, consts):
    """In a process that has not imported the bot: import its loader, load, and read everything back. -> the view dict."""
    import importlib
    import io
    import contextlib
    said = io.StringIO()
    view, notes, failed = {}, {}, {}
    os.chdir(root)
    sys.path.insert(0, root)
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        cfgmod = importlib.import_module("bot.config")
        st = getattr(cfgmod, "settings", None)
        if st is None and hasattr(cfgmod, "load_settings"):
            st = cfgmod.load_settings()
        dump = None
        for way in ("model_dump", "dict"):
            if hasattr(st, way):
                try:
                    dump = getattr(st, way)()
                    break
                except Exception:
                    pass
        if dump is None:
            dump = {k: v for k, v in vars(st).items() if not k.startswith("_")} if st is not None else {}
        for k in dir(st) if st is not None else ():       # blocks the loader hangs on the object beside its declared fields
            if k.isupper() and k not in dump:
                try:
                    dump[k] = getattr(st, k)
                except Exception:
                    pass
        flatten(dump, "S", view)
        try:                                           # (2.4) has it a Polygon node to connect to? a switch: the address stays out
            view["S.CHAIN_SOCKET"] = bool(dump.get("POLYGON_WSS_URL") or dump.get("POLYGON_WSS_URLS"))
        except Exception:
            pass
        mods = _module_names(root)
        for mod, block in found["use"]:                # the block as the bot's code uses it: <module>.merged(settings.<BLOCK>)
            if mod not in mods:
                continue
            try:
                m = importlib.import_module("bot." + mod)
                flatten(m.merged(getattr(st, block, None)), f"USE.{block}", view)
            except Exception as e:
                failed[f"{mod}.merged({block})"] = f"{type(e).__name__}: {e}"[:200]
        for mod in found["own"]:                       # modules that keep their own settings: read as the bot's loop reads them
            try:
                m = importlib.import_module("bot." + mod)
                for name, args in (("load", ()), ("_load", (True,))):
                    f = getattr(m, name, None)
                    if callable(f):
                        try:
                            f(*args)
                            break
                        except TypeError:
                            continue
                box = getattr(m, "CFG", None)
                st_ = getattr(m, "_S", None)
                if not isinstance(box, dict) and isinstance(st_, dict):
                    box = st_.get("cfg")
                if isinstance(box, dict):
                    flatten(box, f"OWN.{mod}", view)
                said_ = st_.get("notes") if isinstance(st_, dict) else None
                if said_:
                    notes[mod] = [str(x)[:300] for x in list(said_)[:40]]
            except Exception as e:
                failed[mod] = f"{type(e).__name__}: {e}"[:200]
    out = {"view": view, "said": [ln for ln in said.getvalue().splitlines() if ln.strip()][:80], "notes": notes, "not_loaded": failed}
    if consts:
        got = {}
        for dotted in consts:
            mod_name, _, name = dotted.rpartition(".")
            try:
                m = importlib.import_module(mod_name)
                v = getattr(m, name)
                got[dotted] = v if isinstance(v, (bool, int, float, str)) else None
            except Exception:
                got[dotted] = None
        out["consts"] = got
    return out


def loaded_view(root, modules=None, said=None):
    """The view of a bot that is ALREADY loaded in this process (the simulator's run): nothing is loaded or called but the
    bot's own merged() readers; modules it has not imported are not imported. -> {"view", "found", "not_read"}"""
    modules = sys.modules if modules is None else modules
    found = discover(root)
    view, failed = {}, {}
    cfgmod = modules.get("bot.config")
    st = getattr(cfgmod, "settings", None) if cfgmod is not None else None
    if st is not None:
        dump = None
        for way in ("model_dump", "dict"):
            if hasattr(st, way):
                try:
                    dump = getattr(st, way)()
                    break
                except Exception:
                    pass
        if dump is None:
            dump = {k: v for k, v in vars(st).items() if not k.startswith("_")}
        for k in dir(st):
            if k.isupper() and k not in dump:
                try:
                    dump[k] = getattr(st, k)
                except Exception:
                    pass
        flatten(dump, "S", view)
    for mod, block in found["use"]:
        m = modules.get("bot." + mod)
        if m is None or not callable(getattr(m, "merged", None)):
            continue
        try:
            flatten(m.merged(getattr(st, block, None)), f"USE.{block}", view)
        except Exception as e:
            failed[f"{mod}.merged({block})"] = f"{type(e).__name__}: {e}"[:200]
    notes = {}
    for mod in found["own"]:
        m = modules.get("bot." + mod)
        if m is None:
            continue
        box = getattr(m, "CFG", None)
        st_ = getattr(m, "_S", None)
        if not isinstance(box, dict) and isinstance(st_, dict):
            box = st_.get("cfg")
        if isinstance(box, dict):
            flatten(box, f"OWN.{mod}", view)
        said_ = st_.get("notes") if isinstance(st_, dict) else None
        if said_:
            notes[mod] = [str(x)[:300] for x in list(said_)[:40]]
    return {"view": view, "found": found, "notes": notes, "not_read": failed}


def masked(line):
    """A line the bot printed, safe to keep: long hex strings and addresses on the web are cut."""
    line = re.sub(r"0x[0-9a-fA-F]{6,}", "0x…", str(line))
    line = re.sub(r"[0-9a-fA-F]{24,}", "…", line)
    line = re.sub(r"\b[a-z]+://\S+", "(an address)", line)
    return line[:300]


def const_names(tf):
    """{rule: "module.NAME"} (empty when integrated standalone without GPU sweep rules)."""
    return {}


def live_consts(names, modules=None, root=None):
    """{dotted: value} of constants in the loaded bot's modules (as they stand after the run's bot.consts were set); a
    number written inside a call (code_parts) is read from the code the run loaded (root: the run's own copy)."""
    modules = sys.modules if modules is None else modules
    out = {}
    names = list(names)
    for dotted in names:
        whole, place = list_place(dotted)
        mod, _, name = whole.rpartition(".")
        m = modules.get(mod)
        v = getattr(m, name, None) if m is not None else None
        if place is not None:                          # (2.4) a place in a list of numbers the code holds
            if _is_list(v):
                out[dotted] = float(v[place]) if place < len(v) else -1.0
        elif isinstance(v, (bool, int, float)):
            out[dotted] = v
    if root:
        out.update(read_consts(root, [d for d in names if d not in out and is_code(root, d)]))
    return out


def _child(root):
    """Lines of JSON on stdin ({"config": {...}, "consts": [...]}), a line of JSON back for each. Every request is loaded
    in a fork of this process, which has the libraries the loader needs but has never imported the bot: each load is
    the bot's loader starting from nothing, as when the bot starts."""
    for lib in ("pydantic", "pydantic_settings", "json", "orjson", "aiohttp"):
        try:
            __import__(lib)
        except Exception:
            pass
    found = discover(root)
    sys.stdout.write(json.dumps({"ready": True, "found": found}) + "\n")
    sys.stdout.flush()
    path = os.path.join(root, "config.json")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("config") is None:
            if os.path.exists(path):
                os.remove(path)
        else:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(req["config"], f)
        if hasattr(os, "fork"):
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r)
                try:
                    out = _load_view(root, found, req.get("consts") or [])
                except BaseException as e:               # the loader itself fell over: that is an answer too
                    out = {"error": f"{type(e).__name__}: {e}"[:400]}
                try:
                    with os.fdopen(w, "w") as f:
                        json.dump(out, f, default=str)
                finally:
                    os._exit(0)
            os.close(w)
            with os.fdopen(r) as f:
                text = f.read()
            os.waitpid(pid, 0)
        else:
            # Windows fallback: run one fresh isolated interpreter per load (no os.fork)
            payload = json.dumps({"found": found, "consts": req.get("consts") or []})
            cp = subprocess.run(
                [sys.executable, "-I", os.path.abspath(__file__), "--child-once", root],
                input=payload, text=True, capture_output=True, encoding="utf-8", errors="replace"
            )
            text = (cp.stdout or "").strip().splitlines()[-1] if (cp.stdout or "").strip() else ""
            if not text:
                err = (cp.stderr or "")[-400:]
                text = json.dumps({"error": f"loader helper failed: {err}"})
        sys.stdout.write((text or json.dumps({"error": "the loader's process gave nothing back"})) + "\n")
        sys.stdout.flush()


# ------------------------------------------------------------------------------------------------------ the parent's side
class ProbeError(Exception):
    pass


def fingerprint(bot_dir, kits=()):
    """A short name for this bot's code (every .py of it) and the kits put in."""
    h = hashlib.sha256()
    if os.path.isfile(os.path.join(bot_dir, "strategy_main.py")):
        for f in sorted(os.listdir(bot_dir)):
            if f == "strategy_main.py" or (f.startswith("bot_") and f.endswith(".py")):
                h.update(f.encode())
                with open(os.path.join(bot_dir, f), "rb") as fh:
                    h.update(fh.read())
    else:
        for root, dirs, files in os.walk(bot_dir):
            dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "logs", "venv", ".git", "node_modules") and not d.startswith("."))
            for f in sorted(files):
                if f.endswith(".py"):
                    h.update(os.path.relpath(os.path.join(root, f), bot_dir).encode())
                    with open(os.path.join(root, f), "rb") as fh:
                        h.update(fh.read())
    h.update(json.dumps(sorted(kits)).encode())
    return h.hexdigest()[:16]


class Probe:
    """The bot's loader, asked. One scratch copy of the bot (with these kits) and one helper process.

        p = Probe("/path/to/bot", kits=("daystop",))
        got = p.view({"copy_fak.rest_s": 900})        -> {"view": {...}, "said": [...], "notes": {...}, "not_loaded": {...}}
        p.close()
    """

    def __init__(self, bot_dir, kits=(), config=None, tf=15, work=None, python=None, sim_sets=None, settings_files=None):
        import sim_settings as S
        import sim_engine as SIM
        K = None
        self.bot_dir = os.path.abspath(bot_dir)
        self.kits = tuple(kits or ())
        self.tf = int(tf)
        self.own_work = work is None
        self.work = tempfile.mkdtemp(prefix="botview_") if work is None else work
        self.root = os.path.join(self.work, "bot_" + "_".join(("plain",) + self.kits))
        if os.path.isdir(self.root):
            shutil.rmtree(self.root)
        os.makedirs(self.root)
        SIM.copy_bot(self.bot_dir, self.root)
        sets = list(sim_sets or []) + [f"run.bot={json.dumps(self.bot_dir)}", f"bot.timeframe={self.tf}"]
        if config:
            sets.append(f"run.config={json.dumps(os.path.abspath(config))}")
        if self.kits:
            sets.append("kits.use=" + json.dumps(list(self.kits)))
        self.cfg = S.load(list(settings_files or []), sets)
        self.kit_record = []
        if self.kits:
            raise ProbeError("External kits are not bundled in standalone POB.")
        self._S, self._SIM = S, SIM
        self.proc = subprocess.Popen([python or sys.executable, "-I", os.path.abspath(__file__), "--child", self.root],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        first = self.proc.stdout.readline()
        try:
            self.found = json.loads(first)["found"]
        except Exception:
            err = self.proc.stderr.read()[-800:] if self.proc.poll() is not None else ""
            raise ProbeError(f"the loader's helper did not start in {self.root}: {first.strip() or err}")
        self.asked = 0
        self._memo = {}

    def config_for(self, sets=None):
        """The config.json a simulator run would hand the bot for these bot.set values (secrets blanked, as every run)."""
        cfg = json.loads(json.dumps(self.cfg, default=str))
        cfg["bot"]["set"] = dict(cfg["bot"].get("set") or {}, **(sets or {}))
        return self._SIM.build_config(cfg, self.bot_dir)

    def ask(self, config, consts=None):
        self.proc.stdin.write(json.dumps({"config": config, "consts": list(consts or [])}, default=str) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise ProbeError("the loader's helper stopped: " + (self.proc.stderr.read()[-800:] if self.proc.poll() is not None else ""))
        self.asked += 1
        return json.loads(line)

    def view(self, sets=None, consts=None):
        key = json.dumps([sorted((sets or {}).items(), key=lambda kv: kv[0]), sorted(consts or [])], sort_keys=True, default=str)
        if key not in self._memo:
            self._memo[key] = self.ask(self.config_for(sets), consts)
        return self._memo[key]

    def bare(self, sets=None):
        """The loader on a config.json that holds these values and nothing else ({}: the bot as its code has it)."""
        key = "bare:" + json.dumps(sorted((sets or {}).items(), key=lambda kv: kv[0]), sort_keys=True, default=str)
        if key not in self._memo:
            conf = {}
            for dotted, v in (sets or {}).items():
                self._S.set_dotted(conf, dotted, v)
            self._memo[key] = self.ask(conf)
        return self._memo[key]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        if self.own_work:
            shutil.rmtree(self.work, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------------------- where each config path lands in the bot
def same(a, b):
    """A value of the view against a value as config.json would have it."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a is None and b is None


def _rank(leaf):
    """Which leaf a path is read from when it lands in several: the block as the code uses it, then a module's own
    settings, then the settings object."""
    return (0 if leaf.startswith("USE.") else 1 if leaf.startswith("OWN.") else 2, len(leaf), leaf)


def moved(v0, v1):
    return {k: v1.get(k) for k in set(v0) | set(v1) if not (k in v0 and k in v1 and (v0[k] == v1[k] or same(v0[k], v1[k])))}


def tries_for(default, whole=False, words=None, switch=False):
    """Values to try a config path with until the loader takes one (a path's own range is the bot's to know)."""
    if switch:
        return [True, False]
    if words:
        return list(words)
    d = float(default if default is not None else 0.0)
    if whole:
        c = [d + 1, d - 1, d + 2, 1, 2, 3, 10, 0]
        return list(dict.fromkeys(int(round(x)) for x in c if x >= 0))
    c = [d * 1.1, d * 0.9, d * 1.5, d * 0.5, d + 1.0, d + 0.01, 1.0, 0.5, 2.0, 5.0, 0.1, 10.0, 0.01, 30.0, 0.0] if d else \
        [1.0, 0.5, 2.0, 5.0, 0.1, 10.0, 0.01, 30.0, 100.0]
    return list(dict.fromkeys(round(x, 10) for x in c))


def read_consts(bot_dir, dotted_names):
    """Constants of the bot's code (module.NAME = a number or a switch) as the code has them, read from the source
    without running it: {dotted: value}; a name the code does not have is left out."""
    out, trees = {}, {}
    for dotted in dotted_names:
        whole, place = list_place(dotted)
        mod, _, name = whole.rpartition(".")
        if os.path.isfile(os.path.join(bot_dir, "strategy_main.py")):
            if mod == "main":
                path = os.path.join(bot_dir, "strategy_main.py")
            elif mod.startswith("bot."):
                path = os.path.join(bot_dir, "bot_" + mod[4:] + ".py")
            else:
                path = os.path.join(bot_dir, *mod.split(".")) + ".py"
        else:
            path = os.path.join(bot_dir, *mod.split(".")) + ".py"
        if path not in trees:
            try:
                trees[path] = ast.parse(open(path, encoding="utf-8", errors="replace").read())
            except (OSError, SyntaxError):
                trees[path] = None
        tree = trees[path]
        for node in (tree.body if tree is not None else ()):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else []
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                try:
                    v = ast.literal_eval(node.value)
                except Exception:
                    try:                               # a simple sum or product of numbers (5 * 60)
                        v = eval(compile(ast.Expression(node.value), "<const>", "eval"), {"__builtins__": {}}, {})
                    except Exception:
                        continue
                if place is not None:                  # (2.4) a place in a list of numbers: past its end counts as "none" (-1)
                    if _is_list(v):
                        out[dotted] = float(v[place]) if place < len(v) else -1.0
                elif isinstance(v, (bool, int, float)):
                    out[dotted] = v
        if dotted not in out:                          # a number written inside a call (module.function.call.keyword)
            cp = code_parts(dotted)
            path = os.path.join(bot_dir, *cp[0].split(".")) + ".py" if cp else None
            if path and path not in trees:
                try:
                    trees[path] = ast.parse(open(path, "rb").read())
                except (OSError, SyntaxError):
                    trees[path] = None
            if path and trees[path] is not None:
                vals = {v.value for v in _code_nodes(trees[path], *cp[1:])}
                if len(vals) == 1:
                    out[dotted] = vals.pop()
    return out


def code_consts(bot_dir):
    """(2.4) Every constant written at the top of the bot's own files (main.py, bot/*.py) under a name in capitals that holds
    a number, a switch or a list of numbers: {"module.NAME": value}, read from the source without running it. Names that
    look like a key or an address, and texts, are left out."""
    out = {}
    if os.path.isfile(os.path.join(bot_dir, "strategy_main.py")):
        files = [("main", os.path.join(bot_dir, "strategy_main.py"))]
        files += [
            ("bot." + f[4:-3], os.path.join(bot_dir, f))
            for f in sorted(os.listdir(bot_dir))
            if f.startswith("bot_") and f.endswith(".py")
        ]
    else:
        files = [("main", os.path.join(bot_dir, "main.py"))]
        bdir = os.path.join(bot_dir, "bot")
        if os.path.isdir(bdir):
            files += [("bot." + f[:-3], os.path.join(bdir, f)) for f in sorted(os.listdir(bdir)) if f.endswith(".py") and f != "__init__.py"]
    for mod, path in files:
        try:
            tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else []
            for t in targets:
                if not (isinstance(t, ast.Name) and t.id.isupper()) or _secret(t.id):
                    continue
                try:
                    v = ast.literal_eval(node.value)
                except Exception:
                    try:
                        v = eval(compile(ast.Expression(node.value), "<const>", "eval"), {"__builtins__": {}}, {})
                    except Exception:
                        continue
                if isinstance(v, (bool, int, float)):
                    out[f"{mod}.{t.id}"] = v
                elif _is_list(v) and v:
                    out[f"{mod}.{t.id}"] = [float(x) for x in v]
    return out


def ported_consts():
    """(2.4) The same table for the bot the sweep's lanes were ported from (17 Dec 2026): tog_sim/bot_1217_consts.json."""
    try:
        return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot_1217_consts.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# (2.4) Constants of the bot's code that are no setting of the sweep and whose value changes nothing a simulator run does:
# {"module.NAME": (kind, why)}. Any other constant that differs from the 17 Dec bot's is "lane": the lanes hold that bot's
# number, and the sweep says NOT FOLLOWED for yours.
OTHER_CONSTS = {
    "bot.copy_fak.LOOKUP_ASKS_ORDER_RECORD": ("same", "its lines run only for a fill-and-kill order that Polymarket ACCEPTED without saying what it "
                                              "bought; every accepted order in your logs was answered with its result, and the simulator answers "
                                              "so (latency.answer_first is for orders that rest)"),
    "bot.copy_fak.LOOKUP_WAITS_S": ("same", "the same lines: the waits before the trade list is read for such an order"),
    "bot.clob_trader.V2_REDEEM_WALLET_BALANCE": ("same", "a switch of the bot's real order client (bot/clob_trader.py), which the simulator stands "
                                                 "in for (tog_sim/trader.py): a redeem there pays what the wallet holds"),
    "bot.clob_trader.V2_APPROVE_AUTO_REDEEMER": ("same", "the same: the real order client's approval of Polymarket's AutoRedeemer; the simulator's "
                                                 "own switch for who redeems is exchange.auto_redeem"),
    "bot.clob_trader.V2_REDEEM_SAFETY_UNITS": ("same", "the same: the real order client's safety margin on a redeem"),
    "bot.clob_trader.FILLS_ERROR_LOG_EVERY_S": ("log", "how often a trade list that cannot be read writes a log line"),
    "bot.clob_trader.RUST_CLOB_VERSION": ("log", "the version of the bot's Rust sender"),
}


def code_others(bot_dir, tf):
    """(2.4) The constants of THIS bot's code that are no setting of the sweep and do not hold the value the lanes were
    ported with: [{"path", "bot", "lanes", "kind", "what"}] as Judge.others gives the config's (kind "lane": NOT FOLLOWED;
    "same", "log": nothing a run does changes). -> (that list, [constants this bot has that the ported bot had not])."""
    table = ported_consts()
    if not table:
        return [], []
    have = code_consts(bot_dir)
    ruled = set()
    for dotted in const_names(tf).values():
        ruled.add(list_place(dotted)[0])
    for other_tf in (5, 15):
        for dotted in const_names(other_tf).values():
            ruled.add(list_place(dotted)[0])
    out = []
    for dotted, was in sorted(table.items()):
        if dotted in ruled or dotted not in have:
            continue
        now = have[dotted]
        if now == was or (isinstance(now, (int, float)) and isinstance(was, (int, float)) and not isinstance(now, bool) and not isinstance(was, bool)
                          and abs(float(now) - float(was)) <= 1e-12 * max(1.0, abs(float(was)))):
            continue
        kind, what = OTHER_CONSTS.get(dotted, ("lane", "a number written in the bot's code; the sweep's lanes hold it as the bot of 17 Dec 2026 "
                                                       "has it"))
        out.append({"path": dotted, "bot": now, "lanes": was, "kind": kind, "what": what})
    return out, sorted(k for k in have if k not in table)


def code_parts(dotted):
    """A number written inside a call in the bot's code has a name too: module.function.call.keyword, e.g.
    bot.copy_fak.live_copy.get_summary.max_age_s for the 1.5 of get_summary(token_id, max_age_s=1.5) inside live_copy.
    When the function has several such calls, #n picks the n-th as written (without it they must all hold one value,
    and all are rewritten together). -> (module, function, call, keyword, n or 0), or None when the name is not of
    that shape."""
    name, _, nth = str(dotted).partition("#")
    parts = name.split(".")
    if len(parts) < 4 or not all(p.isidentifier() for p in parts):
        return None
    try:
        n = int(nth) if nth else 0
    except ValueError:
        return None
    return ".".join(parts[:-3]), parts[-3], parts[-2], parts[-1], n


def is_code(bot_dir, dotted):
    """Is this name a number written inside a call (and not a constant of a module)?"""
    mod = str(dotted).partition("#")[0].rpartition(".")[0]
    parts = code_parts(dotted)
    if parts is None or os.path.isfile(os.path.join(bot_dir, *mod.split(".")) + ".py"):
        return False
    # (2.3) "bot.config.settings.RSI_PERIOD" is a number an object of bot/config.py holds, not a call inside a function of
    # a module "bot": the module the call form names must be a file of the bot's
    return os.path.isfile(os.path.join(bot_dir, *str(parts[0]).split(".")) + ".py")


def _code_nodes(tree, func, call, kw, n=0):
    """The numbers of <call>(..., <kw>=<a number>) inside the functions named <func>, in the order they are written."""
    seen, out = set(), []
    for fn in ast.walk(tree):
        if not (isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name == func):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if (f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None) != call:
                continue
            for k in node.keywords:
                v = k.value
                if (k.arg == kw and isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) and not isinstance(v.value, bool)
                        and (v.lineno, v.col_offset) not in seen):
                    seen.add((v.lineno, v.col_offset))
                    out.append(v)
    out.sort(key=lambda v: (v.lineno, v.col_offset))
    if n:
        return [out[n - 1]] if 0 < n <= len(out) else []
    return out


def write_code(bot_dir, numbers):
    """Rewrites numbers written inside calls, in a COPY of the bot's code (the simulator does it in a run's own folder,
    before the bot is imported; the bot's own folder is never written to). numbers: {name: value}, names as in
    code_parts. -> {name: [the number it was, the number it is now, how many places]}. A name that finds no place, or
    a file that no longer compiles, raises ValueError and nothing of that file is changed."""
    done, by_file = {}, {}
    for dotted, value in (numbers or {}).items():
        cp = code_parts(dotted)
        if cp is None:
            raise ValueError(f"'{dotted}' is not written as module.function.call.keyword")
        by_file.setdefault(os.path.join(bot_dir, *cp[0].split(".")) + ".py", []).append((dotted, cp, value))
    for path, items in by_file.items():
        try:
            raw = open(path, "rb").read()
            tree = ast.parse(raw)
        except (OSError, SyntaxError) as e:
            raise ValueError(f"'{items[0][0]}': {os.path.basename(path)} is not there or is not Python ({type(e).__name__})")
        lines, spots = raw.split(b"\n"), {}
        for dotted, cp, value in items:
            nodes = _code_nodes(tree, *cp[1:])
            if not nodes:
                raise ValueError(f"'{dotted}': the bot's code has no {cp[2]}(..., {cp[3]}=a number) inside {cp[1]}()"
                                 + (f", or fewer than {cp[4]} of them" if cp[4] else ""))
            was = sorted({v.value for v in nodes})
            for v in nodes:
                if v.lineno != v.end_lineno:
                    raise ValueError(f"'{dotted}': the number is written over more than one line")
                new = int(float(value)) if isinstance(v.value, int) and float(value) == int(float(value)) else float(value)
                spots[(v.lineno, v.col_offset, v.end_col_offset)] = repr(new).encode()
            done[dotted] = [was[0] if len(was) == 1 else was, float(value), len(nodes)]
        for (ln, c0, c1), text in sorted(spots.items(), reverse=True):
            lines[ln - 1] = lines[ln - 1][:c0] + text + lines[ln - 1][c1:]
        new_raw = b"\n".join(lines)
        try:
            ast.parse(new_raw)
        except SyntaxError as e:
            raise ValueError(f"'{items[0][0]}': {os.path.basename(path)} would no longer be Python after the change ({e})")
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(new_raw)
        os.replace(tmp, path)
    return done


# ------------------------------------------------------------------------------------------- the judge: settings of a sweep
BOTVIEW_VERSION = 4
SPECIAL_TRIES = {"ds_day_start_h": ["06:30", "12:00"], "ds_utc_offset_h": ["-05:00", "+02:00"], "ds_zone": ["America/New_York", "Europe/London"]}


# Options of the bot that are NOT settings of the sweep yet: {config path: (the value the sweep's two lanes were built and
# checked with, values to try the path with, kind, what it is)}. kind "lane": the lanes follow that one value only: a bot
# that holds another is followed by the referee (the bot's own code), not by the sweep, and the sweep says so. "layout": the
# sweep takes it as an option of its own, named in the text. "log": it changes lines in the bot's log and nothing else.
# An option leaves this table the day a lane follows it (it becomes a rule in rules.py).
OTHER_PATHS = {
    "ev.use_clob_ws_book": (False, [True, False], "same", "the bot's switch \"Use Live CLOB WebSocket Book\": as the 17 Dec bot's code runs, "
                            "its pass takes the socket's best ask whenever the socket has that market's book and asks /price only where it has "
                            "none (a market's opening), on or off, whatever its log says of 1-second REST polling. The switch is read in one "
                            "place, where the socket subscribes (bot/ws_data.py): on, a change of markets is sent as subscribe / unsubscribe "
                            "frames for the difference; off, the whole list is sent again. The simulator answers both with a book for each "
                            "token new to the connection, and a run with it on is the run with it off, order for order (gpu_check.py)"),
    "copy_fak.gtd_cancel_on_error": (True, [False, True], "same", "the GTD copy cancels its resting order when the copy itself falls over on an "
                                     "error nothing caught (bot/gtd_cap.py live_copy's last except). In a run nothing reaches that line: a "
                                     "read of Polymarket that fails is answered with nothing, as the bot's own client answers it, and the "
                                     "copy goes on (the lanes: a read that failed). The switch changes no run"),
    "copy_fak.gtd_keep_fills": (True, [False, True], "log", "the GTD copy keeps a list of its fills in the trade's record (live_fills): a record, "
                                "nothing reads it to decide"),
    "live.exit_max_retries": (5, [4, 6, 3], "dead", "how many times a live sell is tried: the 17 Dec bot keeps the number, and its sell (one resting "
                              "order at the paper exit price) never reads it"),
    "live.allow_partial_fill": (False, [True, False], "dead", "the order type of a market buy that names none (FAK or FOK): the 17 Dec bot sends "
                                "every buy as a limit order with its type named, and never calls that function"),
    "longshot.engine_own_slot": (True, [False, True], "dead", "an engine long shot's own slot beside the regular bet: the 17 Dec bot takes that rule "
                                 "from longshot.only_without_regular_trade (a sweep setting) and never reads this one"),
    "longshot.maker.require_open_pos": (True, [False, True], "dead", "the maker bidding only beside an open regular bet: the 17 Dec bot checks the value "
                                        "when the config loads and never reads it again"),
    "price_stream.enabled": (True, [False, True], "layout", "Polymarket's price stream switched off whole: the bot's price is the live-data "
                             "socket's, its strike its own, windows booked on its own two prices, the long shots' chance from Binance "
                             "(the layout's ps_prices=0 and the settings ps_settle, ls_chance_stream off)"),
    "price_stream.prices": (True, [False, True], "layout", "the bot takes its live settlement price and its strike from the price stream: "
                            "the layout's ps_prices"),
    "price_stream.pick_tolerance_s": (2.0, [3.0, 1.0], "layout", "how far a price's stamp may be past a window's edge to count as its average: "
                                      "the layout's ps_tol_s"),
    "inputs.binance_both": (True, [False, True], "layout", "two connections to each Binance stream, the first copy of each message taken: the "
                            "layout's two_binance. It changes a run when a connection has a path of its own ([feeds] address_ms, "
                            "connection_ms, path_spread_ms) and through the copies' cost (think.copy_us)"),
    "inputs.book_both": (True, [False, True], "layout", "two connections to Polymarket's book feed, the book that is further on read: the "
                         "layout's two_books; the same"),
    "inputs.book_light": (True, [False, True], "work", "the book feed's lighter handling of a message: it changes how long the bot's own code "
                          "takes per book message and nothing it is sent; a run shows it under think.mode = \"measured\", or with [think] "
                          "numbers measured for it (sim_calibrate.py --think)"),
    "inputs.book_thread": (False, [True, False], "work", "the book feed read in a thread and event loop of its own. The simulator runs that "
                           "thread on the simulated clock (clock.py SubLoop): the bot is sent and decides from the same messages, and "
                           "each burst of book messages costs one hand-over to the main loop (think.hop_us); summary.json's "
                           "clock.threads_with_a_loop_of_their_own counts them"),
    "inputs.top_of_book": (True, [False, True], "layout", "the book socket asks for Polymarket's custom features: a best_bid_ask message "
                           "when the top of a book changes (one more message for the bot to work through: think.top_us, wake_us's "
                           "book_top; what it decides from is the same book either way), and the feed's new_market and "
                           "market_resolved messages, which wake it like any book message: the layout's top_feed"),
    "price_fix.first_ask.enabled": (False, [True, False], "lane", "Price Fix: the live copy's first order priced from the real ask"),
    "price_fix.retry_ask.enabled": (False, [True, False], "lane", "Price Fix: the live copy's retries ask Polymarket for the ask, not the bid"),
    "price_fix.fast_ask.enabled": (False, [True, False], "lane", "Price Fix: an ask kept fresh over REST while the feed has none"),
    "price_fix.long_shots.enabled": (False, [True, False], "lane", "Price Fix acting on long shots too"),
    "price_fix.ask_from": ("both", ["sell", "buy", "book", "both"], "lane", "Price Fix: how the ask is asked of Polymarket's REST service"),
    "trading.poll_interval_ms": (1000, [900, 1100], "layout", "how often the bot's pass runs: the sweep's --feature loop_every_s"),
    "ev.book_wake_enabled": (False, [True, False], "layout", "a change of the book wakes the entry check all window long: the sweep's --book-wake"),
    "auto_withdraw_enabled": (False, [True, False], "dead", "the bot's own withdrawal: the 17 Dec bot shows the switch on its dashboard and in a status "
                              "line and reads nothing else from it (its balance alert goes by telegram.enabled and the trigger; the person "
                              "at the wallet is the sweep's wd_ settings)"),
    "price_fix.source_log.enabled": (False, [True, False], "log", "Price Fix: PRICE SOURCE lines"),
    "price_fix.feed_log.enabled": (False, [True, False], "log", "Price Fix: FEED lines"),
    "entry_quote.log": (False, [True, False], "log", "the entry quote kit's lines"),
    "entry_quote.split": (False, [True, False], "log", "ANSWER SPLIT lines"),
    "entry_quote.link": (False, [True, False], "log", "ORDER LINK lines"),
    "entry_quote.timing": (False, [True, False], "log", "the entry timing lines"),
    "inputs.delay_log": (False, [True, False], "log", "the inputs kit's delay lines"),
}


# (2.3) Options of the bot that are options of the sweep's LAYOUT (features.py DEFAULT_OPTS): {config path: (the layout's
# option, the bot's value -> the option's value)}. A sweep given --bot takes them from the bot (gpu_sweep.py), a replay
# from the run's own record (layout_of_run); an option given by hand (--feature name=value, --book-wake) wins and is said.
LAYOUT_OF = {
    "trading.poll_interval_ms": ("loop_every_s", lambda v: max(0.05, float(v) / 1000.0)),
    "ev.book_wake_enabled": ("wake_book", lambda v: bool(v)),
    "price_stream.prices": ("ps_prices", lambda v: 1.0 if v else 0.0),
    "price_stream.pick_tolerance_s": ("ps_tol_s", lambda v: float(v) if v else 2.0),
    "inputs.binance_both": ("two_binance", lambda v: bool(v)),     # (2.4) the bot's connections: they matter to the layout when a
    "inputs.book_both": ("two_books", lambda v: bool(v)),          # connection has a path of its own (tog_sim/paths.py)
    "inputs.top_of_book": ("top_feed", lambda v: bool(v)),         # (2.4) its book socket asks for the custom features
}


LAYOUT_ATTRS = {"S.RSI_PERIOD": ("rsi_period", float),        # (the settings object's own numbers that the config does not carry)
                "S.INPUTS.binance_first": ("binance_first", str)}
CHAIN_LEAF = "S.CHAIN_SOCKET"                                 # (2.4) a switch the child works out: has the bot a Polygon node to
                                                              # connect to (never the address itself) -> the layout's chain_socket


def layout_opts(get, view=None):
    """{layout option: value} as the bot behind get(path) holds them (rules.from_bot's get). A path the bot does not read,
    or reads and holds no value for, is left out: the layout's own value stands. view: the loaded bot's flat view, for
    the options that are numbers of its code and not of its config (LAYOUT_ATTRS)."""
    R = None
    out = {}
    for leaf, (opt, conv) in LAYOUT_ATTRS.items():
        v = (view or {}).get(leaf)
        if isinstance(v, (int, float, str)) and not isinstance(v, bool) and isinstance(v, str) == (conv is str):
            out[opt] = conv(v)
    if isinstance((view or {}).get(CHAIN_LEAF), bool):
        out["chain_socket"] = bool(view[CHAIN_LEAF])
    for path, (opt, conv) in LAYOUT_OF.items():
        try:
            v = get(path)
        except KeyError:
            continue
        if v is R.ABSENT or v is None:
            continue
        try:
            out[opt] = conv(v)
        except (TypeError, ValueError):
            continue
    try:
        on = get("price_stream.enabled")               # the stream switched off whole: none of its uses is on (bot/polybolt.py use)
        if on is not R.ABSENT and on is not None and not on:
            out["ps_prices"] = 0.0
    except KeyError:
        pass
    # (2.4) the stretch of a window in which a message of a book wakes the bot's entry check (main.py _on_book_update): its
    # long-shot look window, longshot.look_s or the whole window with enter_anytime, while any of the three long shots is
    # on; none at all with all three off. The layout keeps the books' messages of that stretch and a second more
    try:
        ls = lambda path, dflt: (lambda x: dflt if (x is R.ABSENT or x is None) else x)(get(path))
        any_on = bool(ls("longshot.sniper_enabled", True)) or bool(ls("longshot.maker_enabled", True)) \
            or (bool(ls("longshot.engine_enabled", True)) and str(ls("longshot.strategy_mode", "") or "").strip().lower() in ("aggressive", "longshot_2", "2", "mini", "mini_test"))
        if not any_on:
            out["book_wake_last_s"] = 0.0
        elif bool(ls("longshot.enter_anytime", False)):
            out["book_wake_last_s"] = 9000.0
        else:
            out["book_wake_last_s"] = float(ls("longshot.look_s", 60.0)) + 1.0
    except (KeyError, TypeError, ValueError):
        pass
    # (2.4) the sizing kit's live order by the book, and its resting bid first: the exact lane hands the kit the bot's own
    # book as deep as the kit reads it, so the layout keeps that many of the lowest asks as received (no more than the data has)
    vw = view or {}
    if (isinstance(vw.get("OWN.sizing.liq"), str) and vw.get("OWN.sizing.liq") != "off") or vw.get("OWN.sizing.maker") is True:
        try:
            out["maker_levels"] = int(max(5.0, min(100.0, float(vw.get("OWN.sizing.liq_levels") or 50))))
        except (TypeError, ValueError):
            out["maker_levels"] = 50
    return out


def layout_of_run(folder, tf, judge=None):
    """The layout options a simulator run's own bot held (its bot_view.json), for a replay of that run: {option: value};
    {} when the run kept no view."""
    p = os.path.join(folder, "bot_view.json")
    if not os.path.exists(p):
        return {}
    rec = json.load(open(p, encoding="utf-8"))
    if "end" not in rec:
        return {}
    if judge is not None:
        lands = judge.lands(kits_of_run(folder))
    else:
        j = Judge(folder, tf)
        try:
            lands = j.lands(())
        finally:
            j.close()
    out = layout_opts(getter(rec["end"], lands), rec["end"])
    if "chain_socket" not in out and _had_chain(folder):
        out["chain_socket"] = True
    return out


def _had_chain(folder):
    """(2.4) Did this run's bot have a socket to a Polygon node: its chainlink.csv holds what the node sent on it. (The
    view a run keeps leaves every address out, and with chainlink.socket = "on" the address is one the simulator made up.)"""
    p = os.path.join(folder, "chainlink.csv")
    try:
        with open(p, encoding="utf-8") as fh:
            fh.readline()
            return bool(fh.readline().strip())
    except OSError:
        return False


# (2.3) The other values the loaded bot holds (sim_botview.py --not-reached lists them all), by the name its view has them
# under: (kind, what). "frame": decided by how the run or the sweep is started, not by a setting. "sim": the simulator's
# stand-in takes that part's place. "chain": the bot's connection to the chain (see SIM.md: the chain's price stream).
# "block": a block's own value that the sweep's settings name item by item. "layout", "log", "dead", "lane": as above.
OTHER_LEAVES = {
    "S.CANDLE_WINDOW_MINUTES": ("frame", "the timeframe: the sweep's --timeframe, the simulator's bot.timeframe"),
    "S.SYMBOL": ("frame", "the coin: the simulator's bot.symbol; the data must be that coin's"),
    "S.MODE": ("frame", "paper or hybrid (live copies sent): the simulator's bot.live; in a sweep the Book is the paper side and the wallet the live side"),
    "S.PAPER_BALANCE_USD": ("frame", "the paper balance the bot starts with: the sweep's start_usd, the simulator's bot.paper_balance"),
    "S.TELEGRAM_ENABLED": ("frame", "Telegram: the simulator's bot.telegram (its messages go to telegram.txt)"),
    "S.POLYMARKET_SERIES_ID": ("frame", "the series of markets the bot follows: a run serves the series of the data's own markets"),
    "S.POLYMARKET_SERIES_SLUG": ("frame", "the same series, by name"),
    "S.POLYMARKET_SLUG": ("frame", "one market pinned by name instead of the series: empty in a run"),
    "S.POLYMARKET_AUTO_SELECT_LATEST": ("frame", "the bot picks the series' current market itself: on in a run"),
    "S.POLYMARKET_UP_LABEL": ("frame", "the name of the UP outcome in Polymarket's market data: the simulator's markets carry the same names"),
    "S.POLYMARKET_DOWN_LABEL": ("frame", "the same for DOWN"),
    "S.ORDER_SIGNER": ("sim", "which signer signs an order (auto, python, rust): the simulator's stand-in order client takes the signer's place, "
                       "and the time between the bot's decision and its order leaving is think.order_us"),
    "S.POLYGON_RPC_URL": ("chain", "the chain's address for reads over HTTP: answered from the same feed as the socket ([chainlink] http)"),
    "S.POLYGON_RPC_URLS.#": ("chain", "more of them"),
    "S.POLYGON_WSS_URL": ("chain", "the chain's socket address: with one set the bot keeps a Chainlink price from the chain as its third source of "
                          "the settlement price and is woken by it every 5 seconds. Since 2.4 the simulator answers that socket: a run's "
                          "config gets a made-up address where yours has one ([chainlink] socket; your address is never kept), and the "
                          "sweep's layout follows through its chain_socket"),
    "S.CHAIN_SOCKET": ("layout", "has the bot a Polygon node to connect to (a switch the view works out; the address is not in it): the "
                       "layout's chain_socket"),
    "S.POLYGON_WSS_URLS.#": ("chain", "more of them"),
    "S.CHAINLINK_BTC_USD_AGGREGATOR": ("chain", "the chain contract the bot reads the Chainlink price from when its coin is in none of its own list "
                                       "(bot/config.py CHAINLINK_AGGREGATORS has BTC, ETH, SOL, XRP, DOGE, BNB)"),
    "S.RSI_PERIOD": ("layout", "the RSI's period, a number in the bot's code (bot/config.py) that config.json does not carry: the layout's "
                     "rsi_period follows it; for a run with another, bot.consts {\"bot.config.settings.RSI_PERIOD\" = 10}"),
    "S.WITHDRAW_AMOUNT": ("dead", "how much the bot's own withdrawal would take: shown on the dashboard and in a status line; the 17 Dec bot "
                          "withdraws nothing itself (the person at the wallet is the sweep's wd_ settings)"),
    "S.WITHDRAW_AUTO_RESUME": ("dead", "trading again after the bot's own withdrawal: read in one test that also needs the bot's withdrawal to be "
                               "cooling down, a state the 17 Dec bot never enters (it only ever sets \"idle\")"),
    "S.WITHDRAW_RESUME_AFTER": ("dead", "when to trade again after the bot's own withdrawal: loaded and read nowhere"),
    "S.ENTRY_QUOTE.link_summary_min": ("log", "how often ORDER LINK's summary line is written"),
    "S.ENTRY_QUOTE.split_summary_min": ("log", "how often ANSWER SPLIT's summary line is written"),
    "S.ENTRY_QUOTE.watch_s": ("log", "how long the entry quote log watches the book after a bet"),
    "S.INPUTS.summary_min": ("log", "how often the FEED DELAY summary line is written"),
    "S.INPUTS.binance_first": ("layout", "which of Binance's two addresses a stream uses while only one is used (inputs.binance_both off): the "
                               "layout's binance_first; the simulator serves both alike unless feeds.address_ms says one is further away"),
    "OWN.price_fix.feed_log.summary_s": ("log", "how often Price Fix's FEED summary line is written"),
    "OWN.price_fix.source_log.summary_s": ("log", "how often Price Fix's PRICE SOURCE summary line is written"),
    "OWN.balance_limits.watch": ("block", "the figure a limit watches when it names none of its own: the sweep names each limit's own (bl_..._watch)"),
    "OWN.balance_limits.hold_s": ("block", "the same for a limit's hold (bl_..._hold_s)"),
    "OWN.balance_limits.rearm_usd": ("block", "the same for a limit's re-arm amount (bl_..._rearm_usd)"),
    "OWN.balance_limits.upper.#": ("block", "how many upper limits the bot holds: each is the sweep's bl_up<N>_ settings"),
    "OWN.balance_limits.lower.#": ("block", "how many lower limits: bl_dn<N>_ settings"),
}


# (2.3) Options the bot loads from its config and then never uses. Each claim is CHECKED against the bot under test, in its own
# code: every line that holds the name must be one of the lines that only keep it (its default, its check when the config
# loads, the dashboard's save and show, a status text). One other line and the option is not dead for that bot.
DEAD = {
    "S.WITHDRAW_AMOUNT": {"name": "WITHDRAW_AMOUNT", "keeps": (r'"amount"\s*:\s*settings\.WITHDRAW_AMOUNT', r'withdraw \$\{settings\.WITHDRAW_AMOUNT',
                                                               r'settings\.WITHDRAW_AMOUNT\s*=[^=]')},
    "S.WITHDRAW_AUTO_RESUME": {"name": "WITHDRAW_AUTO_RESUME",
                               "keeps": (r"auto_resume=\{'on' if settings\.WITHDRAW_AUTO_RESUME", r'settings\.WITHDRAW_AUTO_RESUME\s*=[^=]',
                                         r'state\["withdraw_state"\] == "cooldown" and not settings\.WITHDRAW_AUTO_RESUME'),
                               # ... and that one test can never hold: the state it needs is never set
                               "never": ("withdraw_state", r'\["withdraw_state"\]\s*=[^=]|"withdraw_state"\s*:',
                                         (r'\["withdraw_state"\]\s*=\s*"idle"', r'"withdraw_state"\s*:\s*"idle"',
                                          r'"withdraw_state"\s*:\s*state\["withdraw_state"\]'))},
    "S.WITHDRAW_RESUME_AFTER": {"name": "WITHDRAW_RESUME_AFTER", "keeps": (r'settings\.WITHDRAW_RESUME_AFTER\s*=[^=]',)},
    "live.exit_max_retries": {"name": "EXIT_MAX_RETRIES", "keeps": (r'"exit_max_retries"\s*:\s*settings\.EXIT_MAX_RETRIES', r'settings\.EXIT_MAX_RETRIES\s*=[^=]')},
    "live.allow_partial_fill": {"name": "CLOB_ALLOW_PARTIAL_FILL",
                                "keeps": (r'"allow_partial_fill"\s*:\s*settings\.CLOB_ALLOW_PARTIAL_FILL', r'settings\.CLOB_ALLOW_PARTIAL_FILL\s*=[^=]',
                                          r'\["allow_partial_fill"\]\s*=\s*settings\.CLOB_ALLOW_PARTIAL_FILL',
                                          r'getattr\(settings, "CLOB_ALLOW_PARTIAL_FILL"'),       # ... inside the two functions below
                                "only_in": {"place_market_buy": (r"\bplace_market_buy\b", ("bot/clob_trader.py",)),
                                            "_market_order": (r"(?<![A-Za-z0-9_])_market_order\(", ("bot/clob_trader.py",))}},
    "auto_withdraw_enabled": {"name": "AUTO_WITHDRAW_ENABLED",
                              "keeps": (r'"enabled"\s*:\s*settings\.AUTO_WITHDRAW_ENABLED', r'settings\.AUTO_WITHDRAW_ENABLED\s*=[^=]',
                                        r'^\s*if settings\.AUTO_WITHDRAW_ENABLED else "off"\)')},      # (a status line's text)
    "longshot.engine_own_slot": {"name": "engine_own_slot", "keeps": (r'"engine_own_slot"\s*:\s*(True|False)', r'\("engine_own_slot",',
                                                                     r'slot\s*=\s*"own slot" if cfg\.get\("engine_own_slot"')},
    "longshot.maker.require_open_pos": {"name": "require_open_pos",
                                        "keeps": (r'"require_open_pos"\s*:\s*(True|False)', r'if "require_open_pos" in mk', r'v = mk\["require_open_pos"\]',
                                                  r'mk\["require_open_pos"\] = bool\(v\)', r'errs\.append\("maker\.require_open_pos')},
}


def _code_lines(bot_dir, needle):
    """Every line of the bot's own Python that holds `needle`, comments left out: [(file, line number, the line)]. The
    loader itself (bot/config.py) is not looked at: it is where every option is read."""
    out = []
    for root, dirs, files in os.walk(bot_dir):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "logs", "venv", ".venv", "node_modules", "target") and not d.startswith("."))
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(root, f), bot_dir).replace(os.sep, "/")
            if rel == "bot/config.py":
                continue
            try:
                with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                    for n, line in enumerate(fh, 1):
                        if needle in line and not line.lstrip().startswith("#"):
                            out.append((rel, n, line.rstrip("\n")))
            except OSError:
                pass
    return out


def dead_proof(bot_dir, path):
    """Is this option dead in THIS bot's code? -> (True, []) or (False, ["file:line: the line", ...]) with the lines that
    use it. An option DEAD has no entry for is not dead."""
    spec = DEAD.get(path)
    if spec is None:
        return False, ["no proof is kept for this option"]
    keeps = [re.compile(x) for x in spec["keeps"]]
    uses = [f"{rel}:{n}: {line.strip()[:120]}" for rel, n, line in _code_lines(bot_dir, spec["name"]) if not any(k.search(line) for k in keeps)]
    for name, (rx, files) in (spec.get("only_in") or {}).items():      # a function that reads it: called from nowhere else
        rx = re.compile(rx)
        uses += [f"{rel}:{n}: {line.strip()[:120]}" for rel, n, line in _code_lines(bot_dir, name) if rel not in files and rx.search(line)]
    if spec.get("never"):                              # a state one of the kept lines needs: every line that sets it sets a harmless value
        needle, sets, fine = spec["never"]
        sets, fine = re.compile(sets), [re.compile(x) for x in fine]
        uses += [f"{rel}:{n}: {line.strip()[:120]}" for rel, n, line in _code_lines(bot_dir, needle)
                 if sets.search(line) and not any(k.search(line) for k in fine)]
    return not uses, uses


def rule_paths():
    """{config path: [values to try]} for every rule of the sweep that lives in the bot's config.json."""
    R = None
    paths = {}
    for k, (d, where, _) in R.PARAMS.items():
        if not where.startswith("set:"):
            continue
        # (an empty text shows nothing: a path is tried with words that can be seen landing)
        tries = SPECIAL_TRIES.get(k) or tries_for(d, whole=k in R.WHOLE_NUMBERS, switch=k in R.SWITCHES,
                                                  words=[w for w in R.WORDS[k].values() if str(w).strip()] if k in R.WORDS else None)
        have = paths.setdefault(where[4:], [])
        have += [x for x in tries if x not in have]
    paths["ev.max_odds_enabled"] = [True, False]
    for path, (_, tries, _, _) in OTHER_PATHS.items():      # the options no rule reaches: where they land is asked too
        if path not in paths:
            paths[path] = list(tries)
    return paths


# (2.4) Config paths the bot's loader reads only from some configs, with the place the bot holds the value in either way.
# copy_trader.resting_timeout_s: the 17 Dec bot reads its copy_trader block only when the config has NO copy_fak block; with
# one (every config since the copy kit) the resting time is the code's own 2 s, or what bot.consts puts in the settings.
HELD_ANYWAY = {"copy_trader.resting_timeout_s": "S.COPY_RESTING_TIMEOUT_S"}


def getter(view, lands):
    """get(path) for rules.from_bot: the value the loaded bot holds for a config path (KeyError: it does not read the path)."""
    R = None
    bl = lands.get("balance_limits.enabled")
    bl_pre = bl["use"].rsplit(".", 1)[0] if bl else None

    def get(path):
        l = lands.get(path)
        if l is not None:
            for leaf in l["leaves"]:
                if leaf in view:
                    return view[leaf]
            return R.ABSENT                            # it reads the path and holds no value now: its code's own is in force
        if bl_pre and path.startswith("balance_limits."):
            leaf = bl_pre + path[len("balance_limits"):]
            if leaf in view:
                return view[leaf]
        leaf = HELD_ANYWAY.get(path)                   # (2.4) the bot's loader does not take the path from this config, and the
        if leaf is not None and leaf in view:          # bot holds a value all the same: that value is what it runs with
            return view[leaf]
        raise KeyError(path)
    return get


class Judge:
    """The bot's loader, asked about a sweep's settings.

        j = Judge("/path/to/bot", 15)
        base, differs = j.base()          the bot as it starts by itself, as a setting; and where that is not the sweep's built-in value
        v = j.setting(setting)            {"runs": the setting as the bot would run it, "changed": [...], "said": [...]}
        j.close()
    """

    def __init__(self, bot_dir, tf, sim_sets=None, settings_files=None, work=None, workers=1, say=None, cache=True):
        self.bot_dir, self.tf = os.path.abspath(bot_dir), int(tf)
        self.sim_sets, self.settings_files = list(sim_sets or []), list(settings_files or [])
        self.own_work = work is None
        self.work = tempfile.mkdtemp(prefix="botview_") if work is None else work
        os.makedirs(self.work, exist_ok=True)
        self.workers = max(1, int(workers))
        self.say = say or (lambda *_: None)
        self.cache = cache
        self._probes, self._lands, self._base, self._views = {}, {}, None, {}
        self.asked = 0
        self.not_followed = []                         # (base() fills it: the bot's options the lanes do not follow at the bot's value)
        self.new_consts = []                           # (2.4) constants in capitals this bot's code has that the ported bot's had not

    # -- probes (one scratch copy per set of kits and per worker)
    def probes(self, kits=()):
        kits = tuple(kits or ())
        if kits not in self._probes:
            first = Probe(self.bot_dir, kits=kits, tf=self.tf, work=os.path.join(self.work, "p0_" + "_".join(kits or ("plain",))),
                          sim_sets=self._sets(), settings_files=self.settings_files)
            self._probes[kits] = [first]
        return self._probes[kits]

    def _sets(self):
        """The sweep's own --set lines that reach the bot's config (bot.set, bot.consts, bot.force, run.config ...); the
        kits and the bot's folder are the judge's to say."""
        return [x for x in self.sim_sets if not x.startswith(("kits.use", "run.bot=", "bot.timeframe=", "parts."))]

    def _more(self, kits, n):
        ps = self.probes(kits)
        while len(ps) < n:
            ps.append(Probe(self.bot_dir, kits=kits, tf=self.tf, work=os.path.join(self.work, f"p{len(ps)}_" + "_".join(kits or ("plain",))),
                            sim_sets=self._sets(), settings_files=self.settings_files))
        return ps

    def views(self, kits, list_of_sets, bare=False):
        """[view] for each sets dict, asked side by side when there are many. bare: on a config that holds nothing else."""
        kits = tuple(kits or ())
        keys = [("bare:" if bare else "") + json.dumps(sorted(x.items()), sort_keys=True, default=str) for x in list_of_sets]
        todo = [(k, x) for k, x in dict(zip(keys, list_of_sets)).items() if (kits, k) not in self._views]
        if todo:
            n = min(self.workers, max(1, len(todo) // 8))
            ps = self._more(kits, n)
            ask = (lambda p, x: p.bare(x)) if bare else (lambda p, x: p.view(x))
            if n == 1:
                for k, x in todo:
                    self._views[(kits, k)] = ask(ps[0], x)
            else:
                from concurrent.futures import ThreadPoolExecutor
                parts = [todo[i::n] for i in range(n)]

                def work(i):
                    return [(k, ask(ps[i], x)) for k, x in parts[i]]
                with ThreadPoolExecutor(n) as ex:
                    for got in ex.map(work, range(n)):
                        for k, v in got:
                            self._views[(kits, k)] = v
            self.asked += len(todo)
        return [self._views[(kits, k)] for k in keys]

    # -- where the paths land
    def lands(self, kits=()):
        kits = tuple(kits or ())
        if kits in self._lands:
            return self._lands[kits]
        p = self.probes(kits)[0]                       # (asked on a config that holds the tried value and nothing else: a value of
        # the bot's own config.json that its loader refuses must not hide where the block's other paths land)
        key = hashlib.sha256(json.dumps([VERSION, fingerprint(p.root), sorted(rule_paths().items())],
                                        sort_keys=True, default=str).encode()).hexdigest()[:20]
        path = os.path.join(tempfile.gettempdir(), "tog_botview", key + ".json")
        if self.cache and os.path.exists(path):
            try:
                self._lands[kits] = json.load(open(path))
                return self._lands[kits]
            except (OSError, ValueError):
                pass
        paths = rule_paths()
        v0 = self.views(kits, [{}], bare=True)[0].get("view") or {}
        out = {}
        left = {k: list(v) for k, v in paths.items()}
        quiet = {}                                     # tries that moved something, none of it the tried value, and the loader said nothing
        while left:                                    # one try of every path still open, side by side
            batch = [(k, v[0]) for k, v in left.items()]
            got = self.views(kits, [{k: val} for k, val in batch], bare=True)
            for (k, val), g in zip(batch, got):
                mv = moved(v0, g.get("view") or {})
                hit = sorted((leaf for leaf, x in mv.items() if same(x, val)), key=_rank)
                if hit:
                    out[k] = {"leaves": hit, "use": hit[0], "tried": val, "form": "same", "also": sorted(set(mv) - set(hit), key=_rank)}
                    left.pop(k)
                    continue
                if mv and not g.get("said"):
                    quiet.setdefault(k, []).append((val, mv))
                left[k].pop(0)
                if not left[k]:
                    left.pop(k)
                    # kept in another form (a time as minutes, a word as a number): a leaf whose value FOLLOWS the tried value.
                    # What moves the same way whatever is tried is the block merely being there, not this path
                    tries = quiet.get(k) or []
                    if len(tries) >= 2:
                        follows = sorted({leaf for i in range(len(tries)) for j in range(i + 1, len(tries))
                                          for leaf in set(tries[i][1]) | set(tries[j][1])
                                          if not same(tries[i][1].get(leaf), tries[j][1].get(leaf)) and tries[i][1].get(leaf) != tries[j][1].get(leaf)},
                                         key=_rank)
                        if follows:
                            out[k] = {"leaves": follows, "use": follows[0], "tried": tries[0][0], "form": "other"}
        self._lands[kits] = out
        if self.cache:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(out, f)
                os.replace(path + ".tmp", path)
            except OSError:
                pass
        return out

    # -- the bot as it starts by itself
    def consts(self):
        names = const_names(self.tf)
        have = read_consts(self.bot_dir, list(names.values()))
        return names, have

    def base(self):
        """({rule: value} the bot starts from by itself: every rule its config or code holds, {rule: (the sweep's built-in
        value, the bot's)} where they differ, [rules the bot does not read], [constants its code does not have])"""
        if self._base is None:
            R = None
            d = R.defaults(self.tf)
            view = self.views((), [{}])[0]
            if view.get("error"):
                raise ProbeError("the bot's loader fell over on its own config: " + view["error"])
            held, unread, unknown = R.from_bot(getter(view["view"], self.lands(())), self.tf, asked=d)
            names, have = self.consts()
            for k, dotted in names.items():
                if dotted in have:
                    held[k] = float(have[dotted])
            # constants the run's settings change (bot.consts) are the bot's too
            cfg = self.probes(())[0].cfg
            for dotted, v in (cfg["bot"].get("consts") or {}).items():
                for k, name in names.items():
                    if name == dotted and isinstance(v, (bool, int, float)):
                        held[k] = float(v)
                    elif _is_list(v) and list_place(name) == (dotted, list_place(name)[1]) and list_place(name)[1] is not None:
                        i_ = list_place(name)[1]       # (2.4) a list the run's settings hold whole
                        held[k] = float(v[i_]) if i_ < len(v) else -1.0
            differs = {k: (d[k], v) for k, v in held.items() if abs(float(v) - float(d[k])) > 1e-9 * max(1.0, abs(float(d[k])))}
            self._base = (held, differs, unread, [n for k, n in names.items() if n not in have], unknown, view)
            self.not_followed = self.others(view["view"], self.lands(()))
            more_, self.new_consts = code_others(self.bot_dir, self.tf)      # (2.4) ... and the numbers written in its code
            self.not_followed += more_
        return self._base

    def others(self, view, lands):
        """The bot's options that are not settings of the sweep, where this bot does not hold the value the lanes were built
        with: [{"path", "bot", "lanes", "kind", "what"}] (OTHER_PATHS). A path the bot does not read at all is not one."""
        R = None
        get, out = getter(view, lands), []
        rule_of = {v[1][4:] for v in R.PARAMS.values() if v[1].startswith("set:")}
        for path, (assumed, _, kind, what) in OTHER_PATHS.items():
            if path in rule_of:                        # a lane follows it now: it is a rule
                continue
            try:
                v = get(path)
            except KeyError:
                continue
            if v is R.ABSENT or same(v, assumed) or (isinstance(assumed, str) and isinstance(v, str) and v.strip().lower() == assumed.lower()):
                continue
            if kind == "dead":                         # (2.3) the claim is checked in this bot's own code
                ok_, uses = dead_proof(self.bot_dir, path)
                if not ok_:
                    kind, what = "lane", what + "; but THIS bot's code uses it: " + uses[0]
            out.append({"path": path, "bot": v, "lanes": assumed, "kind": kind, "what": what})
        return out

    # -- one setting, or many
    def keyed(self, setting):
        """-> (kits, sets, consts): how this setting would be told to the bot, against the bot's own base."""
        R = None
        held = self.base()[0]
        sets, consts, _, _ = R.to_bot(setting, self.tf, base=held)
        return tuple(R.kits_for(setting, self.tf)), sets, consts

    def _judge(self, setting, kits, sets, consts, view):
        R = None
        base_held = self.base()[0]
        d = R.defaults(self.tf)
        lands = self.lands(kits)
        changed = []
        if view.get("error"):
            return {"runs": dict(setting), "changed": [{"rule": "", "asked": None, "runs": None, "path": "", "kind": "fell over",
                                                       "why": "the bot's loader fell over on this config: " + view["error"]}],
                    "said": [view["error"]]}
        held, unread, unknown = R.from_bot(getter(view["view"], lands), self.tf, asked=setting)
        said = list(view.get("said") or [])
        for mod, lines in (view.get("notes") or {}).items():
            said += [f"{mod}: {x}" for x in lines]
        runs = dict(setting)
        asked_paths = set(sets)
        blocks_said = {}
        for line in said:
            for path in asked_paths:
                block = path.split(".")[0]
                if block in line or block.replace("_", " ") in line.lower():
                    blocks_said.setdefault(block, line)
        for k, v in held.items():
            a = float(setting.get(k, d.get(k, 0.0)))
            if abs(float(v) - a) <= 1e-9 * max(1.0, abs(a)):
                continue
            where = R.PARAMS[k][1]
            path = where[4:] if where.startswith("set:") else "balance_limits"
            block = path.split(".")[0]
            line = blocks_said.get(block)
            if path in asked_paths or (where.startswith("limit:") and any(p.startswith("balance_limits.") for p in asked_paths)):
                kind = "not taken"
                why = (f"the bot's loader does not take it: \"{line}\"" if line else "the bot's loader makes it another value")
            else:
                kind = "moved with another"
                why = (f"the bot threw its whole \"{block}\" block away: \"{line}\"" if line else
                       f"the bot's loader moves it with another value of \"{block}\"")
            runs[k] = float(v)
            changed.append({"rule": k, "path": path, "asked": a, "runs": float(v), "kind": kind, "why": why})
        for k in unread:                               # a path this bot (with the setting's kits) does not read at all
            a = float(setting.get(k, d.get(k, 0.0)))
            b = float(base_held.get(k, d.get(k, 0.0)))
            if abs(a - b) > 1e-9 * max(1.0, abs(b)):
                where = R.PARAMS[k][1]
                runs[k] = b
                changed.append({"rule": k, "path": where.split(":", 1)[1], "asked": a, "runs": b, "kind": "not read",
                                "why": "this bot does not read that setting at all (its code has no such thing)"})
        names, have = self.consts()
        for k, dotted in names.items():                # a constant the code does not have cannot be set
            a = float(setting.get(k, d.get(k, 0.0)))
            b = float(base_held.get(k, d.get(k, 0.0)))
            if dotted not in have and abs(a - b) > 1e-9 * max(1.0, abs(b)):
                runs[k] = b
                changed.append({"rule": k, "path": dotted, "asked": a, "runs": b, "kind": "not read",
                                "why": f"the bot's code has no constant {dotted}"})
        return {"runs": runs, "changed": changed, "said": said, "unknown": unknown}

    def setting(self, setting):
        kits, sets, consts = self.keyed(setting)
        view = self.views(kits, [sets])[0]
        return self._judge(setting, kits, sets, consts, view)

    def many(self, settings):
        """[verdict] for a list of settings: the loader is asked once for each different config among them."""
        keyed = [self.keyed(s) for s in settings]
        by_kits = {}
        for i, (kits, sets, consts) in enumerate(keyed):
            by_kits.setdefault(kits, []).append(i)
        out = [None] * len(settings)
        for kits, idx in by_kits.items():
            self.lands(kits)
            views = self.views(kits, [keyed[i][1] for i in idx])
            memo = {}
            for i, view in zip(idx, views):
                key = json.dumps([sorted(keyed[i][1].items()), sorted(keyed[i][2].items())], sort_keys=True, default=str)
                if key not in memo:
                    memo[key] = self._judge(settings[i], kits, keyed[i][1], keyed[i][2], view)
                    out[i] = memo[key]
                else:                                  # the same config: the same verdict, on this setting's own other values
                    m = memo[key]
                    runs = dict(settings[i])
                    for c in m["changed"]:
                        if c["rule"]:
                            runs[c["rule"]] = c["runs"]
                    out[i] = dict(m, runs=runs)
        return out

    def close(self):
        for ps in self._probes.values():
            for p in ps:
                p.close()
        self._probes = {}
        if self.own_work:
            shutil.rmtree(self.work, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def kits_of_run(folder):
    """The kits a simulator run put into its copy of the bot (its settings_used.json)."""
    try:
        used = json.load(open(os.path.join(folder, "settings_used.json"), encoding="utf-8"))["settings"]
        return tuple(str(x) for x in (used.get("kits") or {}).get("use") or [])
    except (OSError, KeyError, ValueError):
        return ()


def setting_of_run(folder, tf, asked=None, judge=None):
    """The setting a simulator run's bot RAN, read from the run's own record of what its loader made of the config
    (bot_view.json) -> ({rule: value} for every rule the bot held, {"not_read", "no_number_for", "said", "moved"}).
    Where each config path lands is asked of the bot's code with the run's kits in it: of `judge` (a Judge on the bot the
    run was made from) when one is given, else of the copy of the code in the run's own folder. asked: the setting the
    run was asked for (for the few rules one value of the bot's stands for)."""
    R = None
    rec = json.load(open(os.path.join(folder, "bot_view.json"), encoding="utf-8"))
    if "end" not in rec:
        raise ProbeError(f"{folder}: bot_view.json holds no view ({rec.get('error', 'the run did not record one')})")
    if judge is not None:
        lands = judge.lands(kits_of_run(folder))
    else:
        j = Judge(folder, tf)                          # (the run's folder holds the code the run used, kits and all)
        try:
            lands = j.lands(())
        finally:
            j.close()
    held, unread, unknown = R.from_bot(getter(rec["end"], lands), tf, asked=asked or R.defaults(tf))
    for rule, dotted in const_names(tf).items():
        if dotted in (rec.get("consts") or {}):
            held[rule] = float(rec["consts"][dotted])
    return held, {"not_read": unread, "no_number_for": unknown, "said": rec.get("loader_said"), "moved": rec.get("moved_during_the_run")}


def words(rule, value):
    """A setting's value as a person writes it: a word for a choice, on/off for a switch, else the number."""
    R = None
    try:
        if rule in R.WORDS:
            return str(R.WORDS[rule].get(int(round(float(value))), value))
        if rule in R.SWITCHES:
            return "on" if float(value) > 0.5 else "off"
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return str(value)




# ==== sim
"""One run: the bot's own code, started in its own copy of its folder, on the simulated clock, fed the recorded data.

run(cfg) does, in order:
  1. makes the run's folder: a copy of the bot's code, a config.json built from the bot's own with every secret blanked,
     this version's settings put in ([bot] set), and a made-up key when live copies are simulated;
  2. puts the simulated clock, the network stand-ins, the no-network guard and the rust_clob stand-in in place;
  3. imports the bot's main.py there and starts it the way its web server would (its own lifespan), without the web server;
  4. presses its Start at run.start and its Stop at run.end, and lets open bets settle for run.tail_min;
  5. writes the record: trades.csv, orders.csv, fills.csv, equity.csv, windows.csv, requests.csv, summary.json,
     settings_used.json, manifest.json. The bot's own logs/ and state_data.json stay beside them.
"""
import asyncio
import contextlib
import csv
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import random
import shutil
import sys
import time

import sim_settings as S
from sim_clock import (INF, KIT_DIR, STD_DIR, REAL_PERF, REAL_SLEEP, REAL_TIME, BotHung, Bridge, Clock, NetGuard, SimLoop, SubLoop, day_of, iso,
                    leave_be, parse_time, task_is_bots)
from sim_exchange import Exchange
from sim_net import Installed
from sim_services import Services
from fetch_data import SERIES, Store
from sim_exchange import World
import sim_trader as T
K = None

COPY_SKIP_DIRS = {"logs", "__pycache__", ".git", "venv", ".venv", "node_modules", "target", "datasets", "runs", "data"}
COPY_SKIP_FILES = {"config.json", "state_data.json", "telegram_subscribers.json", ".env", "feeds_keys.json"}


class Sim:
    def __init__(self, cfg, t0, t_start, t_end, t_stop):
        self.cfg = cfg
        self.t0, self.t_start, self.t_end, self.t_stop = t0, t_start, t_end, t_stop
        self.seed = int(cfg["run"]["seed"])
        self.rng = random.Random(self.seed)
        self.real = cfg["think"]["mode"] == "real"     # the clock runs with the real one while the bot works
        self.clock = Clock(t0, running=self.real)
        self.clock.same = bool(cfg["think"].get("clock_same", True))
        self.bridge = Bridge(self)
        self.guard = NetGuard(self)
        from fetch_data import one_book_of
        self.store = Store(cfg["run"]["data"], one_book=one_book_of(cfg["feeds"]))
        self.loop = None
        self.exchange = None
        self.services = None
        self.pending_cost = 0.0
        self.charged = 0.0                             # (2.4) the bot's work as counted on the simulated clock, in all
        self.done = None
        self.stopping = False
        self.measured = cfg["think"]["mode"] == "measured"
        self._rest_rng = None
        self.timer_cost = float(cfg["think"]["timer_us"]) * 1e-6 if cfg["think"]["mode"] == "fixed" else 0.0
        self.free = False                              # set by the exchange's own steps: they are not the bot's work
        self.real_cost = {}                            # what the bot's work really took here: kind -> [seconds, times]
        self._kind = "start"
        self.scale = float(cfg["think"]["scale"])
        self._busy_from = None
        self._woke = True                              # (2.4) did the last thing played hand the bot anything to do
        self.switch_s = float(sys.getswitchinterval())
        # (2.4) the bot's work per MESSAGE, by least squares over its stretches of work: a stretch's real time against how
        # many messages of each kind it worked through (services.charge and Later.fire count them), a timer wake as one
        self.fit_n, self.fit_A, self.fit_b, self.fit_rows, self.fit_cnt = {}, {}, {}, 0, {}
        fixed_ = cfg["think"]["mode"] == "fixed"
        self.wake_cost = {str(k): float(v) * 1e-6 for k, v in (cfg["think"].get("wake_us") or {}).items() if float(v) > 0} if fixed_ else {}
        self.task_cost = {str(k): float(v) * 1e-6 for k, v in (cfg["think"].get("task_us") or {}).items()} if fixed_ else {}
        self._timers, self._had, self._told = [], [], []
        self.long_work = [0, 0.0]                      # pieces of the bot's work longer than that, here; the longest
        # (2.4) a thread of the bot's with an event loop of its own (its inputs.book_thread): the loop is a SubLoop, the thread
        # is run on the simulator's loop; a hand-over from it to the bot's main loop costs think.hop_us
        self.hop_cost = float(cfg["think"].get("hop_us", 0.0) or 0.0) * 1e-6 if cfg["think"]["mode"] == "fixed" else 0.0
        self.hops = 0
        self.sub_loops, self.sim_threads, self.thread_errors = [], [], []
        # (2.4) a bot that hangs (think.stuck_s): hung = what hung, when and where; spin = the pieces of the bot that hang in
        # a loop and take the interpreter in turns with the rest of it; frozen = the bot's own loop is one of them
        self.stuck_s = float(cfg["think"].get("stuck_s", 0.0) or 0.0)
        self.hung, self.spin, self.frozen = [], 0, False
        self._in_idle, self._hang, self._watch_on, self._turn_at, self._sig, self._thread_work = False, None, False, None, None, None
        # (2.4) a loop of the bot's that spins without ever waiting (think.runaway_s): counted as it comes from there on
        self.runaway_s = float(cfg["think"].get("runaway_s", 0.0) or 0.0)
        # (2.4) where the whole seconds of the bot's loop clock fall against the wall clock's (aiohttp's heartbeat timers)
        self.loop_phase = float(cfg["think"].get("loop_phase_s", 0.0) or 0.0) % 1.0
        self._run_from, self._run_real, self.runaways, self.runaway_total = None, 0.0, 0, 0.0
        self.spin_total = 0.0
        # (2.4) tasks of the bot's that ended on an error nobody took (asyncio: "Task exception was never retrieved")
        self.died, self._dying, self._dying_exc = [], {}, {}
        rcfg = cfg["run"]
        self.speed = S.parse_speed(rcfg["speed"])      # the run's own pace: any number of times real time (0: no waiting)
        if rcfg.get("fit"):                            # run.fit: the whole run in this much real time
            self.speed = (t_stop - t0) / S.parse_duration(rcfg["fit"])
        raw = rcfg.get("warmup_speed", -1.0)
        ws = -1.0 if raw in (-1, -1.0, "", None) else S.parse_speed(raw)
        self.warm_speed = ws if (ws >= 0 and ws != self.speed and t_start > t0) else None   # the warm-up at a pace of its own
        self._moved_warm, self._wall_warm, self._paused_warm = 0.0, None, 0.0
        plan = [(t_start, self.speed, "the warm-up ends")] if self.warm_speed is not None else []
        for item in rcfg.get("speed_plan") or []:      # run.speed_plan: [when, speed], or "when=speed"
            if isinstance(item, str) and "=" in item:
                item = item.rsplit("=", 1)
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise S.SettingsError(f"run.speed_plan: {item!r} is not [when, speed]")
            when = str(item[0]).strip()
            try:
                at = t_start if when.lower() == "start" else t_end if when.lower() == "end" else parse_time(when)
            except (TypeError, ValueError):
                raise S.SettingsError(f"run.speed_plan: '{when}' is not a time (2026-12-09T14:00:00, start or end)")
            plan.append((at, S.parse_speed(item[1]), "the plan"))
        plan.sort(key=lambda x: x[0])                  # (stable: at one moment the plan's entry comes after the warm-up's end)
        first = self.speed if self.warm_speed is None else self.warm_speed
        while plan and plan[0][0] <= t0:               # an entry at or before the run's first moment: the pace it starts with
            first = plan.pop(0)[1]
        self._plan, self._pi = [x for x in plan if x[0] < t_stop], 0
        self.speed_now = first                         # the pace in force
        self.paces = [{"from": t0, "speed": first, "why": "the run starts", "wall0": None, "worst": 0.0}]   # every stretch at one pace
        self.ctl_file, self._ctl_seen, self._ctl_next = None, None, 0.0     # the run's own `speed` file (run.speed_control)
        self.paused, self.paused_s, self.ctl_notes = False, 0.0, []
        self._real0 = None                             # the real moment of the first wait: the pace is counted from there
        self._sim0 = t0
        self.behind = [0.0, 0.0, 0, 0]                 # against the pace asked for: worst seconds behind, behind now, waits that began behind, waits
        self.late = [0, 0.0, 0.0, 0, 0, 0]             # messages handed over: how many, sum and worst of how late (s), over 1 ms, 10 ms, 100 ms
        self.waited = 0.0                              # real seconds spent waiting (run.speed above 0)
        self._paced = False
        self._last_note = REAL_PERF()
        self.note_every = float(cfg["run"]["progress_s"])
        self.progress = None
        self.idles = 0
        self.together = bool(cfg["feeds"].get("together", True))
        self.batched = 0                               # messages handed over together with one before them
        self.balance_reads = []                        # (asked, answered, really asked Polymarket, what it saw there when, value)
        self.balance_seen = []                         # the moments the wallet was really looked at
        self.balance_from_chain = set()                # (2.4) which of them (by number) were reads of the chain, not of Polymarket
        self.reads = []                                # record.reads_csv: (what, left, looked at, back, what it saw)
        self.work = [] if cfg["record"].get("work_csv") else None    # record.work_csv: (began, seconds charged, what woke the bot)
        self.seam = None                               # the run's plug-ins (run.plugins)
        self.wire = [0, 0, 0]                          # messages handed to the bot's sockets, read by the bot, sent to a closed one
        self.all_ws = []                               # every socket the bot opened
        self.world = World(self)                       # outages, rate limits, a proxy, the chain: all on the simulated clock
        self.outside = None                            # (2.0) the gateway, when a program outside this process is part of the run

    # --- the market as known now, for plug-ins (tog_state: the same engine the catalogue is made with)
    def state_engine(self, families=None):
        """Market-state feature plugins (tog_state) are not included in integrated POB."""
        raise RuntimeError("Market-state plugins (tog_state) are not included in integrated POB.")

    def state_file(self):
        """The run's states file ([state] states); returns None when not configured."""
        path = self.cfg.get("state", {}).get("states")
        if path:
            raise RuntimeError("Market-state plugins (tog_state) are not included in integrated POB.")
        return None

    def rng_for(self, tag):
        return random.Random(f"{self.seed}:{tag}")

    def round_trip(self, name="rest_ms"):
        """Seconds one read ('rest_ms') or cancel ('cancel_ms') takes there and back. Its luck comes from the seed and the
        simulated millisecond it is sent in, so a read at the same moment has the same luck in two versions."""
        lat = self.cfg["latency"]
        ms, sd = float(lat[name]), float(lat["rest_sd_ms"])
        if ms <= 0:
            return 0.0
        if sd <= 0:
            return ms / 1000.0
        z = random.Random(f"{self.seed}:read:{int(self.clock.now * 1000)}").gauss(0.0, 1.0)
        return max(ms / 3.0, ms + sd * z) / 1000.0

    def cost(self, micros):
        self.pending_cost += micros * 1e-6

    def run_sync(self, func, *args):
        return self.bridge.run_sync(func, *args)

    # ------------------------------------------------------------- (2.4) a bot that hangs: think.stuck_s
    def watch_start(self):
        """A watchdog in a real thread of the simulator's own. A piece of the bot's work that has not come back to its loop
        in think.stuck_s REAL seconds is a bot that hangs: the watchdog writes down where it is and raises BotHung in it."""
        if self.stuck_s <= 0 or self._watch_on:
            return
        self._watch_on = True
        self._turn_at = None
        try:                                           # (for a hang inside a system call: a signal, and its handler raises)
            import signal
            import threading

            def on_signal(signum, frame):
                if self._hang is not None:
                    raise BotHung()
            if threading.get_ident() == threading.main_thread().ident:
                self._sig = (signal.SIGUSR2, signal.signal(signal.SIGUSR2, on_signal))
        except Exception:
            self._sig = None
        import _thread
        _thread.start_new_thread(self._watch, ())

    def watch_stop(self):
        self._watch_on = False
        if self._sig is not None:
            try:
                import signal
                signal.signal(self._sig[0], self._sig[1] if self._sig[1] is not None else signal.SIG_DFL)
            except Exception:
                pass
            self._sig = None

    def _stack(self, frame):
        """The stuck thread's stack as lines, innermost first, down to the loop that runs it; no folder names."""
        lines, kinds, where = [], [], None
        roots = [os.path.realpath(str(d)) + os.sep for d in (getattr(self, "bot_dirs", None) or []) if d]
        kit_root = os.path.dirname(KIT_DIR.rstrip(os.sep))
        f = frame
        while f is not None and len(lines) < 60:
            path, fn = f.f_code.co_filename, f.f_code.co_name
            real = os.path.realpath(path) if path and not path.startswith("<") else path
            if real.startswith(STD_DIR) and os.path.basename(real) == "base_events.py" and fn in ("_run_once", "run_forever"):
                break                                  # (below it: the simulator's own runner)
            if real.startswith(KIT_DIR):
                kind, shown = "kit", "tog_sim/" + os.path.relpath(real, KIT_DIR)
            elif os.path.dirname(real) == kit_root:
                kind, shown = "kit", os.path.basename(real)
            elif any(real.startswith(r) for r in roots):
                kind, shown = "bot", next(os.path.relpath(real, r) for r in roots if real.startswith(r))
            elif "site-packages" in real or "dist-packages" in real:
                kind, shown = "lib", "<library>/" + "/".join(real.replace("\\", "/").split("/")[-2:])
            elif real.startswith(STD_DIR):
                kind, shown = "std", "<python>/" + os.path.relpath(real, STD_DIR)
            else:
                kind, shown = "bot", os.path.basename(real)
            line = f"{shown}:{f.f_lineno} in {fn}"
            lines.append(line)
            kinds.append(kind)
            if where is None and kind == "bot":
                where = line
            f = f.f_back
        inner = kinds[0] if kinds else "kit"
        return {"lines": lines, "bots": "bot" in kinds, "where": where or (lines[0] if lines else "?"),
                "in": {"bot": "the bot's own code", "lib": "a library the bot called", "std": "Python's own library, called by the bot",
                       "kit": "a stand-in of the simulator's that the bot called (if it is the simulator's fault: report it)"}[inner]}

    def _watch(self):
        import ctypes
        lim, tid = self.stuck_s, self.bridge.thread
        nap = max(0.02, min(0.5, lim / 10.0))

        def raise_it():
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(BotHung))
        while self._watch_on:
            REAL_SLEEP(nap)
            h, at, now = self._hang, self._turn_at, REAL_PERF()
            if h is None:
                if self._in_idle or at is None or now - at < lim or not self._watch_on:
                    continue
                st = self._stack(sys._current_frames().get(tid))
                if not st["bots"] and now - at < 10.0 * lim:
                    continue                           # (the simulator's own work, a day's data being read: ten times the patience)
                if self._in_idle or self._turn_at != at:
                    continue
                self._hang = {"turn": at, "real_s": now - at, "at": self.clock.now, "where": st["where"], "stack": st["lines"], "in": st["in"],
                              "raised": now, "n": 1, "bots": st["bots"], "thread": self._thread_work}
                raise_it()
                continue
            if self._turn_at != h["turn"] or self._in_idle:      # (it is back with the loop: the loop lands it)
                continue
            waited = now - h["raised"]
            if waited > max(5.0, lim):                 # nothing brings it back (a system call that never returns): the run ends here
                self._give_up(h)
            elif waited > 0.5 * h["n"]:                # again (a bare `except:` of the bot's took the first), and a signal for a
                h["n"] += 1                            # system call that waits
                raise_it()
                if self._sig is not None:
                    try:
                        import signal
                        signal.pthread_kill(tid, self._sig[0])
                    except Exception:
                        pass

    def _give_up(self, h):
        """The stuck work could not be interrupted (it waits inside a system call): what is known is written into the run's
        folder (hung.json) and the process ends with exit code 71."""
        try:
            out = {"error": "the bot hung inside a system call and could not be interrupted: the run was ended by the watchdog (think.stuck_s)",
                   "at": iso(h["at"], True), "where": h["where"], "in": h["in"], "stack": h["stack"][:20], "real_s_waited": round(h["real_s"], 1)}
            d = getattr(self, "run_dir", None)
            if d:
                with open(os.path.join(d, "hung.json"), "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=1)
            sys.__stderr__.write("\nTHE BOT HUNG inside a system call at " + out["at"] + " in " + out["where"] + ": the run cannot go on (exit 71)\n")
            sys.__stderr__.flush()
        finally:
            os._exit(71)

    def gone(self):
        """Called where the bot's code reaches the simulated world (a request, a socket, an order, a wait, a file opened for
        writing). While a piece of work that hung is being stopped, nothing that piece does on its way out gets through: a
        hung program runs no clean-up. (The bot's other threads are not stopped by it.)"""
        h = self._hang
        if h is not None and (h.get("thread") is not None) == (self._thread_work is not None):
            raise BotHung()

    def hang_landed(self, kind=None):
        """The piece of work that hung has been stopped and control is back with the simulator. A piece of the bot's thread
        work: it is left where it is, who waits for it waits for ever, the rest of the bot goes on. The bot's own loop:
        nothing of the bot's runs on it any more; the simulated world and the bot's threads go on. -> True when there was
        a hang to land."""
        h, self._hang = self._hang, None
        if h is None:
            return False
        func = h.get("thread")
        if kind is None:
            kind = "thread" if func is not None else "main"
        if not h.get("bots"):                          # the simulator's own work did not come back: an error, not a hung bot
            raise RuntimeError(f"the simulator's own work did not come back in {10 * self.stuck_s:g} real seconds at {iso(h['at'], True)} "
                               f"({h['where']}): raise think.stuck_s if this box is that slow") from None
        name = None
        if kind == "thread":
            fn = func
            for _ in range(4):                         # (asyncio.to_thread hands over partial(context.run, the function, ...))
                inner = getattr(fn, "func", None)
                if inner is None:
                    break
                args_ = getattr(fn, "args", ())
                fn = args_[0] if (getattr(inner, "__name__", "") == "run" and args_ and callable(args_[0])) else inner
            name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or "thread work"
        rec = {"what": ("the bot's own loop" if kind == "main" else "the bot's start-up" if kind == "start" else f"a thread of the bot's ({name})"),
               "at": iso(h["at"], True),
               "seconds_into_the_run": round(h["at"] - self.t0, 3), "where": h["where"], "in": h["in"], "stack": h["stack"][:12],
               "real_seconds_waited": round(h["real_s"], 1),
               "then": ("nothing of the bot's ran on its loop any more: no order, no cancel, no booking, no log line; the simulated world went "
                        "on to the run's end (what it had on the book stayed there until it filled, expired or its market closed), and so did "
                        "the bot's threads" if kind == "main" else "the run ended there" if kind == "start" else
                        "that thread never came back and whoever waited for it waited for ever; the rest of the bot went on, each stretch of "
                        "its work waiting Python's switch interval for the interpreter first")}
        self.hung.append(rec)
        self.spin += 1
        self._busy_from = self._run_from = None
        self._run_real, self.pending_cost, self.fit_n, self._told, self._had = 0.0, 0.0, {}, [], []
        self._turn_at = None
        if kind == "main":
            self.frozen = True
            self.loop.freeze()
        try:
            sys.__stderr__.write(f"  {self.cfg['run'].get('name', 'run')}: THE BOT HUNG at {rec['at']} ({rec['what']}) in {rec['where']}; "
                                 + ("the rest of the bot goes on" if kind == "thread" else "the run ends here" if kind == "start"
                                    else "the world goes on without it") + "\n")
            sys.__stderr__.flush()
        except Exception:
            pass
        return True

    # ------------------------------------------------------------- (2.4) tasks of the bot's that end on an error nobody takes
    def task_done(self, t):
        """Every task of the bot's that ends is looked at (never touched): one that ended on an error is remembered with the
        moment; if nobody ever takes that error (asyncio's "Task exception was never retrieved"), it goes into the summary."""
        try:
            if t.cancelled():
                return
            e = t._exception
            if e is None or isinstance(e, (asyncio.CancelledError, BotHung)) or not task_is_bots(t):
                return
            where, tb = "?", e.__traceback__
            while tb is not None:
                fr = tb.tb_frame.f_code
                if not fr.co_filename.startswith(KIT_DIR) and not fr.co_filename.startswith(STD_DIR):
                    where = f"{os.path.basename(fr.co_filename)}:{tb.tb_lineno} in {fr.co_name}"
                tb = tb.tb_next
            co = t.get_coro()
            import weakref
            self._dying[id(t)] = (self.clock.now, getattr(co, "__qualname__", None) or "task", f"{type(e).__name__}: {e}"[:200], where,
                                  weakref.ref(t))
            self._dying_exc[id(e)] = id(t)             # (asyncio.gather takes a task's error and hands it on in a future of its own)
            if len(self._dying_exc) > 5000:
                self._dying_exc.pop(next(iter(self._dying_exc)))
            if len(self._dying) > 5000:
                self._dying.pop(next(iter(self._dying)))
        except Exception:
            pass

    def task_untaken(self, t, exc=None):
        """asyncio says nobody took this task's error, or the error of a future that carries a task's error (gather)."""
        d = self._dying.pop(id(t), None)
        if d is None and exc is not None:
            d = self._dying.pop(self._dying_exc.pop(id(exc), None), None)
        if d is not None:
            self.died.append(d[:4])

    def died_report(self):
        for key, d in list(self._dying.items()):       # (still held somewhere at the run's end, its error never taken)
            try:
                t = d[4]()
                if t is not None and getattr(t, "_log_traceback", False):
                    self.died.append(d[:4])
            except Exception:
                pass
        self._dying = {}
        if not self.died:
            return None
        rows = sorted(self.died)
        return {"n": len(rows), "what": "tasks of the bot's that ended on an error nobody took (asyncio: Task exception was never retrieved): "
                                        "what each was doing stopped there, without a line in the bot's own log",
                "first": [{"at": iso(a, True), "task": n, "error": e, "where": w} for a, n, e, w in rows[:20]]}

    @property
    def pace(self):
        """The pace in force now: run.speed, or what the warm-up, the plan or the run's `speed` file last set."""
        return self.speed_now

    def _close(self, at, r):
        """The stretch at one pace that ends at simulated moment `at` (real moment r): what it came to."""
        seg = self.paces[-1]
        w0 = seg["wall0"] if seg["wall0"] is not None else r
        seg["simulated_s"], seg["wall_s"] = max(0.0, at - seg["from"]), max(0.0, r - w0)
        if seg["speed"] > 0:                           # how far behind the pace it ended, and whether that is the pace asked for
            due = seg["simulated_s"] / seg["speed"]
            seg["behind_s"] = max(0.0, seg["wall_s"] - due)
            seg["held"] = bool(seg["behind_s"] <= max(0.03 * due, 0.05))
        seg["worst"] = max(seg["worst"], self.behind[0])

    def _set_pace(self, speed, why, at):
        """From simulated moment `at` on the waiting goes by at `speed`. The pace is counted afresh from here: no stretch
        owes the next one anything."""
        r = REAL_PERF()
        self._close(at, r)
        self.paces.append({"from": at, "speed": speed, "why": why, "wall0": r, "worst": 0.0})
        self.speed_now = speed
        self._real0, self._sim0, self._paced = r, at, False
        self.behind = [0.0, 0.0, 0, 0]
        if why == "the warm-up ends":
            self._moved_warm, self._wall_warm, self._paused_warm = self.clock.moved, r, self.paused_s

    def _read_ctl(self):
        """The run's `speed` file when it has been written since it was last read: its word, in small letters. Else None."""
        try:
            st = os.stat(self.ctl_file)
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_ino, st.st_size)
        if sig == self._ctl_seen:
            return None
        self._ctl_seen = sig
        try:
            return open(self.ctl_file, encoding="utf-8").read().strip().lower()
        except OSError:
            return None

    def _control(self, at):
        """The dial (run.speed_control): a speed written into the run's `speed` file is the pace from here on; `pause`
        holds the run where it is until `resume` (or a speed) is written. Nothing of the run is left out either way: a
        change of pace only changes how long the waiting takes. True when the pace changed or the run was held."""
        word = self._read_ctl()
        if word is None:
            return False
        did = False
        if word in ("pause", "paused", "hold"):
            t_p = REAL_PERF()
            self.paused = True
            self.clock.hold()                          # (a clock that runs with the real one stands still meanwhile)
            if self.progress:
                self.progress()
            while True:
                REAL_SLEEP(0.2)
                word = self._read_ctl()
                if word is not None and word not in ("pause", "paused", "hold"):
                    break
            self.clock.release()
            self.paused, took = False, REAL_PERF() - t_p
            self.paused_s += took
            self.ctl_notes.append({"at": at, "what": "paused", "for_real_s": round(took, 3)})
            self._real0, self._sim0 = REAL_PERF(), at  # the pace goes on from where it stood: a pause is not a lag
            if self.paces[-1]["wall0"] is not None:
                self.paces[-1]["wall0"] += took
            did = True
        if word not in ("resume", "go", "on", "continue", ""):
            try:
                sp = S.parse_speed(word)
            except S.SettingsError:
                self.ctl_notes.append({"at": at, "what": f"not understood: {word[:40]!r}"})
                return did
            if sp != self.speed_now:
                self._set_pace(sp, "changed while it ran", at)
                did = True
        if did and self.progress:
            self.progress()
        return did

    def wait_for(self, t):
        """The bot has nothing to do until simulated time t. Nothing is left out: the next thing due is at t, and it is
        played then. How long the waiting takes on the wall is the pace in force: run.speed (1 real time, N that many
        times faster, 0 none), or what the warm-up, the plan (run.speed_plan) or the dial (the run's `speed` file) set."""
        plan = self._plan
        while self._pi < len(plan) and plan[self._pi][0] <= t:     # a change of pace is due on the way
            at, sp, why = plan[self._pi]
            self._pi += 1
            if self.clock.now < at:
                if self._wait(at) is False:            # up to the change at the pace in force
                    self._pi -= 1                      # (something came in from outside meanwhile: the change is still to come)
                    return False
            self._set_pace(sp, why, max(at, self.clock.now))
        return self._wait(t)

    def _wait(self, t):
        """Up to simulated time t at the pace in force. The pace is kept over a whole stretch: after heavy work the next
        waits are shorter until the run is back on it. A long wait is taken in slices, so the dial is read meanwhile."""
        clock = self.clock
        r = REAL_PERF()
        if r >= self._ctl_next:
            self._ctl_next = r + 0.5
            if self.ctl_file and self._control(clock.now):
                r = REAL_PERF()
        if self.paces[-1]["wall0"] is None:
            self.paces[-1]["wall0"] = r
        speed = self.speed_now
        if speed > 0:
            if self._real0 is None:
                self._real0, self._sim0 = r, clock.now
            gap = self._real0 + (t - self._sim0) / speed - r           # until the wall has caught up with the pace
            if gap > 0:
                self._paced = True                     # (the bot's own start-up is over: from here the pace is watched)
                self.behind[1] = 0.0
                while gap > 0:
                    nap = gap if gap < 0.3 else 0.25
                    if self.outside is None:
                        REAL_SLEEP(nap)
                    elif self.outside.sleep(nap):      # (2.0) a program outside sent something: back to the loop, at the
                        r = REAL_PERF()                # simulated moment the wall has reached
                        clock.set(min(t, self._sim0 + (r - self._real0) * speed))
                        return False
                    self.waited += nap
                    if nap == gap:
                        break
                    r = REAL_PERF()
                    if r >= self._ctl_next:            # the dial, in the middle of a long wait
                        self._ctl_next = r + 0.5
                        if self.ctl_file and self._control(min(t, self._sim0 + (r - self._real0) * speed)):
                            r, speed = REAL_PERF(), self.speed_now
                            if speed <= 0:
                                break
                    gap = self._real0 + (t - self._sim0) / speed - r
            elif self._paced:
                self.behind[2] += 1
                self.behind[1] = -gap
                if -gap > self.behind[0]:
                    self.behind[0] = -gap
            if self._paced:
                self.behind[3] += 1
        clock.set(t)                                   # at speed 1 a running clock is there by itself: nothing is moved
        return True

    def _late(self, t_due, now):
        """A recorded message is handed to the bot: how long after it arrived (the bot was at work, as a real one is)."""
        if t_due < self.t0:                            # recorded before the run's first moment: handed over at the start
            return
        d = now - t_due
        la = self.late
        la[0] += 1
        if d > 0:
            la[1] += d
            if d > la[2]:
                la[2] = d
            if d > 0.001:
                la[3] += 1
                if d > 0.01:
                    la[4] += 1
                    if d > 0.1:
                        la[5] += 1

    def bot_told(self, name):
        """(2.4) One of the simulator's own steps has just handed the bot something to work on (the exchange: an order's
        answer). The stretch is the bot's work after all, counted as a timer wake of this name (think.task_us, else
        timer_us)."""
        self.free = False
        self._told.append(name)

    def poll(self):
        """A running clock, the bot at work: the recorded messages that have arrived by now are handed over."""
        if self.stopping:
            return
        rp, now, n = self.services.replay, self.clock.now, 0
        while n < 5000:
            t = rp.peek()
            if t > now or t >= self.t_stop:
                break
            rp.step()
            self._late(t, now)
            n += 1
        self.batched += max(0, n - 1)

    def idle(self, timeout):
        self._in_idle = True                           # (the watchdog of think.stuck_s does not count the simulator's own waiting)
        try:
            self._idle(timeout)
        finally:
            self._in_idle = False
            self._turn_at = self._busy_from

    def runaway(self):
        """(2.4) think.runaway_s. The bot's loop has been at work this many REAL seconds without once waiting: it spins
        (`await asyncio.sleep(0)` in a loop). Under counted costs no simulated time would ever pass and the run would never
        end. From there to its next wait the work is counted as it comes: the real time it takes (times think.scale) moves
        the clock, and what is due by then is handed over between two turns of the loop, as on a running clock."""
        now = REAL_PERF()
        self._turn_at = now
        if self._run_from is None:
            if self._busy_from is None or now - self._busy_from < self.runaway_s:
                return
            self._run_from = now
            self.runaways += 1
            return
        took = now - self._run_from
        self._run_from = now
        self._run_real += took
        dt = took * self.scale
        if self.work is not None:
            self.work.append((self.clock.now, dt, "runaway"))
        self.clock.advance(dt)
        self.charged += dt
        self.runaway_total += dt
        self.pending_cost = 0.0                        # (the counted costs of this stretch are inside what was measured)
        if self.clock.now >= self.t_stop:
            self._finish()
        else:
            self.poll()

    def _idle(self, timeout):
        """The loop has nothing ready: count the work just done, then wait for what comes next and play it."""
        clock = self.clock
        self.idles += 1
        if self._busy_from is not None:
            took = REAL_PERF() - self._busy_from
            rc = self.real_cost.get(self._kind)
            if rc is None:
                rc = self.real_cost[self._kind] = [0.0, 0]
            rc[0] += took
            rc[1] += 1 if self._woke else 0            # (a message that only went onto a connection's own path woke nobody)
            fn = self.fit_n                            # (2.4) what this stretch worked through, for the per-message fit
            self._had = list(fn)                       # (the kinds of message in it: think.wake_us, once a stretch each)
            for k_ in self._had:
                fn["wake:" + k_] = 1
            if self._told or (self._kind == "timer" and not self.free):
                for nm in (self._told or self._timers or ("",)):   # (a timer wake by the task it woke: think.task_us)
                    key = "timer:" + nm if nm else "timer"
                    fn[key] = fn.get(key, 0) + 1
            if fn:
                A, b, ks = self.fit_A, self.fit_b, list(fn.items())
                cn = self.fit_cnt
                for k1, n1 in ks:
                    b[k1] = b.get(k1, 0.0) + n1 * took
                    cn[k1] = cn.get(k1, 0) + n1
                    for k2, n2 in ks:
                        A[(k1, k2)] = A.get((k1, k2), 0.0) + n1 * n2
                self.fit_rows += 1
                self.fit_n = {}
            if took > self.switch_s:                   # (2.4) longer than Python's switch interval: with a second thread of
                self.long_work[0] += 1                 # the bot's wanting to run, the real interpreter would have switched to
                self.long_work[1] = max(self.long_work[1], took)   # it part-way; here a piece of work runs whole
            if self.measured:
                self.pending_cost += max(0.0, took - self._run_real) * self.scale
        self._run_from, self._run_real = None, 0.0
        if self.frozen and not self.sub_loops:         # (the bot's own loop hung and it has no thread with a loop: nobody works)
            self._told, self._had, self._kind = [], [], "start"
            self.pending_cost = 0.0
        if self._told or (self._kind == "timer" and not self.free):    # the bot woke on one of its own timers and worked
            tu = self.task_cost                        # (or one of the simulator's steps handed it an order's answer: bot_told)
            if not tu:
                self.pending_cost += self.timer_cost
            else:                                      # (2.4) think.task_us: by the task each timer woke; timer_us for the rest
                names = self._told or self._timers
                self.pending_cost += sum(tu[n] for n in names if n in tu)
                if not names or any(n not in tu for n in names):
                    self.pending_cost += self.timer_cost
            if self._told:
                self._told = []
        if self._had:                                  # (2.4) think.wake_us: once for each kind of message the stretch worked through
            wc = self.wake_cost
            if wc:
                for k_ in self._had:
                    self.pending_cost += wc.get(k_, 0.0)
            self._had = []
        self.free = False
        if self.spin and self.pending_cost > self.switch_s:      # (2.4) a hung piece of the bot spins (below): a stretch of the
            self.pending_cost += int(self.pending_cost / self.switch_s) * self.spin * self.switch_s    # rest's work waits once more
        if self.pending_cost:                          # for the interpreter for every switch interval it lasts
            if not self.real:                          # (a running clock has counted the work already, by running)
                if self.work is not None:              # record.work_csv: this stretch of the bot's work, written down
                    self.work.append((clock.now, self.pending_cost, self._kind))
                clock.advance(self.pending_cost)
                self.charged += self.pending_cost
            self.pending_cost = 0.0
        if self.outside is not None and not self.stopping and self.outside.hold():
            self._busy_from = REAL_PERF()              # (2.0) a program outside is at work, or has just sent something: time
            return                                     # stands still (clock = "gateway"), and the loop takes what came in
        now = clock.now
        t_timer = self.loop.next_timer() if timeout is not None else INF
        if timeout is not None and t_timer == INF:
            t_timer = now + timeout
        t_ev = INF if self.stopping else self.services.replay.peek()
        if t_ev <= t_timer:
            if t_ev >= self.t_stop:
                self._finish()
            else:
                if self.wait_for(t_ev) is False:
                    self._busy_from = REAL_PERF()
                    return
                rp = self.services.replay
                now = clock.now
                rp.step()
                self._late(t_ev, now)
                self._kind = rp.last_kind
                self._woke = bool(self.loop._ready)
                if self.together:                      # what else is due by now goes over with it ([feeds] together)
                    n = 0
                    while n < 5000:
                        t_more = rp.peek()
                        if t_more > now:
                            break
                        rp.step()
                        self._late(t_more, now)
                        n += 1
                    self.batched += n
        elif t_timer < INF:
            if t_timer >= self.t_stop and not self.stopping:
                if self.wait_for(self.t_stop) is False:
                    self._busy_from = REAL_PERF()
                    return
                self._finish()
            else:
                if self.wait_for(t_timer) is False:
                    self._busy_from = REAL_PERF()
                    return
                self._kind = "timer"
                self._woke = True
                self._timers = self.loop.due_names(t_timer + self.loop._clock_resolution)
        else:
            self._finish()
        if self.note_every > 0 and ((self.idles & 0x3FF) == 0 or self.speed_now > 0):
            r = REAL_PERF()
            if r - self._last_note >= self.note_every:
                self._last_note = r
                if self.progress:
                    self.progress()
        if self.spin and not self.stopping and not self.real and self.loop.bot_due(clock.now + self.loop._clock_resolution):
            # (2.4) a piece of the bot hangs in a loop (hung) and takes the interpreter in turns with the rest of it. Python
            # hands its lock over every switch interval (5 ms): the rest of the bot, woken now, waits that long for it first
            head = self.spin * self.switch_s
            if self.work is not None:
                self.work.append((clock.now, head, "spin"))
            clock.advance(head)
            self.charged += head
            self.spin_total += head
        self._busy_from = REAL_PERF()

    def _finish(self):
        if not self.stopping:
            self._end_real = REAL_PERF()               # the real moment the run's last thing was played
        self.stopping = True
        if self.done is not None and not self.done.done():
            self.done.set_result(None)


# --------------------------------------------------------------------------------------------- the run's folder
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_embedded_strategy(bot_dir):
    return os.path.isfile(os.path.join(bot_dir, "strategy_main.py"))


def copy_bot(bot_dir, run_dir):
    """Copies the trading bot code into an isolated run folder (no config, no state, no logs, no key files).
    Supports POB's integrated flat layout (strategy_main.py + bot_*.py) with zero external folder dependency.
    Returns {file: sha256}."""
    hashes = {}
    if _is_embedded_strategy(bot_dir):
        src_main = os.path.join(bot_dir, "strategy_main.py")
        dst_main = os.path.join(run_dir, "main.py")
        os.makedirs(run_dir, exist_ok=True)
        shutil.copy2(src_main, dst_main)
        hashes["main.py"] = _sha(src_main)

        dst_bot_dir = os.path.join(run_dir, "bot")
        os.makedirs(dst_bot_dir, exist_ok=True)
        init_path = os.path.join(dst_bot_dir, "__init__.py")
        if not os.path.exists(init_path):
            open(init_path, "w", encoding="utf-8").close()
        hashes[os.path.normpath(os.path.join("bot", "__init__.py"))] = _sha(init_path)

        for f in sorted(os.listdir(bot_dir)):
            if not (f.startswith("bot_") and f.endswith(".py")):
                continue
            src = os.path.join(bot_dir, f)
            dst_name = f[4:]
            dst = os.path.join(dst_bot_dir, dst_name)
            shutil.copy2(src, dst)
            hashes[os.path.normpath(os.path.join("bot", dst_name))] = _sha(src)
        return hashes

    if not os.path.isfile(os.path.join(bot_dir, "main.py")):
        raise S.SettingsError(f"run.bot = {bot_dir!r}: no main.py or strategy_main.py there")
    for root, dirs, files in os.walk(bot_dir):
        dirs[:] = [d for d in dirs if d not in COPY_SKIP_DIRS and not d.startswith(".")]
        rel = os.path.relpath(root, bot_dir)
        for f in files:
            if f in COPY_SKIP_FILES or f.endswith((".pyc", ".log", ".zip", ".csv", ".parquet", ".so.bak")):
                continue
            if not f.endswith((".py", ".html", ".js", ".css", ".json", ".toml", ".txt", ".md", ".so", ".pyd")):
                continue
            src = os.path.join(root, f)
            dst = os.path.join(run_dir, rel, f) if rel != "." else os.path.join(run_dir, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            if f.endswith(".py"):
                hashes[os.path.normpath(os.path.join(rel, f))] = _sha(src)
    return hashes


CHAIN_KEYS = (("polygon_wss_url", "socket"), ("polygon_rpc_url", "http"))


def chain_addresses(cfg, base, conf):
    """(2.4) [chainlink] socket: the bot's two addresses of a Polygon node in the run's copy of its config. Yours are never
    kept: an entry that had one gets the simulator's made-up address (chainfeed.STAND_IN_*), so the bot opens its chain
    socket and the simulator answers it. -> what was done, in words, for the run's record (no address in it)."""
    import sim_exchange as CF
    mode = str((cfg.get("chainlink") or {}).get("socket", "auto"))
    had = base.get("chainlink") if isinstance(base.get("chainlink"), dict) else None
    said = {}
    for key, what in CHAIN_KEYS:
        stand = CF.STAND_IN_WSS if what == "socket" else CF.STAND_IN_RPC
        there = had is not None and key in had
        was_set = bool(there and str(had.get(key) or "").strip())
        if mode == "on" or (mode == "auto" and was_set):
            S.set_dotted(conf, "chainlink." + key, stand)
            said[what] = ("your config names one: a made-up address stands in for it" if was_set
                          else "your config names none: the made-up address was put in (chainlink.socket = \"on\")")
        elif mode == "off":
            S.set_dotted(conf, "chainlink." + key, "")
            said[what] = "emptied (chainlink.socket = \"off\"): the bot does not connect"
        elif there:
            said[what] = "your config leaves it empty: the bot does not connect"
        else:
            said[what] = "your config has no such entry: the bot's own code decides (a public node's address, answered here)"
    chain_addresses.said = said                                # (for the run's record: sim.chain_report)
    return said


def build_config(cfg, bot_dir):
    embedded_cfg = os.path.join(bot_dir, "strategy_config.json")
    default_src = embedded_cfg if (_is_embedded_strategy(bot_dir) and os.path.isfile(embedded_cfg)) else os.path.join(bot_dir, "config.json")
    src = cfg["run"]["config"] or default_src
    base = {}
    if os.path.exists(src):
        try:
            base = json.load(open(src, encoding="utf-8"))
        except Exception as e:
            raise S.SettingsError(f"{src}: not readable as JSON ({e})")
    conf = S.blank_secrets(base)
    chain_addresses(cfg, base, conf)
    b = cfg["bot"]
    tf = int(b["timeframe"])
    asset = str(b["symbol"]).upper().replace("USDT", "").replace("USD", "")
    S.set_dotted(conf, "mode", "hybrid" if b["live"] else "paper")
    S.set_dotted(conf, "private_key", T.made_up_key(cfg["run"]["seed"]) if (b["live"] or b["key_in_paper"]) else "")
    S.set_dotted(conf, "paper_balance_usd", float(cfg["cycles"]["start"] if cfg["cycles"]["enabled"] else b["paper_balance"]))
    S.set_dotted(conf, "trading.candle_window_minutes", tf)
    S.set_dotted(conf, "trading.symbol", str(b["symbol"]).upper())
    S.set_dotted(conf, "polymarket.series_id", SERIES.get((asset, tf), SERIES[("BTC", tf)]))
    S.set_dotted(conf, "polymarket.series_slug", "")
    S.set_dotted(conf, "polymarket.auto_select_latest", True)
    for k, v in (b["set"] or {}).items():
        leaf = k.split(".")[-1]                       # a text under a key-like name, or a number that names someone: not taken
        if S.is_secret_name(leaf) and k != "live.order_signer" and (isinstance(v, str) or S.is_ident_name(leaf)):
            raise S.SettingsError(f"bot.set: '{k}' looks like a key or an address; the simulator takes none")
        S.set_dotted(conf, k, v)
    for k, v in (b["force"] or {}).items():
        S.set_dotted(conf, k, v)
    if b.get("telegram"):                              # the bot's Telegram on, with a made-up token: its messages reach the stand-in only
        S.set_dotted(conf, "telegram.enabled", True)
        S.set_dotted(conf, "telegram.bot_token", "0:made-up-token-of-the-simulator")
    return conf


# --------------------------------------------------------------------------------------------- the record
def _scalar(v):
    return v is None or isinstance(v, (str, int, float, bool))


def _first(t, *names):
    for n in names:
        v = t.get(n)
        if v not in (None, ""):
            return v
    return ""


def write_trades(path, trades):
    """Every bet with the bot's own fields, and in front the columns its trades export has (so the switch lab reads it)."""
    front = ["market_slug", "market_id", "side", "opened_by", "entry_price", "amount_usd", "shares", "exit", "open_price",
             "close_price", "profit_loss", "resolution", "strike_source", "mode", "entry_time", "close_time",
             "paper_entry_price", "live_entry_price", "paper_amount_usd", "live_amount_usd", "paper_profit_loss",
             "live_profit_loss", "live_status", "copy_status", "paper_opened", "paper_closed"]
    keys = []
    for t in trades:
        for k, v in t.items():
            if _scalar(v) and k not in keys and k not in front:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(front + keys)
        for t in trades:
            row = {
                "market_slug": t.get("market_slug"), "market_id": t.get("market_id"), "side": t.get("side"),
                "opened_by": _kind(t),
                "entry_price": _first(t, "paper_entry_price", "entry_price"),
                "amount_usd": _first(t, "paper_amount", "paper_amount_usd", "amount_usd"),
                "shares": _first(t, "paper_shares", "shares"),
                "exit": str(_first(t, "exit", "exit_reason", "status")).upper(),
                "open_price": _first(t, "open_price", "strike_price"), "close_price": _first(t, "close_price", "paper_close_price"),
                "profit_loss": _first(t, "paper_profit_loss", "profit_loss"), "resolution": t.get("resolution"),
                "strike_source": t.get("strike_source"), "mode": t.get("mode"),
                "entry_time": _first(t, "paper_entry_time", "entry_time"), "close_time": _first(t, "paper_closed_time", "close_time"),
                "paper_entry_price": _first(t, "paper_entry_price", "entry_price"), "live_entry_price": t.get("live_entry_price"),
                "paper_amount_usd": _first(t, "paper_amount", "paper_amount_usd", "amount_usd"),
                "live_amount_usd": _first(t, "live_amount", "live_amount_usd"),
                "paper_profit_loss": _first(t, "paper_profit_loss", "profit_loss"), "live_profit_loss": t.get("live_profit_loss"),
                "live_status": t.get("live_status"), "copy_status": t.get("copy_status"),
                "paper_opened": _first(t, "paper_entry_time", "entry_time"), "paper_closed": _first(t, "paper_closed_time", "close_time"),
            }
            w.writerow([row.get(k, "") if row.get(k) is not None else "" for k in front] + [t.get(k, "") if t.get(k) is not None else "" for k in keys])


def _kind(t):
    k = str(_first(t, "opened_by", "kind") or "regular").lower()
    return {"regular": "EV", "ev": "EV", "longshot": "LONGSHOT", "ls_maker": "LONGSHOT_MAKER", "ls_engine": "LONGSHOT_ENGINE"}.get(k, k.upper())


def _num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _cores():
    try:
        return len(os.sched_getaffinity(0))            # 1 when it was given a core of its own (sim_many.py --pin)
    except AttributeError:
        return os.cpu_count() or 1


def chain_report(sim):
    """(2.4) The chain's price feed in this run: the bot's node addresses (in words), where the answers came from, what
    the bot asked the node and what it was sent."""
    import numpy as np
    svc = sim.services
    out = {"the_bots_node_addresses": dict(getattr(chain_addresses, "said", None) or {}),
           "setting": str((sim.cfg.get("chainlink") or {}).get("socket", "auto"))}
    if svc is None or svc.chain is None:
        out["used"] = False
        return out
    cf, st = svc.chain, svc.chain_stats
    a, b = int(np.searchsorted(cf.tb, sim.t0, side="left")), int(np.searchsorted(cf.tb, sim.t_stop, side="right"))
    gaps = np.diff(cf.tb[a:b]) if b - a > 1 else np.zeros(0)
    out.update({"used": True, "answers_from": cf.where, "answers_in_the_run": int(b - a),
                "seconds_between_answers": ({"typical": round(float(np.median(gaps)), 1), "shortest": round(float(gaps.min()), 1),
                                             "longest": round(float(gaps.max()), 1)} if len(gaps) else None),
                "sockets_opened": int(st["sockets_opened"]), "requests": int(st["requests"]), "over_http": int(st["http_requests"]),
                "calls_by_name": dict(sorted(cf.calls.items())), "subscriptions": int(st["subscriptions"]),
                "logs_sent": int(st["logs_sent"]), "logs_a_subscription_did_not_take": int(st["logs_a_filter_did_not_take"]),
                "methods_not_answered": int(st["methods_not_answered"])})
    if st["subscriptions"] and not st["logs_sent"] and st["logs_a_filter_did_not_take"]:
        out["note"] = ("the bot subscribed to logs and not one of the feed's answers matched its filter: the filter names "
                       "another address or another topic than the feed's AnswerUpdated logs carry (SIM.md: the chain's price feed)")
    return out


def hung_report(sim):
    """(2.4) think.stuck_s / think.runaway_s: what of the bot hung, when and where; loops of the bot's that spun."""
    out = {}
    if sim.hung:
        out["hung"] = list(sim.hung)
        if sim.spin_total:
            out["simulated_s_the_rest_of_the_bot_waited_for_the_interpreter"] = round(sim.spin_total, 3)
    if sim.runaways:
        out["loops_that_spun_without_waiting"] = {
            "stretches": int(sim.runaways), "simulated_s_counted_as_it_came": round(sim.runaway_total, 3),
            "what": "the bot's loop worked longer than think.runaway_s real seconds without once waiting: from there to its next wait "
                    "its work was counted as it came (its real time times think.scale), so those stretches do not repeat to the digit"}
    return out or None


def died_report(sim):
    try:
        import gc
        gc.collect()                                   # (asyncio reports an error nobody took when the task is let go of)
    except Exception:
        pass
    return sim.died_report()


def work_fit(sim):
    """(2.4) What one message of each kind costs the bot here, in millionths of a second: the least-squares answer to
    `a stretch's real time = the sum over kinds of (messages of that kind in it) x (that kind's cost)`, over every stretch
    of the bot's work in the run. Kinds: binance, book, kline, oracle (a message's first copy), binance_copy, book_copy
    (a further copy of a message the bot already has), book_top (a top-of-book message), timer (a wake by one of the
    bot's own timers: timer:<the task it woke>), wake:<kind> (once for a stretch with at least one message of the kind).
    -> (costs, how many of each there were, kinds that always came in the same stretches and so cannot be told apart,
    stretches)."""
    kinds = sorted(sim.fit_b)
    if not kinds:
        return {}, {}, [], 0
    import numpy as np
    A = np.array([[sim.fit_A.get((a, b), 0.0) for b in kinds] for a in kinds], dtype=np.float64)
    y = np.array([sim.fit_b[k] for k in kinds], dtype=np.float64)
    c, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-10)
    tied = []
    for i, a in enumerate(kinds):
        for j in range(i + 1, len(kinds)):
            if A[i, i] > 0 and A[j, j] > 0 and A[i, j] * A[i, j] >= 0.999 * A[i, i] * A[j, j]:
                tied.append([a, kinds[j]])
    return ({k: round(1e6 * float(v), 1) for k, v in zip(kinds, c)}, {k: int(sim.fit_cnt.get(k, 0)) for k in kinds}, tied,
            int(sim.fit_rows))


def clock_report(sim, wall):
    """How the run's time was kept: what was played, how the waiting and the bot's own work were counted, whether the
    pace asked for was held, and how late the recorded messages reached the bot."""
    la, mode = sim.late, sim.cfg["think"]["mode"]
    work = sum(v[0] for v in sim.real_cost.values())
    passed = sim.clock.now - sim.t0
    svc = sim.services
    rp = svc.replay if svc is not None else None
    fed, read, to_closed = sim.wire
    unread = sum(sum(1 for x in ws._q if x.__class__ is str) for ws in sim.all_ws)     # (messages: a ping or a pong is none)
    # nothing was skipped when (1) no recorded message due before the run's last moment is still waiting to be played,
    # and (2) every message handed to one of the bot's sockets was read by the bot or is still in a socket it has open
    left = bool(rp is not None and rp.peek() < min(sim.clock.now, sim.t_stop) - 1e-6)
    kept = sim.store.info.get("kept") or {}
    out = {
        "every_message_played": bool(rp is not None and not left and fed == read + unread),
        "recorded_messages_played": int(rp.fired) if rp is not None else 0,
        "handed_to_the_bots_sockets": int(fed), "read_by_the_bot": int(read),
        "unread_at_the_end": int(unread),              # in a socket when the run ended (or when the bot closed it)
        "sent_to_a_socket_the_bot_had_closed": int(to_closed),
        "found_no_socket_open": dict(svc.unheard) if svc is not None else {},   # as for real: the bot was not connected, or had let go
        "books_asked_for_before_the_data_begins": dict(svc.early) if svc is not None else {},
        "book_changes_reach_the_bot_as": ("Polymarket's own mix: a whole book when the bot asks and after a trade, price_change messages between"
                                          if str(sim.cfg["feeds"].get("book_as")) != "books" else "a whole book at every change"),
        "book_rows_that_changed_no_price_kept": int(svc.unchanged) if svc is not None else 0,
        "book_changes_per": (str(sim.cfg["feeds"].get("changes_per", "token")) + (": one message per change with its mirror on the other outcome, "
                             "one counter per market" if str(sim.cfg["feeds"].get("changes_per", "token")).lower() == "market"
                             else ": each token's recording sends its own messages, a counter per token")),
        "price_change_messages_lost": int(getattr(svc, "lost_n", 0)) if svc is not None else 0,
        # (2.4) threads of the bot's that have an event loop of their own, run on the simulated clock (clock.py SubLoop)
        "threads_with_a_loop_of_their_own": ({"threads": list(getattr(sim, "sim_threads", [])), "loops_made": len(getattr(sim, "sub_loops", [])),
                                              "hand_overs_to_the_main_loop": int(getattr(sim, "hops", 0)),
                                              "pieces_of_work_longer_than_pythons_switch_interval_here": {
                                                  "switch_interval_ms": round(1e3 * sim.switch_s, 3), "pieces": int(sim.long_work[0]),
                                                  "longest_ms": round(1e3 * sim.long_work[1], 3)},
                                              "ended_on_an_error": list(getattr(sim, "thread_errors", []))}
                                             if getattr(sim, "sub_loops", None) else None),
        "feed_audit": ({"book_messages_looked_at": int(svc.audit_n), "the_two_books_were_not_mirrors": int(svc.audit_bad)}
                       if svc is not None and getattr(svc, "audit", False) else None),
        "waiting": ("real time: nothing sped up" if sim.speed == 1 else f"{sim.speed:g} times faster than real time" if sim.speed > 0
                    else "no wall time (flat out)")
        + ("" if sim.warm_speed is None else " from --from on; the warm-up before it "
           + ("in real time" if sim.warm_speed == 1 else f"{sim.warm_speed:g} times faster than real time" if sim.warm_speed > 0
              else "in no wall time (flat out)"))
        + ("" if len([g for g in sim.paces if g["why"] in ("the plan", "changed while it ran")]) == 0
           else "; the pace was changed on the way (paces)"),
        "bots_work": {"fixed": "counted at the fixed costs of [think]: the same on any machine",
                      "measured": "counted at the real time it took here, times think.scale",
                      "real": "the clock ran with the real one while the bot worked", "zero": "not counted"}.get(mode, mode),
        "speed_asked": sim.speed, "times_real": round(passed / max(wall - sim.paused_s, 1e-9), 2),
        "bot_work_s": round(work, 3), "bot_work_share_of_wall": round(work / max(wall, 1e-9), 3), "waited_s": round(sim.waited, 3),
        # (2.4) what the bot's work was counted as on the simulated clock, beside what its code really took here (bot_work_s)
        "bot_work_counted_s": round(sim.charged, 3),
        "cores_this_run_could_use": _cores(),
        "messages_played_by_feed": dict(sim.services.replay.by) if sim.services is not None else {},
        "data_as_prepared": {
            "book_channel": sim.store.info.get("book_channel"),
            "book_prices_kept_per_side": ("every one recorded" + (f" (up to {kept['book_levels_deepest']})" if kept.get("book_levels_deepest") else "")
                                          if kept and not kept.get("levels") else kept.get("levels") or sim.store.info.get("levels")),
            "book_numbers": "8-byte" if kept.get("numbers") == 8 else "4-byte (7 digits)",
            "book_rows": ("every row of the files" if kept and kept.get("lead_min") is None and kept.get("tail_min") is None
                          else f"from {kept.get('lead_min')} minutes before a market opens to {kept.get('tail_min')} after it ends" if kept
                          else "from 20 minutes before a market opens to 20 after it ends"),
            "binance_best_bid_ask": ("not in the data" if not sim.store.info.get("days") or not any(
                                        sim.store.has_day("binance_q", d) for d in sim.store.info.get("days", []))
                                     else ("every message" if kept.get("quotes") == "all" else "only where a price changed")
                                     + (", with the sizes" if kept.get("quote_sizes") else ", sizes not recorded (the bot is sent 1)")),
            "candles": "made from the recorded trades, sent as Binance sends them",
            "prepared_by": "1.6 or later" if kept else "a version before 1.6 (25 prices a side, 4-byte, best bid/ask only where a price changed)"},
        "messages": la[0], "late_ms_average": round(1000.0 * la[1] / max(1, la[0]), 4), "late_ms_worst": round(1000.0 * la[2], 3),
        "late_over_1ms": la[3], "late_over_10ms": la[4], "late_over_100ms": la[5],
    }
    r_end = getattr(sim, "_end_real", None) or REAL_PERF()
    sim._close(sim.clock.now, r_end)                   # the last stretch at one pace ends here
    paced = [g for g in sim.paces if g["speed"] > 0 and g.get("simulated_s", 0.0) > 0]
    if sim.warm_speed is not None:                     # (the warm-up at a pace of its own is not the run's pace)
        paced = [g for g in paced if g["from"] >= sim.t_start - 1e-9]
    if paced:                                          # a run that falls behind its pace makes the same bets: it only takes longer
        out.update(pace_held=all(g["held"] for g in paced), worst_behind_pace_s=round(max(g["worst"] for g in paced), 3),
                   behind_pace_at_end_s=round(paced[-1]["behind_s"], 3))
    out["paces"] = [{"from": iso(g["from"], ms=True), "speed": g["speed"], "why": g["why"], "simulated_s": round(g.get("simulated_s", 0.0), 3),
                     "real_s": round(g.get("wall_s", 0.0), 3),
                     "times_real": round(g.get("simulated_s", 0.0) / max(g.get("wall_s", 0.0), 1e-9), 2) if g.get("wall_s", 0.0) > 0.0005 else None,
                     "held": g.get("held")} for g in sim.paces]
    if sim.paused_s or sim.ctl_notes:                  # the dial was used while it ran
        out.update(paused_real_s=round(sim.paused_s, 3),
                   dial=[dict(n, at=iso(n["at"], ms=True)) for n in sim.ctl_notes])
    if sim.warm_speed is not None and sim._wall_warm is not None:      # run.warmup_speed: the two parts told apart
        after = max(1e-9, r_end - sim._wall_warm - (sim.paused_s - sim._paused_warm))      # (a pause is not counted)
        out.update(from_start_on_s=round(sim.clock.now - sim.t_start, 3), from_start_on_wall_s=round(after, 3),
                   from_start_on_times_real=round((sim.clock.now - sim.t_start) / after, 3))
    if sim.real:                                       # speed 1: next to nothing; the rest of the time passed by itself
        out["clock_moved_by_hand_s"] = round(sim.clock.moved - sim._moved_warm, 6)
        if sim.warm_speed is not None:
            out["clock_moved_by_hand_in_the_warm_up_s"] = round(sim._moved_warm, 6)
    return out


def summarize(sim, main, trades, wall, extra):
    closed = [t for t in trades if str(t.get("status", "")).upper() not in ("OPEN",)]
    reg = [t for t in closed if _kind(t) == "EV"]

    def block(rows, pl_key, amt_key, alt_pl=None, alt_amt=None):
        n = won = 0
        staked = pl = 0.0
        for t in rows:
            p = _num(t.get(pl_key))
            a = _num(t.get(amt_key))
            if p is None and alt_pl:
                p = _num(t.get(alt_pl))
            if a is None and alt_amt:
                a = _num(t.get(alt_amt))
            if p is None or not a:
                continue
            n += 1
            won += p > 0
            staked += a
            pl += p
        return {"bets": n, "won": won, "staked": round(staked, 2), "result": round(pl, 2),
                "per_dollar": round(pl / staked, 4) if staked else None}

    live_rows = [t for t in closed if str(t.get("live_status", "")).upper() in ("FILLED", "FILLING") and _num(t.get("live_amount"))]
    gaps = []
    for t in live_rows:
        a, b = _num(t.get("live_entry_price")), _num(_first(t, "paper_entry_price", "entry_price"))
        if a and b:
            gaps.append(a - b)
    ex = sim.exchange
    days = max(1e-9, (sim.t_end - sim.t_start) / 86400.0)
    start_live = float(sim.cfg["cycles"]["start"] if sim.cfg["cycles"]["enabled"] else sim.cfg["bot"]["live_balance"])
    held = [o for o in ex.orders.values() if o.t_match is not None and o.t_answer is not None]
    ans = sorted((o.t_answer - o.t_send) * 1000.0 for o in held)
    fak = [o for o in held if o.price > float(sim.cfg["latency"]["wait_low_price"])]      # the regular bets' orders, any type
    first, again = [o for o in fak if not o.again], [o for o in fak if o.again]
    moved = [100.0 * ((o.px_match - o.px_send) if o.side == "BUY" else (o.px_send - o.px_match))
             for o in held if o.px_send is not None and o.px_match is not None]
    work = {k: round(1e6 * v[0] / v[1], 1) for k, v in sorted(sim.real_cost.items()) if v[1]}
    against = []                                       # bets the bot settled one way while the recorded market ended the other
    for t in closed:
        m = sim.store.by_slug.get(str(t.get("market_slug") or ""))
        w, mine = (ex.winner(m) if m is not None else None), str(t.get("winning_outcome") or "").upper()
        if w and mine in ("UP", "DOWN") and mine != w:
            against.append(m.slug)
    out = {
        "name": sim.cfg["run"]["name"], "from": iso(sim.t_start), "to": iso(sim.t_end), "days": round(days, 4),
        "timeframe": int(sim.cfg["bot"]["timeframe"]), "seed": sim.seed, "parts_off": S.parts_off(sim.cfg),
        "paper": dict(block(closed, "paper_profit_loss", "paper_amount", "profit_loss", "amount_usd"),
                      balance=round(float(main.state.get("paper_balance", 0.0)), 2),
                      regular=block(reg, "paper_profit_loss", "paper_amount", "profit_loss", "amount_usd")),
        "live": dict(block(live_rows, "live_profit_loss", "live_amount"), simulated=bool(sim.cfg["bot"]["live"]),
                     regular=block([t for t in live_rows if _kind(t) == "EV"], "live_profit_loss", "live_amount"),
                     wallet=round(ex.cash, 2), equity=round(ex.equity(), 2), fees=round(ex.stats["fees"], 4),
                     wallet_result=round(ex.equity() + ex.withdrawn - ex.deposited - start_live, 2),
                     answer_ms_median=round(ans[len(ans) // 2], 1) if ans else None,
                     answer_ms_9_in_10_under=round(ans[min(len(ans) - 1, int(0.9 * len(ans)))], 1) if ans else None,
                     first_orders_filled=[sum(1 for o in first if o.filled > 0), len(first)],
                     again_orders_filled=[sum(1 for o in again if o.filled > 0), len(again)],
                     price_moved_while_held_cents=round(sum(moved) / len(moved), 3) if moved else None,
                     paid_over_paper_cents=round(100 * sum(gaps) / len(gaps), 3) if gaps else None,
                     orders=ex.stats["orders"], taker_fills=ex.stats["taker_fills"], maker_fills=ex.stats["maker_fills"],
                     no_match=ex.stats["no_match"], refused=ex.stats["refused"],
                     turned_away_by_an_outage_or_a_limit=ex.stats["turned_away"], failed_on_the_chain=ex.stats["failed_on_chain"]),
        **({"kit_feeds": sim.kit_feeds.report()} if getattr(sim, "kit_feeds", None) is not None else {}),
        "world": dict(sim.world.report(), trade_records=len(ex.records),
                      orders_in_several_records=sum(1 for o in ex.orders.values() if len({r["t"] for r in o.recs}) < len(o.recs)),
                      messages_about_the_bots_own_orders=sim.services.own_msgs,
                      makers_pulled_back=sum(1 for log in ex.shown.values() for e in log if e[1] == "pull")),
        "inputs": dict(sim.services.inp.report({"Binance": float(sim.cfg["feeds"]["binance_ms"]),
                                                "Polymarket books": float(sim.cfg["feeds"]["book_ms"]),
                                                "settlement price": float(sim.cfg["feeds"]["oracle_ms"])}),
                       **({"copies_on_a_path_of_their_own": {k: {"arrived_first": v[0], "arrived_after_another_copy": v[1]}
                                                              for k, v in sorted(sim.services.copies.items())}}
                          if sim.services.copies else {}),
                       # (2.4) the market channel's other events that were sent (tick_size_change, new_market, market_resolved)
                       **({"market_events": dict(sorted(sim.services.feed_events.items()))} if sim.services.feed_events else {})),
        "open_at_end": len(trades) - len(closed),
        "chain": chain_report(sim),
        # (2.4) a bot that hangs (think.stuck_s) and tasks of the bot's that died on an error nobody took
        "hung": hung_report(sim),
        "tasks_that_died": died_report(sim),
        "settled_against_the_market": {"bets": len(against), "markets": sorted(set(against))[:20]},
        "clock": clock_report(sim, wall),
        "speed": {"wall_s": round(wall, 2), "simulated_s": round(sim.clock.now - sim.t0, 1),
                  "times_real": round((sim.clock.now - sim.t0) / max(wall, 1e-9), 1), "messages": sim.services.replay.fired,
                  "messages_handed_over_with_another": sim.batched,
                  "bot_work_us_here": work,
                  # (2.4) how many stretches of work each number is the average of (sim_calibrate.py --think weighs by it)
                  "bot_work_stretches_here": {k: int(v[1]) for k, v in sorted(sim.real_cost.items()) if v[1]},
                  # ... and per MESSAGE (work_fit): what sim_calibrate.py --think makes a [think] block from
                  "bot_work_per_message_us_here": dict(zip(("us", "how_many", "kinds_always_together", "stretches"), work_fit(sim)))},
        "network_tries": len(sim.guard.tries), "unanswered_requests": int(sum(sim.services.unknown.values())),
    }
    out.update(extra)
    return out


# --------------------------------------------------------------------------------------------- the run
def run_loop(sim, loop, coro):
    """Runs the run's own coroutine on the simulated loop to its end. (2.4) When the watchdog's BotHung comes up out of the
    loop, the bot's own loop has hung (think.stuck_s): it is written down, everything of the bot's on the loop is dropped,
    and the loop is run on, for the simulated world and the bot's threads, to the run's end."""
    task = loop.create_task(coro)
    try:
        while True:
            try:
                return loop.run_until_complete(task)
            except BotHung:
                if task.done():                        # (it hung inside its own start-up: there is nothing to run on)
                    if sim.hang_landed("start"):
                        raise RuntimeError("the bot hung in its own start-up (think.stuck_s): " + sim.hung[-1]["where"]) from None
                    raise
                if not sim.hang_landed() and not sim.hung:       # (not the watchdog's)
                    raise
    finally:
        sim._turn_at = None                            # (the loop is over: what follows is the simulator's own writing)
        kf = getattr(sim, "kit_feeds", None)
        if kf is not None:                             # (2.4) the collector's stand-in: its snapshot file goes with the run
            kf.close(remove=True)


def kit_feeds_begin(sim):
    """(2.4) [kits] feeds_record: the sizing kit's collector, stood in for by its own record played back (kitfeeds.py)."""
    kc = sim.cfg.get("kits") or {}
    folder = str(kc.get("feeds_record") or "").strip()
    sim.kit_feeds = None
    if not folder:
        return
    raise S.SettingsError("kits.feeds_record is not included in standalone POB")
    try:
        rec = KF.Record(os.path.expanduser(folder), float(kc.get("feeds_phase_s", 0.0) or 0.0), float(kc.get("feeds_max_gap_s", 0.0) or 0.0),
                        start=sim.t0)
    except KF.FeedsError as e:
        raise S.SettingsError(f"kits.feeds_record: {e}")
    sim.kit_feeds = KF.Collector(sim, rec)
    sim.kit_feeds.begin()


async def _main(sim, main, rec):
    loop = asyncio.get_running_loop()
    sim.loop = loop
    sim.done = loop.create_future()
    sim.exchange = Exchange(sim)
    sim.world.start()
    sim.services.start(sim.t0)
    kit_feeds_begin(sim)
    cyc = sim.cfg["cycles"]
    if cyc["enabled"]:
        sim.exchange.cash = float(cyc["start"])
    life = main.lifespan
    if inspect.isasyncgenfunction(life):
        life = contextlib.asynccontextmanager(life)
    ctx = life(main.app)
    await ctx.__aenter__()
    # the bot starts a fresh state at its own 1000: the run's starting paper balance is put in here
    main.state["paper_balance"] = float(cyc["start"] if cyc["enabled"] else sim.cfg["bot"]["paper_balance"])
    if sim.cfg["bot"].get("telegram"):                 # one made-up subscriber, so the bot has someone to send to
        main.state["telegram_subscribers"] = [{"chat_id": 1, "username": "sim", "first_name": "sim"}]

    def press(coro_fn, what):
        if sim.frozen:                                 # (2.4) the bot hung: its buttons answer nobody
            rec["notes"].append(f"{what}: the bot had hung (think.stuck_s): the button was not pressed")
            return

        async def go():
            try:
                await coro_fn()
            except Exception as e:
                rec["notes"].append(f"{what}: {type(e).__name__}: {e}")
        asyncio.ensure_future(go())._sim_bot = True    # (the bot's own code runs inside it)

    if sim.cfg["bot"]["start_trading"]:
        loop.call_at(sim.t_start, press, main.start_trading, "start")
    loop.call_at(sim.t_end, press, main.stop_trading, "stop")

    def paper_equity():
        st = main.state
        eq = float(st.get("paper_balance", 0.0))
        for t in st.get("active_trades", []):
            if str(t.get("status", "")).upper() == "OPEN":
                eq += _num(_first(t, "paper_amount", "paper_amount_usd", "amount_usd")) or 0.0
        return eq

    async def recorder():
        start, peak, floor = float(cyc["start"]), float(cyc["start"]) * float(cyc["peak_x"]), float(cyc["start"]) * float(cyc["floor_x"])
        step = float(cyc["check_s"]) if cyc["enabled"] else 60.0
        last_row = 0.0
        while True:
            await asyncio.sleep(step)
            sim.free = True                                # (2.4) the simulator's own look at the run: not the bot's work
            now = sim.clock.now
            pe, le = paper_equity(), sim.exchange.equity()
            if cyc["enabled"] and sim.t_start <= now < sim.t_end:
                if pe >= peak:
                    take = min(pe - start, float(main.state.get("paper_balance", 0.0)))
                    if take > 0:
                        main.state["paper_balance"] = float(main.state["paper_balance"]) - take
                        rec["cycles"].append((now, "paper", "withdraw", round(take, 2)))
                elif pe < floor:
                    main.state["paper_balance"] = float(main.state.get("paper_balance", 0.0)) + (start - pe)
                    rec["cycles"].append((now, "paper", "blown", round(start - pe, 2)))
                if sim.cfg["bot"]["live"]:
                    if le >= peak:
                        take = min(le - start, sim.exchange.cash)
                        if take > 0:
                            sim.exchange.cash -= take
                            sim.exchange.withdrawn += take
                            rec["cycles"].append((now, "live", "withdraw", round(take, 2)))
                    elif le < floor:
                        sim.exchange.cash += start - le
                        sim.exchange.deposited += start - le
                        rec["cycles"].append((now, "live", "blown", round(start - le, 2)))
            if now - last_row >= 60.0:
                last_row = now
                rec["equity"].append((now, round(paper_equity(), 4), round(sim.exchange.equity(), 4), round(sim.exchange.cash, 4),
                                      len(main.state.get("active_trades", []))))

    rtask = asyncio.ensure_future(recorder())
    stask = asyncio.ensure_future(sim.seam.run()) if (sim.seam is not None and sim.seam.switches) else None
    htask = None
    if sim.cfg["withdrawals"]["enabled"]:              # the hand at the wallet (withdraw.py)
        from sim_exchange import Hand
        rec["hand"] = Hand(sim, main, rec)
        htask = asyncio.ensure_future(rec["hand"].run())
    await sim.done
    rtask.cancel()
    if htask is not None:
        htask.cancel()
    if stask is not None:
        stask.cancel()
    rec["final_trades"] = [dict(t) for t in list(main.state.get("trade_history", [])) + list(main.state.get("active_trades", []))]
    if sim.frozen:                                     # (2.4) the bot hung: it does not shut down, and its tasks are left as they are
        rec["notes"].append("shutdown: the bot had hung (think.stuck_s): it was not shut down")
    else:
        try:
            await asyncio.wait_for(ctx.__aexit__(None, None, None), timeout=30.0)
        except Exception as e:
            rec["notes"].append(f"shutdown: {type(e).__name__}: {e}")
    rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    if sim.frozen:
        rest = leave_be(rest)
    for t in rest:
        t.cancel()
    sim.stopping = True
    await asyncio.gather(*rest, return_exceptions=True)


class Stage:
    """Puts in place what a program needs to run on recorded data, and takes it out again: the clock, the network guard,
    the stand-ins for the network libraries, simulated time.sleep, the order sender's stand-in. run() uses it for the
    bot, sim_program.py for any other program."""

    def __init__(self, sim):
        self.sim = sim
        self.net = Installed(sim)
        self._sleep = None

    def start(self):
        sim = self.sim
        os.environ["TZ"] = "UTC"
        if hasattr(time, "tzset"):
            time.tzset()
        random.seed(sim.seed)                           # the program's own random draws repeat too
        sim.clock.start()
        sim.guard.start()
        self.net.start()
        self._sleep = time.sleep
        time.sleep = sim.bridge.sleep
        sys.modules["rust_clob"] = T.rust_module(sim)
        self._threads_start()
        if sim.stuck_s > 0:                            # (2.4) think.stuck_s: a bot that hangs. While a hung piece is being stopped,
            import builtins                            # a file it opens for writing on its way out is refused (sim.gone)
            import io
            real_open = builtins.open

            def guarded_open(file, mode="r", *a, **k):
                if sim._hang is not None and any(c in str(mode) for c in "wax+"):
                    sim.gone()
                return real_open(file, mode, *a, **k)
            builtins.open = io.open = guarded_open
            self._undo_threads.append(lambda: (setattr(builtins, "open", real_open), setattr(io, "open", real_open)))
        sim.watch_start()

    def _threads_start(self):
        """(2.4) A second event loop in a thread of the bot's own. asyncio.new_event_loop() gives a SubLoop, and a thread that
        is started with such a loop among its arguments is run on the simulator's loop (its other threads stay real: they
        only write files). Thread.is_alive and join answer for it."""
        import threading
        sim = self.sim
        self._undo_threads = []

        def swap(obj, name, new):
            old = getattr(obj, name)
            setattr(obj, name, new)
            self._undo_threads.append(lambda: setattr(obj, name, old))
        r_new, r_set = asyncio.new_event_loop, asyncio.set_event_loop

        def new_event_loop():
            if getattr(sim, "loop", None) is None or sim.stopping or threading.get_ident() != sim.bridge.thread:
                return r_new()                         # (a real thread of the bot's: a real loop, as before)
            loop = SubLoop(sim)
            sim.sub_loops.append(loop)
            return loop

        def set_event_loop(loop):
            if isinstance(loop, SubLoop):              # (the thread it is set for is run on the simulator's own thread)
                return None
            return r_set(loop)
        swap(asyncio, "new_event_loop", new_event_loop)
        swap(asyncio, "set_event_loop", set_event_loop)
        try:
            import asyncio.events as _ev
            swap(_ev, "new_event_loop", new_event_loop)
            swap(_ev, "set_event_loop", set_event_loop)
        except Exception:
            pass
        Thread = threading.Thread
        r_start, r_alive, r_join = Thread.start, Thread.is_alive, Thread.join

        def start(th):
            given = tuple(getattr(th, "_args", None) or ()) + tuple((getattr(th, "_kwargs", None) or {}).values())
            if not any(isinstance(x, SubLoop) for x in given) or getattr(sim, "loop", None) is None:
                return r_start(th)
            th._sim_done = False

            async def run():
                try:
                    await sim.run_sync(th.run)
                except asyncio.CancelledError:
                    raise
                except BaseException as e:
                    sim.thread_errors.append(f"{th.name}: {type(e).__name__}: {e}")
                finally:
                    th._sim_done = True
            th._sim_task = sim.loop.create_task(run())
            th._started.set()
            sim.sim_threads.append(th.name)

        def is_alive(th):
            return (not th._sim_done) if hasattr(th, "_sim_task") else r_alive(th)

        def join(th, timeout=None):
            if not hasattr(th, "_sim_task"):
                return r_join(th, timeout)
            if th._sim_done:
                return None
            if not sim.bridge.in_sync_work():
                raise RuntimeError("join() of a thread the simulator runs, from the event loop itself: await it instead "
                                   "(the loop cannot stand still while that thread works on it)")

            async def wait():
                try:
                    await asyncio.wait_for(asyncio.shield(th._sim_task), timeout)
                except (asyncio.TimeoutError, Exception):
                    pass
            sim.bridge.wait(wait())
        swap(Thread, "start", start)
        swap(Thread, "is_alive", is_alive)
        swap(Thread, "join", join)

    def stop(self):
        self.sim.watch_stop()
        for f in reversed(getattr(self, "_undo_threads", [])):
            try:
                f()
            except Exception:
                pass
        self._undo_threads = []
        if self._sleep is not None:
            time.sleep = self._sleep
            self._sleep = None
        self.net.stop()
        self.sim.guard.stop()
        self.sim.clock.stop()
        sys.modules.pop("rust_clob", None)


@contextlib.contextmanager
def exchange_alone(cfg, t0, t_stop):
    """The simulated Polymarket by itself: the clock, the loop and the exchange over the prepared data, no bot and no
    feeds. Yields (sim, loop, exchange); run coroutines with loop.run_until_complete(...). sim_orders.py and
    sim_check.py use it. Keep t_stop well after the last thing you wait for."""
    cfg = S.apply_parts(cfg)
    sim = Sim(cfg, t0, t0, t_stop, t_stop)
    sim.services = Services(sim)                       # not started: nothing is replayed
    loop = SimLoop(sim)
    asyncio.set_event_loop(loop)
    sim.loop = loop
    sim.clock.start()
    sim.guard.start()
    try:
        sim.exchange = Exchange(sim)
        sim.world.start()
        yield sim, loop, sim.exchange
    finally:
        sim.guard.stop()
        sim.clock.stop()
        try:
            loop.close()
        except Exception:
            pass
        asyncio.set_event_loop(None)


class StreamWaits:
    """(2.4) connections.stream_waits = "seed": what bot/polybolt.py finds under the name `random`. Its uniform() is the
    random part of the client's waits after it lost its socket (its back-off plus up to the same again, before each try):
    drawn from run.seed and the number of the loss, one generator a loss, its tries in turn. hearing.from_plan (a sweep
    on its own) draws from the same generators, so it is back on the stream at the same moment. Python's own random
    numbers stand at a place in their sequence that depends on everything else that drew from them (the bot's feed-delay
    sampling draws one a message). Everything else asked of it is the random module's own."""

    def __init__(self, sim):
        self.sim, self.n, self.rng, self.at = sim, 0, None, -1

    def uniform(self, a, b):
        opens = self.sim.services.bolt_opens
        if self.rng is None or opens != self.at:       # the first wait after a loss (or before the first connection was taken)
            self.n += 1
            self.rng = random.Random(f"{int(self.sim.seed)}:bolt:retry:{self.n}")
            self.at = opens
        return self.rng.uniform(a, b)

    def __getattr__(self, name):
        return getattr(random, name)


def stream_waits(sim):
    """Hands the bot's price-stream client its waits' random part (StreamWaits) when connections.stream_waits says "seed"."""
    mod = sys.modules.get("bot.polybolt")
    if (mod is not None and getattr(mod, "random", None) is random
            and str((sim.cfg.get("connections") or {}).get("stream_waits", "seed")).lower() == "seed"):
        mod.random = StreamWaits(sim)
        return True
    return False


def set_consts(consts):
    """bot.consts: {"bot.engines.NAME": value} sets a constant of the bot's own code, after the bot is imported and
    before it starts. Only the bot's modules (main, bot.*), only names that exist and hold a plain number or switch."""
    for dotted, value in (consts or {}).items():
        mod_name, _, name = str(dotted).rpartition(".")
        obj_name = None
        if mod_name not in sys.modules and (mod_name == "main" or mod_name.startswith("bot.")):
            try:                                       # (2.4) a module of the bot's that it loads only when it needs it
                importlib.import_module(mod_name)      # (bot/rest_keeper.py): loaded now, so its switch can be set
            except Exception:
                pass
        if mod_name not in sys.modules and "." in mod_name and mod_name.rpartition(".")[0] in sys.modules:
            mod_name, _, obj_name = mod_name.rpartition(".")     # (2.3) "bot.config.settings.RSI_PERIOD": a number an object of the module holds
        if not (mod_name == "main" or mod_name.startswith("bot.")) or mod_name not in sys.modules:
            raise S.SettingsError(f"bot.consts: '{dotted}': '{mod_name}' is not a module of the bot that is loaded")
        mod = sys.modules[mod_name]
        if obj_name is not None:
            if not hasattr(mod, obj_name):
                raise S.SettingsError(f"bot.consts: '{dotted}': {mod_name} has nothing called {obj_name}")
            mod = getattr(mod, obj_name)
            mod_name = mod_name + "." + obj_name
        if isinstance(value, (list, tuple)):           # (2.4) a list of numbers the code holds (waits ...): set whole
            old = getattr(mod, name, None)
            if (not isinstance(old, (tuple, list)) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in list(old) + list(value))):
                raise S.SettingsError(f"bot.consts: '{dotted}': {mod_name} has no list of numbers called {name} (or the value given is not one)")
            setattr(mod, name, type(old)(float(x) for x in value))
            continue
        if not hasattr(mod, name) or not isinstance(getattr(mod, name), (int, float, bool)):
            raise S.SettingsError(f"bot.consts: '{dotted}': {mod_name} has no number or switch called {name}")
        old = getattr(mod, name)
        setattr(mod, name, type(old)(value) if not isinstance(old, bool) and isinstance(old, int) and float(value) == int(value) else value)


# --------------------------------------------------------------------------------------------- plug-ins and switches
class Shadow:
    """An always-on run of the same period (run.shadow): what the bot does with no switch. A plug-in may look at it up to
    the present moment: bets(now), closed(now), balance(now)."""

    def __init__(self, folder):
        self.folder, self.trades, self.equity = folder, [], []
        if not os.path.exists(os.path.join(folder, "trades.csv")):
            raise S.SettingsError(f"run.shadow: {folder} is not a finished run (no trades.csv in it)")
        with open(os.path.join(folder, "trades.csv"), newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    t_in = parse_time(r["entry_time"])
                except (KeyError, ValueError):
                    continue
                try:
                    t_out = parse_time(r["close_time"]) if r.get("close_time") else INF
                except ValueError:
                    t_out = INF
                self.trades.append({"slug": r["market_slug"], "kind": r.get("kind") or "regular", "opened_by": r.get("opened_by"),
                                    "side": r["side"], "price": _num(r.get("entry_price")), "amount": _num(r.get("amount_usd")),
                                    "entered": t_in, "closed": t_out, "paper_result": _num(r.get("paper_profit_loss")),
                                    "live_amount": _num(r.get("live_amount_usd")), "live_result": _num(r.get("live_profit_loss"))})
        self.trades.sort(key=lambda x: x["entered"])
        eq = os.path.join(folder, "equity.csv")
        if os.path.exists(eq):
            with open(eq, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.equity.append((parse_time(r["time"]), _num(r.get("paper_equity")), _num(r.get("live_equity"))))

    def bets(self, now):
        """Its bets entered by now (each a dict: slug, kind, side, price, amount, entered, closed, paper_result, live_result)."""
        return [t for t in self.trades if t["entered"] <= now]

    def closed(self, now):
        """Its bets whose result was known by now."""
        return [t for t in self.trades if t["closed"] <= now]

    def balance(self, now):
        """(paper, live) as its record had them at or before now; (None, None) before its first row."""
        out = (None, None)
        for t, p_, l_ in self.equity:
            if t > now:
                break
            out = (p_, l_)
        return out


class Info:
    """What a plug-in is handed. (features(), market_state() and outside(): the market as known now; see each.)
     now: the simulated time (UNIX seconds). bot: the bot's own main module; state: its state.
    on, since: the switch as it stands and when it last changed. memory: a dict of the plug-in's own, kept for the run.
    shadow: the always-on run (run.shadow) or None. spot, oracle: Binance's and the settlement price's last tick.
    window: the open market. book(outcome): Polymarket's recorded book now. sim: the simulator itself (sim.store has the
    prepared data, sim.exchange the wallet and orders). In allow(): decision, kind ("regular", "longshot" or "flip"),
    open_reason, market, prices (the two asks the bot holds)."""
    decision = kind = open_reason = market = prices = None

    def __init__(self, seam, memory):
        self._seam, self.memory = seam, memory
        self.bot, self.sim, self.shadow = seam.main, seam.sim, seam.shadow
        self.run_start, self.run_end = seam.sim.t_start, seam.sim.t_end

    now = property(lambda self: self.sim.clock.now)
    on = property(lambda self: self._seam.on)
    since = property(lambda self: self._seam.since)
    state = property(lambda self: self.bot.state)
    paper_balance = property(lambda self: float(self.bot.state.get("paper_balance") or 0.0))
    live_balance = property(lambda self: float(self.sim.exchange.cash) if self.sim.exchange is not None else 0.0)
    live_equity = property(lambda self: float(self.sim.exchange.equity()) if self.sim.exchange is not None else 0.0)
    closed = property(lambda self: list(self.bot.state.get("trade_history", [])))       # the bot's own records, as it keeps them
    open = property(lambda self: list(self.bot.state.get("active_trades", [])))

    @property
    def bets(self):
        """The bot's settled bets so far, oldest first, each as the shadow's are: slug, kind, side, price, amount, entered,
        closed, paper_result, live_result (dollars)."""
        out = []
        for t in self.bot.state.get("trade_history", []):
            def when(*names):
                v = _first(t, *names)
                try:
                    return parse_time(v) if v else None
                except (TypeError, ValueError):
                    return None
            out.append({"slug": t.get("market_slug"), "kind": t.get("kind") or "regular", "side": t.get("side"),
                        "price": _num(_first(t, "paper_entry_price", "entry_price")),
                        "amount": _num(_first(t, "paper_amount", "paper_amount_usd", "amount_usd")),
                        "entered": when("paper_entry_time", "entry_time"), "closed": when("paper_closed_time", "close_time"),
                        "paper_result": _num(_first(t, "paper_profit_loss", "profit_loss")), "live_result": _num(t.get("live_profit_loss"))})
        return out
    spot = property(lambda self: self.sim.services.last_spot)           # Binance's last trade price

    @property
    def oracle(self):
        """The settlement price's last tick (the Chainlink price the markets settle on), or None before the first."""
        last = self.sim.services.last_oracle
        return None if last is None else float(last[1])

    @property
    def window(self):
        """The market of the bot's timeframe that is open now: {"slug", "start", "end", "left_s", "up", "down"}, or None."""
        m = self.sim.store.market_at(int(self.sim.cfg["bot"]["timeframe"]), self.now)
        if m is None:
            return None
        return {"slug": m.slug, "start": m.start, "end": m.end, "left_s": m.end - self.now, "up": m.up, "down": m.down}

    def book(self, outcome="UP", slug=None):
        """Polymarket's recorded book right now for one side of a market (the open window when slug is None):
        (bids, asks), each a list of (price, size), best first. What is on Polymarket, not what the bot has read of it."""
        m = self.sim.store.by_slug.get(slug) if slug else self.sim.store.market_at(int(self.sim.cfg["bot"]["timeframe"]), self.now)
        if m is None:
            return [], []
        _, side = self.sim.store.side(m.up if str(outcome).upper() == "UP" else m.down)
        if side is None:
            return [], []
        return side.book(side.row_at(int(self.now * 1e6)))

    def features(self, families=None, side=None):
        """Every market feature as it was KNOWN at this simulated moment: the same names and numbers as a catalogue
        made by sim_state.py over the same data and settings (python sim_state.py list has them all). families: a
        list of family names, None for the run's [state] families. side: "UP" / "DOWN" adds the with-the-bet twins
        (w_...). It reads the clock, so it gives the same answer at any replay speed."""
        return self.sim.state_engine(families).at(self.now, side)

    def market_state(self, features=None):
        """The market's state now by the run's states file ([state] states): {"rule": the first rule that holds,
        "is": {rule: True/False}, "like": {learned state: True/False}, "state": the found state, "new": far from every
        found state, "dist": how far from its own}. None when the run has no states file."""
        st = self.sim.state_file()
        if st is None:
            return None
        return st.one(features if features is not None else self.features())

    def outside(self, name, column=None):
        """An outside series ([state] ext) as it could be seen at this simulated moment: a level's value (NaN when
        nothing was known yet or it has gone stale)."""
        self.sim.state_engine(None)
        e = self.sim._state_ext
        return float("nan") if not e else e.value(name, self.now, column)


class Seam:
    """The plug-ins of one run (run.plugins): files that change the bot for this version with no edit to the bot, or switch
    it on and off. A plug-in file may hold any of:
      install(bot, sim)   called once, after the bot is loaded and before it starts: change anything
      switch(info)        -> True (on) or False (off); asked every EVERY_S simulated seconds (1 as it comes)
      allow(info)         -> True or False for ONE bet the bot is about to place (info.decision, info.kind ...)
      tick(what, t, v, info)   called for EVERY recorded message as it is played, before the bot reads it: what is
                          "binance_trade", "binance_quote", "settlement_price", "book" or "market_trade"; t its
                          arrival (simulated time); v a dict of its numbers (services.py, where each is sent)
      finish(info)        called once when the run ends: what it returns (a dict of plain values) is written into the
                          run's summary under switch, own, <the plug-in's name>
      HOLDS               the kinds of bet held while its switch is off: ("regular", "longshot", "flip") as it comes
      ACT                 "hold": bets are refused where the bot places them, and the bot runs on in full (as it comes);
                          "button": the bot's own Stop is pressed, and its Start when the switch comes back on
    While a switch is off nothing is left out: every message is still played, the bot still thinks, and each bet it would
    have placed is written down with its result (held.csv). switch.csv has every change of on and off."""
    KINDS = ("regular", "longshot", "flip")

    def __init__(self, sim, main, paths, shadow):
        self.sim, self.main, self.on, self.since = sim, main, True, sim.t0
        self.shadow = Shadow(shadow) if shadow else None
        self.mods, self.changes, self.held, self.state = [], [], {}, {}
        for i, path in enumerate(paths):
            path, _, sets = path.partition(".py:")     # "my_switch.py:LOSSES=3,REST_MIN=20": the file, then its own numbers for this run
            path = path + ".py" if sets else path
            if not os.path.exists(path):
                raise S.SettingsError(f"run.plugins: no file at {path}")
            spec = importlib.util.spec_from_file_location(f"tog_plugin_{i}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for item in [x for x in sets.split(",") if x.strip()]:
                k, _, v = item.partition("=")
                if not hasattr(mod, k.strip()):
                    raise S.SettingsError(f"run.plugins: {os.path.basename(path)} has nothing called {k.strip()} to set")
                setattr(mod, k.strip(), S.parse_value(v))
            mod._info = Info(self, {})
            mod._name = os.path.splitext(os.path.basename(path))[0] + (":" + sets if sets else "")
            self.mods.append(mod)
            self.state[mod._name] = True
        for mod in self.mods:
            if hasattr(mod, "install"):
                mod.install(main, sim)
        self.switches = [m for m in self.mods if hasattr(m, "switch")]
        self.allows = [m for m in self.mods if hasattr(m, "allow")]
        self.ticks = [m for m in self.mods if hasattr(m, "tick")]
        self.pressed = False                           # the bot's own Stop was pressed by a switch
        self.error = None                              # a plug-in's own error: it stops the run and is in its summary
        if self.ticks:
            sim.services.taps.append(self._tap)
        if self.switches or self.allows:
            self._wrap()

    def _wrap(self):
        real, seam = self.main.execute_trade, self

        async def execute_trade(decision, *args, **kw):
            if isinstance(decision, dict) and decision.get("action") == "ENTER":
                why = seam.gate(decision, args, kw)
                if why:
                    return why
            return await real(decision, *args, **kw)
        self.main.execute_trade = execute_trade

    def _tap(self, what, t, v):
        """One recorded message, as it is played: to every plug-in that has a tick()."""
        if self.error:
            return
        try:
            for mod in self.ticks:
                mod.tick(what, t, v, mod._info)
        except Exception as e:                         # a plug-in's own error is not swallowed: the run stops and says so
            import traceback
            self.error = f"plug-in: {type(e).__name__}: {e} | " + " | ".join(traceback.format_exc().strip().splitlines()[-3:])
            self.sim._finish()

    def gate(self, decision, args, kw):
        """A bet the bot is about to place: None to let it through, or why it is held."""
        reason = str(kw.get("open_reason", "ev_entry"))
        kind = "flip" if "flip" in reason else str(kw.get("kind", "regular"))
        prices = args[0] if args else kw.get("market_prices")
        market = args[1] if len(args) > 1 else kw.get("market")
        by = None
        for mod in self.switches:
            if not self.state[mod._name] and kind in getattr(mod, "HOLDS", self.KINDS) and getattr(mod, "ACT", "hold") == "hold":
                by = mod._name
                break
        if by is None:
            for mod in self.allows:
                info = mod._info
                info.decision, info.kind, info.open_reason, info.market, info.prices = decision, kind, reason, market, prices
                try:
                    ok = mod.allow(info)
                finally:
                    info.decision = info.market = info.prices = None
                if not ok:
                    by = mod._name + ".allow"
                    break
        if by is None:
            return None
        slug = str((market or {}).get("slug") or "")
        key = (slug, kind, by)
        row = self.held.get(key)
        if row is None:                                # the bot asks again at every look: the first time is the bet it would have made
            side = str(decision.get("side") or "").upper()
            px = None
            if isinstance(prices, dict):
                px = _num(prices.get(side.lower()))
            self.held[key] = {"time": self.sim.clock.now, "slug": slug, "kind": kind, "open_reason": reason, "side": side, "price": px,
                              "held_by": by, "asked": 1, "taken": int(kind == "regular" and self._taken(slug, kind)),
                              "decision": {k: v for k, v in decision.items() if isinstance(v, (int, float, str, bool)) and k != "action"}}
        else:
            row["asked"] += 1
        return "switch_off" if "." not in by else "not_allowed"

    async def run(self):
        """Asks each switch on its own beat, writes every change down, and presses the bot's buttons for ACT = "button"."""
        try:
            await self._run()
        except asyncio.CancelledError:
            raise
        except Exception as e:                         # a plug-in's own error is not swallowed: the run stops and says so
            import traceback
            self.error = f"plug-in: {type(e).__name__}: {e} | " + " | ".join(traceback.format_exc().strip().splitlines()[-3:])
            self.sim._finish()

    def _taken(self, slug, kind):
        """The bot already holds or held a bet of this kind in this market: it would refuse another one itself."""
        if kind == "flip":
            return False
        ls = kind == "longshot"
        st = self.main.state
        for t in list(st.get("active_trades", [])) + list(st.get("trade_history", []))[-40:]:
            if t.get("market_slug") == slug and ((t.get("kind") or "regular") == "longshot") == ls:
                return True
        return False

    async def _run(self):
        sim, beats = self.sim, {}
        while not sim.stopping:
            now = sim.clock.now
            for mod in self.switches:
                every = float(getattr(mod, "EVERY_S", 1.0)) or 1.0
                if now + 1e-9 < beats.get(mod._name, -INF):
                    continue
                beats[mod._name] = now + every
                on = bool(mod.switch(mod._info))
                if on != self.state[mod._name]:
                    self.state[mod._name] = on
                    self.changes.append((now, mod._name, on, str(mod._info.memory.get("note", ""))))
                    if getattr(mod, "ACT", "hold") == "button" and sim.t_start <= now < sim.t_end:
                        want_off = any(not self.state[m._name] for m in self.switches if getattr(m, "ACT", "hold") == "button")
                        if sim.frozen:                 # (2.4) the bot hung: its buttons answer nobody
                            self.changes.append((now, mod._name, on, "the bot had hung: the button was not pressed"))
                        elif want_off and not self.pressed:
                            self.pressed = True
                            await self.main.stop_trading()
                        elif not want_off and self.pressed:
                            self.pressed = False
                            await self.main.start_trading()
            was = self.on
            self.on = all(self.state[m._name] for m in self.switches)
            if self.on != was:
                self.since = now
            await asyncio.sleep(min([float(getattr(m, "EVERY_S", 1.0)) or 1.0 for m in self.switches] or [1.0]))

    def write(self, run_dir):
        sim, ex = self.sim, self.sim.exchange
        with open(os.path.join(run_dir, "switch.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "plugin", "on", "note"])
            for m in self.switches:
                w.writerow([iso(sim.t0, ms=True), m._name, 1, "the run starts"])
            for t, name, on, note in self.changes:
                w.writerow([iso(t, ms=True), name, int(on), note])
        with open(os.path.join(run_dir, "held.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "slug", "kind", "open_reason", "side", "price", "held_by", "asked", "bot_had_a_bet_there", "winner", "won",
                        "result_per_dollar", "decision"])
            for row in sorted(self.held.values(), key=lambda r: r["time"]):
                m = sim.store.by_slug.get(row["slug"])
                win = ex.winner(m) if (m is not None and ex is not None) else None
                won = "" if win is None or not row["side"] else int(win == row["side"])
                px = row["price"]
                res = "" if won == "" or not px else round((1.0 / px - 1.0) if won else -1.0, 6)
                w.writerow([iso(row["time"], ms=True), row["slug"], row["kind"], row["open_reason"], row["side"], "" if px is None else px,
                            row["held_by"], row["asked"], row["taken"], win or "", won, res, json.dumps(row["decision"], default=str)])
        own = {}
        for m in self.mods:                            # each plug-in's own numbers for the summary
            if hasattr(m, "finish") and not self.error:
                try:
                    got = m.finish(m._info)
                    if got is not None:
                        own[m._name] = json.loads(json.dumps(got, default=str))
                except Exception as e:
                    self.error = f"plug-in: finish(): {type(e).__name__}: {e}"
        return {"plugins": [m._name for m in self.mods], "switch_changes": len(self.changes),
                "bets_held": sum(1 for r in self.held.values() if not r["taken"]),
                "held_where_the_bot_had_a_bet_already": sum(1 for r in self.held.values() if r["taken"]),
                "off_s": round(self.off_seconds(), 1), "own": own, "error": self.error}

    def off_seconds(self):
        """Simulated seconds between the run's Start and Stop with any switch off."""
        sim, off, total = self.sim, {}, 0.0
        marks = sorted(self.changes) + [(sim.t_end, None, None, "")]
        last = sim.t_start
        for t, name, on, _ in marks:
            t = min(max(t, sim.t_start), sim.t_end)
            if any(off.values()):
                total += t - last
            last = t
            if name is not None:
                off[name] = not on
        return total


DECISION_COLS = ["time", "where", "chance_up", "ask_up", "ask_down", "seconds_left", "rsi", "exhausted_green", "exhausted_red",
                 "impulse", "spot", "sigma", "action", "side", "reason",
                 "adx",                                # (2.2) the ADX the decision was handed (empty: none: the event-driven check never gets one)
                 "timeframe"]                          # (2.4) the minutes of the market the look is of: the bot's own, or (its pass's
                                                       # second look) the other one's; empty on rows that are no look
_I_REASON = DECISION_COLS.index("reason")


def watch_decisions(sim, path, every, main=None):
    """record.decisions_csv: write what the bot's regular-bet decision is handed and what it answers. It wraps
    bot.engines.decide_ev and passes everything through untouched; `where` is the bot's function that asked
    (evaluate_entry: a look at an entry; update_loop: its once-a-second pass). Returns the file, to be closed.
    2.1: a row with where = "pass" (2.2: with the settlement price the pass holds in `reason`) each time the bot's pass reaches its look at the open bets
    (main.py update_trades): a pass that decided nothing, as the one the bot runs 2 ms after a window opens, is in the
    file too. Times are written in full (a read's luck goes by the millisecond it leaves in, and a pass 2 ms after an
    opening sits on the edge of one)."""
    eng = sys.modules.get("bot.engines")
    if eng is None or not hasattr(eng, "decide_ev"):
        return None
    real, every, n = eng.decide_ev, max(1, int(every)), [0]
    fh = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(DECISION_COLS)
    # (2.4) which market a look is of. The bot's pass asks its decision twice: for its own market, then for the other
    # timeframe's (main.py update_loop: "other_decision = engines.decide_ev(..."). The second call is known by its line.
    tf_own = int(sim.cfg["bot"]["timeframe"])
    tf_other = 5 if tf_own == 15 else 15
    other_lines = set()
    try:
        import inspect
        src_, base_ = inspect.getsourcelines(main.update_loop)
        for k_, line_ in enumerate(src_):
            if ("decide_ev(" in line_ or "underdog.decide(" in line_) and "other" in line_.split("decide")[0]:
                other_lines.add(base_ + k_)
    except Exception:
        other_lines = set()

    def tf_of(frame):
        return tf_other if (frame.f_code.co_name == "update_loop" and frame.f_lineno in other_lines) else tf_own
    # (2.4) a row with where = "begin" when a pass of the bot's loop BEGINS: the moment it takes its Binance price and its
    # settlement price, before it waits for its look-ups (the pass's own look and its "pass" row come after those). The
    # loop's first statement asks for the window's timing: the call from update_loop with the lowest line number is it.
    real_gt = getattr(main, "get_candle_window_timing", None) if main is not None else None
    if real_gt is not None and hasattr(main, "update_loop"):
        first_ln = [None]

        def get_candle_window_timing(*a, **k):
            fr = sys._getframe(1)
            if fr.f_code.co_name == "update_loop":
                ln = fr.f_lineno
                if first_ln[0] is None or ln <= first_ln[0]:
                    first_ln[0] = ln
                    row = [""] * len(DECISION_COLS)
                    row[0], row[1] = repr(sim.clock.now), "begin"
                    w.writerow(row)
            return real_gt(*a, **k)
        main.get_candle_window_timing = get_candle_window_timing
    real_ut = getattr(main, "update_trades", None) if main is not None else None
    if real_ut is not None and asyncio.iscoroutinefunction(real_ut):

        async def update_trades(*a, **k):
            # (2.2) reason: the settlement price the pass hands over ("held=..."): the price the bot held when the pass BEGAN
            # (its look-ups of the markets come between that and this moment), which is what a bet's closing price is frozen from
            held = ""
            try:
                px = (a[0] if a else k.get("current_prices") or {}).get("chainlink")
                held = "" if px is None else "held=" + repr(float(px))
            except Exception:
                held = ""
            row = [""] * len(DECISION_COLS)
            row[0], row[1], row[_I_REASON] = repr(sim.clock.now), "pass", held
            w.writerow(row)
            return await real_ut(*a, **k)
        main.update_trades = update_trades
    real_or = getattr(main, "_or_pass", None) if main is not None else None
    if real_or is not None and asyncio.iscoroutinefunction(real_or):     # "Results & Redeem": the bot's own look at Polymarket's results
        blank2 = [""] * (len(DECISION_COLS) - 2)

        async def _or_pass(*a, **k):
            try:
                on = bool(main._or_redeem_on() or main._or_confirm_on())
            except Exception:
                on = False
            if on:                                     # (a row with where = "results": when each of those looks began)
                w.writerow([repr(sim.clock.now), "results"] + blank2)
            return await real_or(*a, **k)
        main._or_pass = _or_pass

    def decide_ev(inputs):
        d = real(inputs)
        n[0] += 1
        if n[0] % every == 0 or d.get("action") == "ENTER":
            g = inputs.get
            fr_ = sys._getframe(1)
            w.writerow([repr(sim.clock.now), fr_.f_code.co_name, g("mcProbUp"), g("priceUp"), g("priceDown"), g("timeLeftSec"),
                        g("rsi"), int(bool(g("haExhaustedGreen"))), int(bool(g("haExhaustedRed"))), g("impulse"), g("spotPrice"),
                        g("sigmaPerSqrtS"), d.get("action"), d.get("side"), d.get("reason"),
                        "" if g("adx5m") is None else g("adx5m"), tf_of(fr_)])
        return d

    eng.decide_ev = decide_ev
    und = sys.modules.get("bot.underdog")              # 2.1: the underdog engine decides in the regular one's place when it is on:
    if und is not None and hasattr(und, "decide"):     # its looks go into the same file, so a run with it can be replayed too
        real_u = und.decide

        def decide(inputs):
            d = real_u(inputs)
            n[0] += 1
            if n[0] % every == 0 or d.get("action") == "ENTER":
                g = inputs.get
                left = g("timeLeftMin")
                w.writerow([repr(sim.clock.now), sys._getframe(1).f_code.co_name, g("mcProbUp"), g("priceUp"), g("priceDown"),
                            (float(left) * 60.0 if left is not None else ""), "", "", "", g("momentum"), g("spotPrice"), g("sigma1m"),
                            d.get("action"), d.get("side"), d.get("reason"), "", tf_of(sys._getframe(1))])
            return d
        und.decide = decide
    return fh


INPUT_COLS = ["time", "where", "action", "side", "binance_age_ms", "binance_since_ms", "quote_age_ms", "quote_since_ms",
              "book_up_age_ms", "book_up_since_ms", "book_down_age_ms", "book_down_since_ms", "price_age_ms", "price_since_ms",
              "candle_1m_age_ms", "candle_1m_since_ms", "candle_1m_forming", "candle_1m_closed",
              "candle_5m_age_ms", "candle_5m_since_ms", "candle_5m_forming", "candle_5m_closed"]


def inputs_now(sim):
    """How old each input is at this simulated moment, as INPUT_COLS has them from binance_age_ms on. age: now minus the
    sender's own time stamp on the last message handed to the bot. since: now minus the moment it was handed over.
    candle_*_forming / _closed: the opening time (ms) of the candle the bot was last sent as forming / as closed."""
    svc, now = sim.services, sim.clock.now
    f, out = svc.inp.f, []

    def pair(r):
        if r is None:
            return ["", ""]
        return [round(now * 1000.0 - r[1], 1), round((now - r[0]) * 1000.0, 1)]
    for feed in ("Binance trades", "Binance best bid/ask"):
        r = f.get(feed)
        out += pair(None if r is None else (r[3], r[4]))
    m = sim.store.market_at(int(sim.cfg["bot"]["timeframe"]), now)
    for tok in ((m.up, m.down) if m is not None else (None, None)):
        out += pair(svc.inp.book.get(tok))
    r = f.get("settlement price")
    out += pair(None if r is None else (r[3], r[4]))
    for kl in (svc.kl1, svc.kl5):
        r = f.get("Binance candles " + kl.label)
        out += pair(None if r is None else (r[3], r[4]))
        out += ["" if kl.sent_open is None else kl.sent_open, "" if kl.sent_closed is None else kl.sent_closed]
    return out


def watch_inputs(sim, path, every):
    """record.inputs_csv: at each look of the bot's regular-bet decision, how old every input was (inputs_now). It wraps
    bot.engines.decide_ev as decisions.csv does and passes everything through untouched. Returns the file."""
    eng = sys.modules.get("bot.engines")
    if eng is None or not hasattr(eng, "decide_ev"):
        return None
    real, every, n = eng.decide_ev, max(1, int(every)), [0]
    fh = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(INPUT_COLS)

    def decide_ev(inputs):
        d = real(inputs)
        n[0] += 1
        if n[0] % every == 0 or d.get("action") == "ENTER":
            w.writerow([repr(sim.clock.now), sys._getframe(1).f_code.co_name, d.get("action"), d.get("side")] + inputs_now(sim))
        return d

    eng.decide_ev = decide_ev
    return fh


def preflight(sim):
    """Is the data there for this period? Stops the run when it cannot mean anything; returns notes for the summary
    when it can run but something is thin."""
    store, tf = sim.store, int(sim.cfg["bot"]["timeframe"])
    ms = [m for m in store.by_tf.get(tf, []) if m.end > sim.t_start and m.start < sim.t_end]
    if not ms:
        have = sorted({day_of(m.start) for m in store.by_tf.get(tf, [])})
        raise S.SettingsError(f"no prepared {tf}m markets between {iso(sim.t_start)} and {iso(sim.t_end)} in {store.folder}"
                              + (f" (it has {tf}m markets on {have[0]} to {have[-1]})" if have else f" (it has no {tf}m markets at all)"))
    days, t = [], sim.t0
    while t < sim.t_stop + 86400:
        if t < sim.t_stop or day_of(t) == day_of(sim.t_stop):
            days.append(day_of(t))
        t += 86400
    missing = [d for d in dict.fromkeys(days) if not store.has_day("binance", d)]
    if day_of(sim.t_start) in missing or day_of(sim.t_end - 1) in missing:
        raise S.SettingsError(f"no prepared Binance trades for {', '.join(missing)} in {store.folder}")
    notes = []
    want = int((sim.t_end - sim.t_start) // (tf * 60))
    if len(ms) < 0.9 * want:
        notes.append(f"only {len(ms)} of the period's {want} {tf}m markets are in the prepared data")
    if not store.has_day("binance", day_of(sim.t0 - 17 * 3600)):
        notes.append("Binance history does not reach 17 hours before the start: the bot's first candles are short "
                     "(download from one day earlier)")
    if not all(store.has_day("oracle", d) for d in dict.fromkeys(days) if d not in missing):
        notes.append("the settlement price is missing for part of the period")
    if store.info.get("oracle", "recorded") != "recorded":
        notes.append("settlement price: " + str(store.info.get("oracle")))
    return notes


def check_paths(cfg):
    """(2.4) The settings of each connection's own path, a copy's cost and the hand-over between two loops make sense."""
    fc_, tk_ = cfg["feeds"], cfg["think"]

    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")
    if not _num(fc_.get("path_spread_ms", 0.0)) or fc_.get("path_spread_ms", 0.0) < 0:
        raise S.SettingsError("feeds.path_spread_ms is a number of ms, 0 or more")
    if not _num(fc_.get("path_wander_s", 1.0)) or fc_.get("path_wander_s", 1.0) <= 0:
        raise S.SettingsError("feeds.path_wander_s is a number of seconds above 0")
    if float(fc_.get("path_wander_s", 1.0)) < 2.0 * float(fc_.get("path_spread_ms", 0.0)) / 1000.0:
        raise S.SettingsError(f"feeds.path_wander_s = {fc_['path_wander_s']} is under twice feeds.path_spread_ms ({fc_['path_spread_ms']} ms): "
                              "a path's delay would change faster than time passes, and a message could overtake the one before it "
                              "on the same connection. Give a wander of at least "
                              f"{2.0 * float(fc_['path_spread_ms']) / 1000.0:g} s, or a smaller spread")
    if any(not _num(x) or x < 0 for x in (fc_.get("connection_ms") or [])):
        raise S.SettingsError("feeds.connection_ms is a list of ms, each 0 or more: [first connection to a feed, second, ...]")
    for t_ in ("address_ms", "reply_ms"):
        for k_, v_ in (fc_.get(t_) or {}).items():
            if not _num(v_) or v_ < 0:
                raise S.SettingsError(f"feeds.{t_}: '{k_}' = {v_!r}; it takes ms, 0 or more")
    for k_, v_ in (tk_.get("copy_us") or {}).items():
        if k_ not in ("binance", "book", "oracle", "kline", "chain", "hl", "other") or not _num(v_) or v_ < 0:
            raise S.SettingsError(f"think.copy_us: '{k_}' = {v_!r}; its entries are binance, book, oracle, kline, chain, hl, each in "
                                  "millionths of a second, 0 or more")
    for t_ in ("task_us", "wake_us"):
        for k_, v_ in (tk_.get(t_) or {}).items():
            if not _num(v_) or v_ < 0:
                raise S.SettingsError(f"think.{t_}: '{k_}' = {v_!r}; it takes millionths of a second, 0 or more")
    if str(fc_.get("book_again", "new")) not in ("new", "all"):
        raise S.SettingsError('feeds.book_again is "new" or "all"')
    if str(fc_.get("resolved_to", "subscribed")) not in ("subscribed", "all"):
        raise S.SettingsError('feeds.resolved_to is "subscribed" or "all"')
    if not _num(fc_.get("new_market_s", -1.0)) or (fc_.get("new_market_s", -1.0) < 0 and fc_.get("new_market_s", -1.0) != -1):
        raise S.SettingsError("feeds.new_market_s is seconds before a market's start, 0 (not sent) or -1 (at its first recorded book row)")
    for t_ in ("stuck_s", "runaway_s"):                # (2.4) a bot that hangs, a loop that spins
        if not _num(tk_.get(t_, 0.0)) or tk_.get(t_, 0.0) < 0:
            raise S.SettingsError(f"think.{t_} is real seconds, 0 (off) or more")
    ck_ = cfg.get("chainlink") or {}
    if str(ck_.get("socket", "auto")) not in ("auto", "on", "off"):
        raise S.SettingsError('chainlink.socket is "auto", "on" or "off"')
    if str(ck_.get("source", "auto")) not in ("auto", "data", "model"):
        raise S.SettingsError('chainlink.source is "auto", "data" or "model"')
    if str(ck_.get("logs_from", "aggregator")) not in ("aggregator", "proxy"):
        raise S.SettingsError('chainlink.logs_from is "aggregator" or "proxy"')
    for k_ in ("deviation_pct", "heartbeat_s", "block_s"):
        if not _num(ck_.get(k_, 1.0)) or ck_.get(k_, 1.0) <= 0:
            raise S.SettingsError(f"chainlink.{k_} is a number above 0")
    for k_ in ("write_s", "write_spread_s", "seen_ms", "answer_ms"):
        if not _num(ck_.get(k_, 0.0)) or ck_.get(k_, 0.0) < 0:
            raise S.SettingsError(f"chainlink.{k_} is a number, 0 or more")
    if not _num(tk_.get("chain_us", 0.0)) or tk_.get("chain_us", 0.0) < 0:
        raise S.SettingsError("think.chain_us is in millionths of a second, 0 or more")
    for k_ in ("top_us", "hop_us", "pong_us"):
        if not _num(tk_.get(k_, 0.0)) or tk_.get(k_, 0.0) < 0:
            raise S.SettingsError(f"think.{k_} is in millionths of a second, 0 or more")
    if not _num(tk_.get("loop_phase_s", 0.0)) or not 0.0 <= tk_.get("loop_phase_s", 0.0) < 1.0:
        raise S.SettingsError("think.loop_phase_s is a part of a second: 0 or more, under 1")
    cn_ = cfg.get("connections") or {}                 # (2.4) pings and pongs
    for k_ in ("binance_ping_s", "binance_pong_s", "live_ping_s"):
        if not _num(cn_.get(k_, 0.0)) or cn_.get(k_, 0.0) < 0:
            raise S.SettingsError(f"connections.{k_} is seconds, 0 (off) or more")
    if str(cn_.get("stream_waits", "seed")).lower() not in ("seed", "bot"):
        raise S.SettingsError('connections.stream_waits is "seed" (the waits\' random part from run.seed, the same in a sweep) or "bot" (Python\'s own random numbers)')
    if str((cfg.get("exchange") or {}).get("part_answer", "live")).lower() not in ("live", "matched"):
        raise S.SettingsError('exchange.part_answer is "live" or "matched": the status in the answer to a GTC / GTD order that traded on arrival and rests')
    if not isinstance(cn_.get("live_pongs_missed", 0), int) or isinstance(cn_.get("live_pongs_missed", 0), bool) or cn_.get("live_pongs_missed", 0) < 0:
        raise S.SettingsError("connections.live_pongs_missed is a whole number, 0 (never) or more")
    tp_ = cn_.get("text_pong", [])
    if not isinstance(tp_, (list, tuple)) or any(str(x) not in ("book", "user", "rtds") for x in tp_):
        raise S.SettingsError('connections.text_pong is a list of socket names out of "book", "user", "rtds"')


def run(cfg, quiet=False):
    r = cfg["run"]
    if not r["bot"]:
        raise S.SettingsError("run.bot is empty: give the bot's folder (--bot)")
    if not r["start"] or not r["end"]:
        raise S.SettingsError("run.start and run.end are needed (--from, --to)")
    t_start, t_end = parse_time(r["start"]), parse_time(r["end"])
    if t_end <= t_start:
        raise S.SettingsError("run.end is not after run.start")
    if str(cfg["feeds"].get("book_as")) not in ("changes", "books"):
        raise S.SettingsError('feeds.book_as is "changes" or "books"')
    if cfg["think"]["mode"] not in ("fixed", "measured", "real", "zero"):
        raise S.SettingsError('think.mode is "fixed", "measured", "real" or "zero"')
    if str(cfg["feeds"].get("price_buy", "bid")) not in ("bid", "ask"):
        raise S.SettingsError('feeds.price_buy is "bid" or "ask"')
    check_paths(cfg)
    cn = cfg["candles"]
    if str(cn["phase"]) not in ("clock", "run"):
        raise S.SettingsError('candles.phase is "clock" or "run"')
    if str(cn["close_on"]) not in ("push", "trade"):
        raise S.SettingsError('candles.close_on is "push" or "trade"')
    if str(cn["fields"]) not in ("full", "bot"):
        raise S.SettingsError('candles.fields is "full" or "bot"')
    if not 0 <= float(cn["close_ms"]) < 30000:
        raise S.SettingsError("candles.close_ms is from 0 to under 30000 (ms)")
    if cfg["withdrawals"]["enabled"]:
        import sim_exchange as WD
        try:
            WD.parse_plan(cfg["withdrawals"]["plan"])
        except WD.PlanError as e:
            raise S.SettingsError(str(e))
        if str(cfg["withdrawals"]["paper"]).lower() not in ("none", "same"):
            raise S.SettingsError('withdrawals.paper is "none" or "same"')
    t0, t_stop = t_start - float(r["warmup_min"]) * 60.0, t_end + float(r["tail_min"]) * 60.0
    bot_dir = os.path.abspath(r["bot"])
    cfg["run"]["data"] = os.path.abspath(r["data"])
    for key in ("states", "ext"):                      # (the run works inside its own folder: these are found from here)
        if cfg["state"].get(key):
            cfg["state"][key] = os.path.abspath(cfg["state"][key])
            if not os.path.exists(cfg["state"][key]):
                raise S.SettingsError(f"state.{key}: no file at {cfg['state'][key]}")
    cfg["state"]["plugins"] = [os.path.abspath(p) for p in (cfg["state"].get("plugins") or [])]
    if str(cfg["state"].get("lags") or "").lower().endswith(".json"):
        cfg["state"]["lags"] = os.path.abspath(cfg["state"]["lags"])
        if not os.path.exists(cfg["state"]["lags"]):
            raise S.SettingsError(f"state.lags: no file at {cfg['state']['lags']}")
    run_dir = os.path.abspath(os.path.join(r["out"], r["name"]))
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(os.path.join(run_dir, "logs"))
    hashes = copy_bot(bot_dir, run_dir)
    kit_record, given = [], None
    if (cfg.get("kits") or {}).get("use"):
        raise S.SettingsError("External kits (kits.use) are not bundled in standalone POB.")
    code_done = {}
    if cfg["bot"].get("consts"):                       # (2.2) a number written inside a call of the bot's code (bot.consts with a
        import sim_engine as BV                    # name module.function.call.keyword) is rewritten in the run's own copy,
        code_names = {k: v for k, v in cfg["bot"]["consts"].items() if BV.is_code(run_dir, k)}     # before the bot is imported
        if code_names:
            try:
                code_done = BV.write_code(run_dir, code_names)
            except ValueError as e:
                raise S.SettingsError(f"bot.consts: {e}")
            given = hashes if given is None else given
            hashes = {os.path.normpath(os.path.relpath(os.path.join(root, f), run_dir)): _sha(os.path.join(root, f))
                      for root, dirs, files in os.walk(run_dir) if "logs" not in os.path.relpath(root, run_dir).split(os.sep)
                      for f in files if f.endswith(".py")}
    conf = build_config(cfg, bot_dir)
    json.dump(conf, open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8"), indent=2)
    asked = cfg
    cfg = S.apply_parts(cfg)                           # a part switched off becomes the detailed setting it stands for
    json.dump({"settings": asked, "changed_from_defaults": S.changes(asked), "parts_off": S.parts_off(asked),
               "settings_in_force": cfg, "sim_version": S.VERSION,
               "span_unix": [t0, t_start, t_end, t_stop]},     # the run's own span, warm-up and tail included (random outages are drawn over it)
              open(os.path.join(run_dir, "settings_used.json"), "w", encoding="utf-8"), indent=2, default=str)

    sim = Sim(cfg, t0, t_start, t_end, t_stop)
    sim.run_dir, sim.bot_dirs = run_dir, [run_dir, bot_dir]         # (2.4: where a hung bot's stack is the bot's own; hung.json)
    if cfg["run"].get("speed_control", True):          # the dial: a speed, pause or resume written into this file while it runs
        sim.ctl_file = os.path.join(run_dir, "speed")
    sim.services = Services(sim)
    rec = {"equity": [], "cycles": [], "notes": preflight(sim), "final_trades": []}
    home, old_path, old_out = os.getcwd(), list(sys.path), sys.stdout
    os.chdir(run_dir)
    sys.path.insert(0, run_dir)
    stage = Stage(sim)
    wall0 = REAL_PERF()
    out_file = None
    main = None
    error = None
    watching = None
    watching_in = None
    try:
        stage.start()
        if not r["stdout"]:
            out_file = open(os.path.join(run_dir, "logs", "console.log"), "w", encoding="utf-8")
            sys.stdout = out_file
        for name in [m for m in sys.modules if m == "main" or m == "bot" or m.startswith("bot.")]:
            del sys.modules[name]
        main = importlib.import_module("main")
        stream_waits(sim)                              # (2.4) connections.stream_waits
        set_consts({k: v for k, v in cfg["bot"]["consts"].items() if k not in code_done})
        for k, (was, now_, places) in code_done.items():
            rec["notes"].append(f"bot.consts.{k}: the number written in this run's copy of the bot's code was {was} and is {now_:g} for this "
                                f"run ({places} place{'s' if places != 1 else ''}); the bot's own folder was not touched")
        if cfg["record"].get("bot_view", True):        # (2.2) what the bot's own loader made of this run's config
            try:
                import sim_engine as BV
                if out_file:
                    out_file.flush()
                rec["bot_view"] = {"start": BV.loaded_view(run_dir),
                                   "loader_said": ([BV.masked(x) for x in open(os.path.join(run_dir, "logs", "console.log"), encoding="utf-8",
                                                                             errors="replace").read().splitlines() if x.strip()][:120]
                                                   if out_file else None)}
                for line in rec["bot_view"]["loader_said"] or []:      # a block of the config the bot threw away: said where it is seen
                    if "ailed to load" in line:
                        rec["notes"].append(f"the bot's own loader, reading this run's config.json, said: \"{line.strip()}\". That block "
                                            "of the config is as the bot's CODE has it now, not as the config says (bot_view.json shows "
                                            "every value the bot holds; sim_botview.py --run shows them as settings)")
            except Exception as e:                     # a record, never a reason to stop a run
                rec["bot_view"] = {"error": f"{type(e).__name__}: {e}"}
        sim.world.proxy.tell_bot(getattr(sys.modules.get("bot.config"), "settings", None))     # (proxy.use = "bot")
        if cfg["record"].get("decisions_csv"):
            watching = watch_decisions(sim, os.path.join(run_dir, "decisions.csv"), cfg["record"].get("decisions_every", 1), main)
        if cfg["record"].get("inputs_csv"):
            watching_in = watch_inputs(sim, os.path.join(run_dir, "inputs.csv"), cfg["record"].get("inputs_every", 1))
        T.install(sim, main)
        if cfg["run"].get("plugins") or cfg["run"].get("shadow"):
            sim.seam = Seam(sim, main, [os.path.join(home, p) for p in cfg["run"].get("plugins") or []],
                            os.path.abspath(os.path.join(home, cfg["run"]["shadow"])) if cfg["run"].get("shadow") else None)
        loop = SimLoop(sim)
        asyncio.set_event_loop(loop)
        sim.loop = loop

        def progress():
            done = (sim.clock.now - sim.t0) / max(1e-9, sim.t_stop - sim.t0)
            wall = REAL_PERF() - wall0
            n = len(main.state.get("trade_history", [])) + len(main.state.get("active_trades", []))
            now = {"name": r["name"], "simulated_time": iso(sim.clock.now), "done": round(done, 4),
                   "times_real": round((sim.clock.now - sim.t0) / max(wall, 1e-9), 1), "bets": n,
                   "speed": sim.speed_now, "paused": bool(sim.paused), "behind_s": round(sim.behind[1], 2),
                   "paper": round(float(main.state.get("paper_balance", 0)), 2),
                   "live": round(float(sim.exchange.equity()), 2) if sim.exchange is not None else None,
                   "on": None if sim.seam is None else bool(sim.seam.on)}
            try:                                       # where the run stands, for anyone watching (sim_many.py prints it)
                with open(os.path.join(run_dir, "progress.json.tmp"), "w", encoding="utf-8") as pf:
                    json.dump(now, pf)
                os.replace(os.path.join(run_dir, "progress.json.tmp"), os.path.join(run_dir, "progress.json"))
            except OSError:
                pass
            if not quiet:
                pace = "PAUSED" if sim.paused else "as fast as it goes" if sim.speed_now <= 0 else f"pace {sim.speed_now:g}x"
                old_out.write(f"  {r['name']}: {now['simulated_time']}  {100 * done:5.1f}%  {now['times_real']:7.0f}x real time so far  {pace}  "
                              f"{n} bets  paper ${now['paper']:,.2f}" + ("" if now["on"] is None else "  on" if now["on"] else "  OFF") + "\n")
                old_out.flush()

        sim.progress = progress
        try:
            run_loop(sim, loop, _main(sim, main, rec))
        finally:
            try:
                loop.close()
            except Exception:
                pass
    except BaseException as e:
        error = e
    finally:
        sys.stdout = old_out
        if out_file:
            out_file.close()
        if watching:
            watching.close()
        if watching_in:
            watching_in.close()
        stage.stop()
        wall = REAL_PERF() - wall0
        if isinstance(rec.get("bot_view"), dict) and "start" in rec["bot_view"]:
            try:
                import sim_engine as BV
                bv = rec.pop("bot_view")
                end = BV.loaded_view(run_dir)
                a, b = bv["start"]["view"], end["view"]
                json.dump({"version": BV.BOTVIEW_VERSION, "what": "what the bot's own loader made of this run's config (tog_sim/botview.py)",
                           "found": end["found"], "start": a, "end": b,
                           "moved_during_the_run": {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)},
                           "notes": end["notes"], "loader_said": bv.get("loader_said"),
                           "consts": BV.code_consts(run_dir)},
                          open(os.path.join(run_dir, "bot_view.json"), "w", encoding="utf-8"), indent=1, default=str)
            except Exception as e:
                try:
                    json.dump({"error": f"{type(e).__name__}: {e}"}, open(os.path.join(run_dir, "bot_view.json"), "w", encoding="utf-8"))
                except OSError:
                    pass
        elif isinstance(rec.get("bot_view"), dict):
            try:
                json.dump(rec.pop("bot_view"), open(os.path.join(run_dir, "bot_view.json"), "w", encoding="utf-8"))
            except OSError:
                pass
        try:
            _write_record(sim, main, rec, run_dir, hashes, wall, error, kit_record, given)
        finally:
            os.chdir(home)
            sys.path[:] = old_path
    if error is not None and not isinstance(error, (KeyboardInterrupt,)):
        raise error
    return json.load(open(os.path.join(run_dir, "summary.json"), encoding="utf-8"))


def _write_record(sim, main, rec, run_dir, hashes, wall, error, kit_record=(), given=None):
    cfg = sim.cfg
    trades = rec.get("final_trades") or []
    if not trades and main is not None:
        try:
            trades = [dict(t) for t in list(main.state.get("trade_history", [])) + list(main.state.get("active_trades", []))]
        except Exception:
            trades = []
    ex = sim.exchange
    if cfg["record"]["trades_csv"]:
        write_trades(os.path.join(run_dir, "trades.csv"), trades)
    if ex is not None:
        if cfg["record"]["orders_csv"]:
            with open(os.path.join(run_dir, "orders.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "slug", "outcome", "side", "type", "price", "shares", "usd", "post_only", "sent", "arrived", "matched",
                            "answered", "status", "why", "filled_shares", "spent_usd", "fee_usd", "answer_ms", "wait_table", "again",
                            "best_price_when_sent", "best_price_when_matched"])
                for o in ex.orders.values():
                    w.writerow([o.id[-10:], o.market.slug if o.market else "", o.outcome, o.side, o.otype, o.price, round(o.shares, 6),
                                round(o.usd, 6), int(o.post_only), iso(o.t_send, True), iso(o.t_arrive, True) if o.t_arrive else "",
                                iso(o.t_match, True) if o.t_match else "", iso(o.t_answer, True) if o.t_answer else "", o.status, o.why,
                                round(o.filled, 6), round(o.spent, 6), round(o.fee, 6),
                                round((o.t_answer - o.t_send) * 1000, 1) if o.t_answer else "", o.wait_kind, int(o.again),
                                "" if o.px_send is None else o.px_send, "" if o.px_match is None else o.px_match])
        if cfg["record"]["fills_csv"]:
            with open(os.path.join(run_dir, "fills.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "order", "slug", "outcome", "side", "price", "shares", "usd", "fee", "taker", "time", "type"])
                for x in ex.fills:
                    w.writerow([x["id"], x["order"][-10:], x["slug"], x["outcome"], x["side"], x["price"], round(x["shares"], 6),
                                round(x["usd"], 6), round(x["fee"], 6), int(x["taker"]), iso(x["t"], True), x["otype"]])
    odd = ex is not None and any(r["chain"]["retry_from"] is not None or r["bucket"] for r in ex.records)     # (no exchange: the run stopped before it started)
    if ex is not None and ex.records and (cfg["record"].get("chain_csv") or odd):
        with open(os.path.join(run_dir, "chain.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "order", "bucket", "taker", "matched", "mined", "confirmed", "sent_again_from", "failed_at", "dollars",
                        "shares", "fee", "undone"])
            when = lambda t: iso(t, True) if t is not None and t < float("inf") else ""
            for r in ex.records:
                st = r["chain"]
                w.writerow([r["id"], r["order"][-10:], r["bucket"], int(r["taker"]), iso(r["t"], True), when(st["mined"]), when(st["confirmed"]),
                            when(st["retry_from"]), when(st["failed_at"]), round(r["dcash"], 6), round(r["dpos"], 6), round(r["fee"], 6),
                            int(r["void"])])
    if cfg["record"].get("balance_csv") and sim.balance_reads:
        with open(os.path.join(run_dir, "balance.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # (2.4) source: polymarket (its own read), chain (that read failed; the bot asked its node), none (both failed:
            # the bot's code counts 0.00), or empty (the bot's client handed its kept answer back)
            w.writerow(["asked", "answered", "asked_polymarket", "seen_at", "balance", "source"])
            for a, b, real, seen, val, *more in sim.balance_reads:
                w.writerow([f"{a:.6f}", f"{b:.6f}", int(real), "" if seen is None else f"{seen:.6f}", "" if val is None else round(val, 6),
                            more[0] if more else ("polymarket" if real else "")])
    if sim.work is not None:
        with open(os.path.join(run_dir, "work.csv"), "w", newline="", encoding="utf-8") as f:
            f.write("began_unix,seconds,woke_by\n")     # (both numbers in full: began + seconds is the clock's own sum)
            f.writelines(f"{a!r},{c!r},{k}\n" for a, c, k in sim.work)
    if sim.services is not None and sim.services.chain is not None and cfg["record"].get("chainlink_csv", True):
        with open(os.path.join(run_dir, "chainlink.csv"), "w", newline="", encoding="utf-8") as f:
            f.write("unix,what,price,round\n")         # (2.4) what the node sent the bot of the feed: a call's answer, a log
            f.writelines(f"{t!r},{what},{p!r},{r}\n" for t, what, p, r in sim.services.chain_rows)
    if cfg["record"].get("sockets_csv", True) and sim.services is not None:
        with open(os.path.join(run_dir, "sockets.csv"), "w", newline="", encoding="utf-8") as f:
            f.write("unix,socket,event,why,n\n")       # (the time in full: the exact lane takes it as the clock's own number)
            f.writelines(f"{t!r},{name},{ev},{str(why).replace(',', ';')},{n}\n" for t, name, ev, why, n in sim.services.sock_log)
    if cfg["record"].get("feed_csv") and sim.services is not None and sim.services.feed_log is not None:
        with open(os.path.join(run_dir, "feed.csv"), "w", newline="", encoding="utf-8") as f:
            f.write("unix,slug,outcome,kind,why,a,b\n")      # (2.4) what the book feed handed the bot, message by message
            f.writelines(f"{t!r},{slug},{out},{kind},{why},{a},{b}\n" for t, slug, out, kind, why, a, b in sim.services.feed_log)
    if cfg["record"].get("feed_csv") and sim.exchange is not None and getattr(sim.exchange, "note_log", None) is not None:
        by_tok = {}
        for m_ in sim.store.markets:
            by_tok[m_.up], by_tok[m_.down] = (m_.slug, "UP"), (m_.slug, "DOWN")
        with open(os.path.join(run_dir, "feed_notes.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)                          # (2.4) what the bot's own orders did to each book, as the feed was told
            w.writerow(["written", "unix", "slug", "outcome", "what", "key", "more"])
            for e in sim.exchange.note_log:
                slug, out = by_tok.get(e[2], ("", ""))
                w.writerow([repr(e[0]), repr(e[1]), slug, out, e[3], json.dumps(e[4]), json.dumps(list(e[5:]))])
    if cfg["record"].get("reads_csv"):
        with open(os.path.join(run_dir, "reads.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["what", "left", "looked_at", "back", "saw", "about"])      # (2.2) about: a price or book read's market, outcome, side
            us = lambda t: iso(t)[:-1] + ".%06d" % min(999999, int(round((t - int(t)) * 1e6))) + "Z"    # to the microsecond
            for what, a, b, c, saw, *more in sim.reads:
                w.writerow([what, us(a), us(b) if b is not None else "", us(c), saw, more[0] if more else ""])
    if cfg["record"]["equity_csv"]:
        with open(os.path.join(run_dir, "equity.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "paper_equity", "live_equity", "wallet_cash", "open_bets"])
            for row in rec["equity"]:
                w.writerow([iso(row[0])] + list(row[1:]))
    if cfg["record"]["windows_csv"]:
        with open(os.path.join(run_dir, "windows.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["slug", "tf", "start", "end", "winner", "result_at"])
            for m in sim.store.markets:
                if m.end > sim.t0 and m.start < sim.t_stop and ex is not None:
                    w.writerow([m.slug, m.tf, iso(m.start), iso(m.end), ex.winner(m) or "", iso(ex.resolve_time(m))])
    if cfg["record"]["requests"] and sim.services is not None:
        with open(os.path.join(run_dir, "requests.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["what", "times"])
            for k, v in sim.services.unknown.most_common():
                w.writerow([k, v])
            for a in sorted(set(sim.guard.tries)):
                w.writerow([f"network try refused: {a}", sim.guard.tries.count(a)])
        with open(os.path.join(run_dir, "telegram.txt"), "w", encoding="utf-8") as f:
            for t, text in sim.services.telegram:
                f.write(f"[{iso(t)}] {text}\n")
    extra = {"cycles": None, "error": None if error is None else f"{type(error).__name__}: {error}", "notes": rec["notes"][:20]}
    if rec.get("hand") is not None:                    # the hand at the wallet: every move it made
        hand = rec["hand"]
        hand.close()
        with open(os.path.join(run_dir, "withdrawals.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(hand.COLS)
            w.writerows(hand.table())
        extra["withdrawals"] = hand.summary()
    if sim.seam is not None:                           # the run's plug-ins: every change of on and off, every bet held
        if sim.seam.error and not extra["error"]:
            extra["error"] = sim.seam.error
        try:
            extra["switch"] = sim.seam.write(run_dir)
        except Exception as e:
            extra["notes"] = extra["notes"] + [f"plug-ins' record: {type(e).__name__}: {e}"]
    if cfg["cycles"]["enabled"]:
        days = max(1e-9, (sim.t_end - sim.t_start) / 86400.0)
        cy = {}
        for who in ("paper", "live"):
            w_ = [c for c in rec["cycles"] if c[1] == who]
            took = sum(c[3] for c in w_ if c[2] == "withdraw")
            cy[who] = {"withdrawals": sum(1 for c in w_ if c[2] == "withdraw"), "blown": sum(1 for c in w_ if c[2] == "blown"),
                       "taken_out": round(took, 2), "put_back": round(sum(c[3] for c in w_ if c[2] == "blown"), 2),
                       "starts_a_day": round((took - sum(c[3] for c in w_ if c[2] == "blown")) / float(cfg["cycles"]["start"]) / days, 4)}
        extra["cycles"] = cy
    summ = {"error": extra["error"]}
    if main is not None and ex is not None:
        try:
            summ = summarize(sim, main, trades, wall, extra)
        except Exception as e:
            summ = dict(extra, error=(extra["error"] or "") + f" | summary: {type(e).__name__}: {e}")
    json.dump(summ, open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8"), indent=2, default=str)
    here = os.path.dirname(os.path.abspath(__file__))
    man = {"sim_version": S.VERSION, "python": sys.version.split()[0], "made": iso(REAL_TIME()),
           "bot_files": hashes, "bot_fingerprint": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16],
           "kits": list(kit_record),                   # what was put into the run's copy of the bot ([kits]); bot_files are the copy's, kits in
           "bot_fingerprint_as_given": (hashlib.sha256(json.dumps(given, sort_keys=True).encode()).hexdigest()[:16] if given is not None else None),
           "sim_files": {f: _sha(os.path.join(here, f))[:16] for f in sorted(os.listdir(here)) if f.endswith(".py")},
           "data": {"folder": cfg["run"]["data"], "info": sim.store.info}, "seed": sim.seed,
           "settings_fingerprint": hashlib.sha256(json.dumps(S.flat(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]}
    json.dump(man, open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8"), indent=2, default=str)


if __name__ == "__main__":
    import json as _json, sys as _sys
    if len(_sys.argv) == 3 and _sys.argv[1] == "--child":
        _child(_sys.argv[2])
    elif len(_sys.argv) == 3 and _sys.argv[1] == "--child-once":
        _req = _json.loads(_sys.stdin.read())
        try:
            _out = _load_view(_sys.argv[2], _req["found"], _req.get("consts") or [])
        except BaseException as _e:
            _out = {"error": f"{type(_e).__name__}: {_e}"[:400]}
        _sys.stdout.write(_json.dumps(_out, default=str) + "\n")
        _sys.stdout.flush()
