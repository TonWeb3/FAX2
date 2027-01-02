#!/usr/bin/env python3
"""Local FastAPI Dashboard for the GTD-main Paper Backtester.

Matches GTD-main's FastAPI + Jinja2Templates + Tailwind + Alpine.js architecture.
Runs simulated paper-only backtests against real Telonex market data.
Binds strictly to 127.0.0.1 by default (single-user local research tool).

TODO(security): Authentication (login/OAuth/MFA) and HTTPS/TLS termination are
omitted because this dashboard binds strictly to loopback (127.0.0.1) for local
backtesting. Do NOT expose this server on 0.0.0.0 or a public network without
adding authenticated sessions, TLS, and a reverse proxy.
"""

from __future__ import annotations

import collections
import datetime as dt
import hmac
import io
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.background import BackgroundTask

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backtest import (
    TOGGLE_CONFLICT_NOTES,
    TRADING_TOGGLE_DEFAULTS,
    TRADING_TOGGLE_GROUPS,
    TRADING_TOGGLE_META,
    _collect_run_metrics,
    _warnings_for_period,
    export_results,
    export_toggle_comparison,
    resolve_flip_params,
    resolve_halt_params,
    resolve_individual_toggles,
    resolve_underdog_params,
    run_fast_sweep,
    run_simulation,
    run_toggle_comparison_suite,
)
from fetch_data import _resolve_api_key, load_config, prepare_dataset, resolve_path, verify_original_bot

UTC = dt.timezone.utc
CONFIG_PATH = BASE_DIR / "config.json"
TEMPLATES_DIR = BASE_DIR / "templates"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SAFE_REL_RE = re.compile(r"^[a-zA-Z0-9._/\-]*$")
ALLOWED_METHODS = {"GET", "POST", "HEAD"}
CSRF_COOKIE_NAME = "pob_csrf"
CSRF_HEADER_NAME = "x-csrf-token"

# TODO(security): Tailwind Play CDN & Alpine.js CDN require 'unsafe-inline'/'unsafe-eval'.
# Self-host compiled CSS/JS if this dashboard is ever hardened for non-localhost use.
CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

DOWNLOAD_CATALOG: List[Tuple[str, str, str, str, str]] = [
    ("reports", "summary_report", "summary_report.md", "Paper Backtest Report (.md)", "text/markdown"),
    ("reports", "toggle_comparison_md", "toggle_comparison.md", "Per-Toggle Comparison Report (.md)", "text/markdown"),
    ("reports", "best_worst_days_md", "best_worst_days.md", "Best & Worst Days Report — Summary & Trades (.md)", "text/markdown"),
    ("results", "toggle_comparison_csv", "toggle_comparison.csv", "Per-Toggle Comparison (.csv)", "text/csv"),
    ("results", "best_worst_days_csv", "best_worst_days.csv", "Best & Worst Days Summary (.csv)", "text/csv"),
    ("results", "best_worst_days_trades_csv", "best_worst_days_trades.csv", "Best & Worst Days Trades (.csv)", "text/csv"),
    ("results", "trades_csv", "trades.csv", "Paper Trades (.csv)", "text/csv"),
    ("results", "orders_csv", "orders.csv", "Orders Log (.csv)", "text/csv"),
    ("results", "fills_csv", "fills.csv", "Fills Log (.csv)", "text/csv"),
    ("results", "equity_csv", "equity_curve.csv", "Equity Curve (.csv)", "text/csv"),
    ("results", "run_summary_json", "run_summary.json", "Run Summary (.json)", "application/json"),
    ("results", "day_rank_csv", "day_rank.csv", "Day / Span Ranking (.csv)", "text/csv"),
    ("results", "app_log", "runs/single/logs/app.log", "Simulation App Log (.log)", "text/plain"),
    ("bundles", "all_results_zip", "__zip_results__", "All Results Bundle (.zip)", "application/zip"),
    ("data", "prepared_data_zip", "__zip_data__", "Downloaded & Prepared Data (.zip)", "application/zip"),
]
DOWNLOAD_MAP = {key: (group, rel, label, mime) for group, key, rel, label, mime in DOWNLOAD_CATALOG}
MAX_ZIP_BYTES = 500 * 1024 * 1024


class _RunState:
    STAGES = ("downloading", "preparing", "running", "exporting")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running: bool = False
        self.stop_requested: bool = False
        self.phase: str = "idle"
        self.all_toggles: bool = False
        self.start_date: str = ""
        self.end_date: str = ""
        self.started_at: Optional[str] = None
        self.finished_at: Optional[str] = None
        self.last_error: Optional[str] = None
        self.stage_done: int = 0
        self.stage_total: int = 0
        self.stage_pct: float = 0.0
        self.overall_pct: float = 0.0
        self.stage_message: str = ""
        self.dl_fetched: int = 0
        self.dl_cached: int = 0
        self.dl_failed: int = 0
        self.stages: Dict[str, str] = {s: "pending" for s in self.STAGES}
        self.logs: Deque[str] = collections.deque(maxlen=2500)
        self.thread: Optional[threading.Thread] = None

    def reset_for_run(self, all_toggles: bool, start_date: str, end_date: str) -> None:
        self.running = True
        self.stop_requested = False
        self.phase = "downloading"
        self.all_toggles = all_toggles
        self.start_date = start_date
        self.end_date = end_date
        self.started_at = dt.datetime.now(UTC).isoformat(timespec="seconds")
        self.finished_at = None
        self.last_error = None
        self.stage_done = 0
        self.stage_total = 0
        self.stage_pct = 0.0
        self.overall_pct = 0.0
        self.stage_message = "Checking Telonex data cache..."
        self.dl_fetched = 0
        self.dl_cached = 0
        self.dl_failed = 0
        self.stages = {s: ("active" if s == "downloading" else "pending") for s in self.STAGES}
        self.logs.clear()

    def update_progress(self, stage: str, done: int, total: int, message: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        weights = {
            "downloading": (0.0, 40.0),
            "preparing": (40.0, 55.0),
            "running": (55.0, 95.0),
            "exporting": (95.0, 100.0),
        }
        total_i = max(0, int(total))
        done_i = max(0, min(int(done), total_i)) if total_i else max(0, int(done))
        pct = (100.0 * done_i / total_i) if total_i > 0 else 0.0
        with self.lock:
            self.phase = stage
            self.stage_done = done_i
            self.stage_total = total_i
            self.stage_pct = round(pct, 1)
            if stage in weights:
                lo, hi = weights[stage]
                self.overall_pct = round(lo + (hi - lo) * (pct / 100.0), 1)
            if message:
                self.stage_message = str(message)[:180]
            if extra:
                if "fetched" in extra:
                    self.dl_fetched = int(extra["fetched"])
                if "cached" in extra:
                    self.dl_cached = int(extra["cached"])
                if "failed" in extra:
                    self.dl_failed = int(extra["failed"])
            if stage in self.STAGES:
                idx = self.STAGES.index(stage)
                for i, s in enumerate(self.STAGES):
                    if i < idx:
                        self.stages[s] = "done"
                    elif i == idx:
                        self.stages[s] = "done" if (total_i > 0 and done_i >= total_i and stage == "exporting") else "active"
                    else:
                        self.stages[s] = "pending"

    def mark_finished(self, status: str, message: str = "", error: Optional[str] = None) -> None:
        with self.lock:
            self.phase = status
            if error:
                self.last_error = str(error)
                for s in self.STAGES:
                    if self.stages.get(s) == "active":
                        self.stages[s] = "error"
            elif status == "done":
                self.overall_pct = 100.0
                self.stage_pct = 100.0
                self.stages = {s: "done" for s in self.STAGES}
            if message:
                self.stage_message = str(message)[:180]
            self.running = False
            self.stop_requested = False
            self.finished_at = dt.datetime.now(UTC).isoformat(timespec="seconds")

    def append_log(self, line: str) -> None:
        text = str(line).rstrip("\r\n")
        if not text:
            return
        try:
            cfg = load_config(str(CONFIG_PATH))
            cfg_key = str((cfg.get("telonex") or {}).get("api_key") or "").strip()
        except Exception:
            cfg_key = ""
        if cfg_key and len(cfg_key) >= 8 and cfg_key in text:
            text = text.replace(cfg_key, "[REDACTED]")
        stamp = dt.datetime.now(UTC).strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{stamp}] {text}")

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "stop_requested": self.stop_requested,
                "phase": self.phase,
                "all_toggles": self.all_toggles,
                "start_date": self.start_date,
                "end_date": self.end_date,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "last_error": self.last_error,
                "stage_done": self.stage_done,
                "stage_total": self.stage_total,
                "stage_pct": self.stage_pct,
                "overall_pct": self.overall_pct,
                "stage_message": self.stage_message,
                "dl_fetched": self.dl_fetched,
                "dl_cached": self.dl_cached,
                "dl_failed": self.dl_failed,
                "stages": dict(self.stages),
                "log_count": len(self.logs),
            }


class _LogStream(io.TextIOBase):
    def __init__(self, state: _RunState, orig: io.TextIOBase) -> None:
        self._state = state
        self._orig = orig
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        try:
            self._orig.write(s)
        except Exception:
            pass
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._state.append_log(line)
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            self._state.append_log(self._buf)
            self._buf = ""
        try:
            self._orig.flush()
        except Exception:
            pass


class _RateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = time.monotonic()
        with self._lock:
            dq = self._hits.setdefault(key, collections.deque())
            while dq and now - dq[0] > window_s:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            return True


_STATE = _RunState()
_RATE = _RateLimiter()
_CONFIG_LOCK = threading.Lock()
_SESSION_CSRF_TOKENS: Dict[str, float] = {}
_CSRF_LOCK = threading.Lock()
_CSRF_TTL_S = 12 * 3600.0


def _issue_csrf_token(existing: Optional[str]) -> str:
    now = time.monotonic()
    with _CSRF_LOCK:
        expired = [tok for tok, ts in _SESSION_CSRF_TOKENS.items() if now - ts > _CSRF_TTL_S]
        for tok in expired:
            _SESSION_CSRF_TOKENS.pop(tok, None)
        if existing and existing in _SESSION_CSRF_TOKENS:
            _SESSION_CSRF_TOKENS[existing] = now
            return existing
        tok = secrets.token_urlsafe(32)
        _SESSION_CSRF_TOKENS[tok] = now
        return tok


def _verify_csrf(request: Request) -> None:
    cookie_tok = request.cookies.get(CSRF_COOKIE_NAME, "")
    header_tok = request.headers.get(CSRF_HEADER_NAME, "")
    if not cookie_tok or not header_tok:
        raise HTTPException(status_code=403, detail="Missing CSRF token. Refresh the page and retry.")
    with _CSRF_LOCK:
        valid = cookie_tok in _SESSION_CSRF_TOKENS
    if not valid or not hmac.compare_digest(cookie_tok, header_tok):
        raise HTTPException(status_code=403, detail="Invalid CSRF token. Refresh the page and retry.")


def _get_dirs(cfg: Dict[str, Any]) -> Tuple[Path, Path]:
    paths = cfg.get("paths") or {}
    return resolve_path(paths.get("data_dir", "data"), "data"), resolve_path(paths.get("output_dir", "results"), "results")


def _is_within(path: Path, base: Path) -> bool:
    try:
        return str(path.resolve()).startswith(str(base.resolve()) + os.sep)
    except OSError:
        return False


def _load_safe_config() -> Dict[str, Any]:
    with _CONFIG_LOCK:
        return load_config(str(CONFIG_PATH))


def _save_config(cfg: Dict[str, Any]) -> None:
    with _CONFIG_LOCK:
        tmp = CONFIG_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, CONFIG_PATH)


def _telonex_key_info(cfg: Dict[str, Any]) -> Dict[str, Any]:
    active = str((cfg.get("telonex") or {}).get("api_key") or "").strip()
    source = "config.json" if active else "none"
    # Never return the full key — only presence, source, and last-4 hint.
    hint = f"••••{active[-4:]}" if len(active) >= 10 else ("••••" if active else "")
    return {"is_set": bool(active), "source": source, "hint": hint}


def _telonex_key_set(cfg: Dict[str, Any]) -> bool:
    return bool(_resolve_api_key(cfg))


def _save_config_api_key(api_key: str) -> Dict[str, Any]:
    """Saves or clears telonex.api_key directly in config.json (as original POB does)."""
    cfg = _load_safe_config()
    tel = dict(cfg.get("telonex") or {})
    tel["api_key"] = api_key
    cfg["telonex"] = tel
    _save_config(cfg)
    return cfg


def _bot_dir_status(cfg: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        p = verify_original_bot(cfg)
        n_mods = len(list(p.glob("bot_*.py")))
        return True, f"Integrated ({n_mods} modules)"
    except FileNotFoundError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Unavailable ({type(exc).__name__})"


def _dir_stats(directory: Path) -> Dict[str, Any]:
    if not directory.is_dir():
        return {"exists": False, "files": 0, "size_bytes": 0}
    count = 0
    total = 0
    for root, dirs, files in os.walk(directory.resolve(), followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in files:
            fp = Path(root) / fn
            if fp.is_symlink():
                continue
            try:
                total += int(fp.stat().st_size)
                count += 1
            except OSError:
                continue
    return {"exists": count > 0, "files": count, "size_bytes": total}


def _count_csv_rows(path: Path) -> Optional[int]:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return None


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return default if (x != x or x in (float("inf"), float("-inf"))) else x
    except (TypeError, ValueError):
        return default


def _df_records(path: Path, limit: int = 300, tail: bool = False) -> Tuple[List[Dict[str, Any]], int]:
    if not path.is_file():
        return [], 0
    try:
        df = pd.read_csv(path)
    except Exception:
        return [], 0
    total = int(len(df))
    if total == 0:
        return [], 0
    sub = df.tail(limit) if tail else df.head(limit)
    records: List[Dict[str, Any]] = []
    for rec in sub.to_dict(orient="records"):
        clean: Dict[str, Any] = {}
        for k, v in rec.items():
            if pd.isna(v):
                clean[str(k)] = None
            elif isinstance(v, (bool, int, str)):
                clean[str(k)] = v
            else:
                try:
                    fv = float(v)
                    clean[str(k)] = None if (fv != fv or fv in (float("inf"), float("-inf"))) else round(fv, 6)
                except (TypeError, ValueError):
                    clean[str(k)] = str(v)
        records.append(clean)
    return records, total


def _downsample_equity(path: Path, max_points: int = 240) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    if df.empty or "paper_equity" not in df.columns:
        return []
    n = len(df)
    if n > max_points:
        step = max(1, n // max_points)
        idx = list(range(0, n, step))
        if idx[-1] != n - 1:
            idx.append(n - 1)
        df = df.iloc[idx]
    return [
        {"time": str(row.get("time", "")), "paper_equity": _clean_float(row.get("paper_equity"), 0.0)}
        for _, row in df.iterrows()
    ]


def _build_zip_temp(source_dir: Path, prefix: str) -> Path:
    if not source_dir.is_dir():
        raise HTTPException(status_code=404, detail="Directory is empty — nothing to download yet.")
    base = source_dir.resolve()
    fd, tmp_name = tempfile.mkstemp(prefix=f"pob_{prefix}_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)
    total_bytes = 0
    added = 0
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(base, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
                for fn in sorted(files):
                    fp = Path(root) / fn
                    if fp.is_symlink() or not _is_within(fp, base):
                        continue
                    try:
                        total_bytes += int(fp.stat().st_size)
                    except OSError:
                        continue
                    if total_bytes > MAX_ZIP_BYTES:
                        raise HTTPException(status_code=413, detail="Archive exceeds 500 MB safety limit. Download individual files instead.")
                    zf.write(fp, arcname=fp.relative_to(base).as_posix())
                    added += 1
        if added == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=404, detail="No files available to bundle yet.")
        return tmp_path
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Failed to create download archive.")


def _cleanup_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_all_toggles: bool
    toggles: Dict[str, bool] = Field(default_factory=dict)
    order_type: Literal["FAK", "FOK"] = "FAK"
    timeframe: Literal[5, 15]
    start_date: str
    end_date: str
    initial_balance: float = Field(ge=1.0, le=10_000_000.0)
    risk_type: Literal["percent", "fixed"]
    risk_value: float = Field(gt=0.0, le=10_000_000.0)
    workers: int = Field(ge=1, le=32)
    engine_mode: Literal["exact", "fast"] = "exact"
    parallel_days: bool = True
    seed: int = Field(ge=0, le=2_147_483_647)
    warmup_min: float = Field(ge=0.0, le=240.0)
    tail_min: float = Field(ge=0.0, le=240.0)
    telonex_book: Literal["book_snapshot_full", "book_snapshot_top_of_book"]
    telonex_binance: Literal["telonex", "public"]
    telonex_quotes: Literal["all", "changes"]
    telonex_levels: int = Field(ge=0, le=200)
    telonex_no_trades: bool = False
    latency_settings: str = ""
    halt_daily_stoploss_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    halt_max_daily_loss_usd: float = Field(default=0.0, ge=0.0, le=10_000_000.0)
    halt_max_drawdown_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    halt_max_consecutive_losses: int = Field(default=0, ge=0, le=1000)
    halt_cooldown_minutes: int = Field(default=60, ge=1, le=10080)
    halt_max_open_usd: float = Field(default=0.0, ge=0.0, le=10_000_000.0)
    flip_min_conviction: float = Field(default=0.8, ge=0.0, le=1.0)
    flip_min_minutes_left: float = Field(default=9.0, ge=0.0, le=60.0)
    underdog_take_profit_cents: float = Field(default=25.0, ge=0.0, le=99.0)
    underdog_stop_loss_pct: float = Field(default=50.0, ge=0.0, le=100.0)

    @field_validator("start_date", "end_date")
    @classmethod
    def _validate_date(cls, v: str) -> str:
        s = v.strip()
        if not DATE_RE.match(s):
            raise ValueError("Dates must use YYYY-MM-DD format.")
        dt.date.fromisoformat(s)
        return s

    @field_validator("latency_settings")
    @classmethod
    def _validate_rel_path(cls, v: str) -> str:
        s = v.strip()
        if not s:
            return ""
        if ".." in s or s.startswith(("/", "\\")) or ":" in s or not SAFE_REL_RE.match(s):
            raise ValueError("latency_settings must be a safe relative path inside the project folder.")
        return s

    @field_validator("toggles")
    @classmethod
    def _validate_toggle_keys(cls, v: Dict[str, bool]) -> Dict[str, bool]:
        unknown = [k for k in v.keys() if k not in TRADING_TOGGLE_DEFAULTS]
        if unknown:
            raise ValueError(f"Unknown toggle key(s): {', '.join(sorted(unknown))}")
        return {k: bool(val) for k, val in v.items()}


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_date: Optional[str] = None
    end_date: Optional[str] = None

    @field_validator("start_date", "end_date")
    @classmethod
    def _validate_opt_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        if not DATE_RE.match(s):
            raise ValueError("Dates must use YYYY-MM-DD format.")
        dt.date.fromisoformat(s)
        return s


class TelonexKeyUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(max_length=256)
    action: Literal["save", "clear"] = "save"

    @field_validator("api_key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        s = v.strip()
        if any(c in s for c in ("\r", "\n", "\x00", " ", "\t")):
            raise ValueError("API key must not contain spaces or line breaks.")
        return s


def _run_backtest_job(cfg: Dict[str, Any], all_toggles: bool) -> None:
    orig_stdout = sys.stdout
    stream = _LogStream(_STATE, orig_stdout)

    def _progress_cb(stage: str, done: int, total: int, message: str = "", extra: Optional[Dict[str, Any]] = None) -> None:
        _STATE.update_progress(stage, done, total, message, extra)

    def _stop_check() -> bool:
        with _STATE.lock:
            return _STATE.stop_requested

    try:
        sys.stdout = stream
        _STATE.append_log(
            f"Starting paper backtest: {cfg['start_date']} -> {cfg['end_date']} (UTC) | "
            f"tf={cfg['timeframe']}m | order_type={cfg.get('order_type', 'FAK')} | "
            f"mode={'ALL TOGGLES SEPARATELY' if all_toggles else 'ACTIVE SETTINGS TOGGLES'}"
        )

        bot_dir = verify_original_bot(cfg)
        _, out_dir = _get_dirs(cfg)
        out_dir.mkdir(parents=True, exist_ok=True)

        if _stop_check():
            raise InterruptedError("Stopped by user before data download.")

        data_dir, start_utc, end_utc = prepare_dataset(cfg, progress_cb=_progress_cb, stop_check=_stop_check)

        if _stop_check():
            raise InterruptedError("Stopped by user after data preparation.")

        engine_mode = str(cfg.get("engine_mode", "exact")).lower()
        if engine_mode == "fast":
            res_obj = run_fast_sweep(
                cfg, data_dir, start_utc, end_utc,
                all_toggles=all_toggles, progress_cb=_progress_cb, stop_check=_stop_check,
            )
            _STATE.update_progress("exporting", 0, 1, "Exporting fast sweep report & CSVs...")
            report_path = export_toggle_comparison(res_obj, out_dir) if all_toggles else export_results(res_obj, out_dir)
            _STATE.update_progress("exporting", 1, 1, f"Exported {report_path.name}")
            _STATE.append_log(f"Fast sweep complete ({res_obj.get('device')}). Report saved: {report_path.name}")
        elif all_toggles:
            suite = run_toggle_comparison_suite(cfg, bot_dir, data_dir, start_utc, end_utc,
                                                progress_cb=_progress_cb, stop_check=_stop_check)
            _STATE.update_progress("exporting", 0, 1, "Exporting per-toggle comparison report & CSV...")
            report_path = export_toggle_comparison(suite, out_dir)
            _STATE.update_progress("exporting", 1, 1, f"Exported {report_path.name}")
            _STATE.append_log(f"Per-toggle comparison complete. Report saved: {report_path.name}")
        else:
            results = run_simulation(cfg, bot_dir, data_dir, start_utc, end_utc,
                                     progress_cb=_progress_cb, stop_check=_stop_check)
            _STATE.update_progress("exporting", 0, 1, "Exporting paper report, trades, orders, fills, and equity CSVs...")
            report_path = export_results(results, out_dir)
            err = (results.get("metrics") or {}).get("error")
            if err:
                _STATE.append_log(f"Backtest finished with runtime error: {err}")
                _STATE.mark_finished("error", message="Simulation reported an error.", error=str(err))
                return
            _STATE.update_progress("exporting", 1, 1, f"Exported {report_path.name}")
            _STATE.append_log(f"Paper backtest complete. Report saved: {report_path.name}")

        if _stop_check():
            _STATE.mark_finished("stopped", message="Stopped by user.")
        else:
            _STATE.mark_finished("done", message="Backtest complete — results and downloads are ready.")
    except InterruptedError as exc:
        _STATE.append_log(str(exc))
        _STATE.mark_finished("stopped", message=str(exc))
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _STATE.append_log(f"ERROR: {msg}")
        _STATE.mark_finished("error", message="Backtest failed — see details.", error=msg)
    finally:
        stream.flush()
        sys.stdout = orig_stdout


app = FastAPI(title="GTD-main Paper Backtester", docs_url=None, redoc_url=None, openapi_url=None)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    if request.method not in ALLOWED_METHODS:
        return JSONResponse({"detail": "Method not allowed"}, status_code=405)
    client_ip = request.client.host if request.client else "local"
    limit = 30 if request.method == "POST" else 240
    if not _RATE.allow(f"{client_ip}:{request.method}", limit=limit, window_s=60.0):
        return JSONResponse({"detail": "Rate limit exceeded. Slow down and retry."}, status_code=429)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = CSP_POLICY
    if request.url.path.startswith("/api/") or request.url.path in ("/", "/settings"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def page_index(request: Request):
    csrf_tok = _issue_csrf_token(request.cookies.get(CSRF_COOKIE_NAME))
    resp = templates.TemplateResponse(request, "index.html", {"csrf_token": csrf_tok})
    resp.set_cookie(CSRF_COOKIE_NAME, csrf_tok, httponly=True, samesite="strict", path="/")
    return resp


@app.get("/settings")
def page_settings(request: Request):
    csrf_tok = _issue_csrf_token(request.cookies.get(CSRF_COOKIE_NAME))
    resp = templates.TemplateResponse(request, "settings.html", {"csrf_token": csrf_tok})
    resp.set_cookie(CSRF_COOKIE_NAME, csrf_tok, httponly=True, samesite="strict", path="/")
    return resp


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    cfg = _load_safe_config()
    data_dir, out_dir = _get_dirs(cfg)
    bot_ok, bot_label = _bot_dir_status(cfg)
    resolved = resolve_individual_toggles(cfg)
    active_labels = [TRADING_TOGGLE_META[k]["label"] for k, v in resolved.items() if v]
    return {
        "run": _STATE.snapshot(),
        "config": {
            "timeframe": int(cfg.get("timeframe", 15)),
            "symbol": str(cfg.get("symbol", "BTCUSDT")),
            "order_type": str(cfg.get("order_type", "FAK")),
            "start_date": str(cfg.get("start_date", "")),
            "end_date": str(cfg.get("end_date", "")),
            "initial_balance": float(cfg.get("initial_balance", 1000.0)),
            "engine_mode": str(cfg.get("engine_mode", "exact")),
            "parallel_days": bool(cfg.get("parallel_days", True)),
            "use_all_toggles": bool(cfg.get("use_all_toggles", False)),
            "active_toggles": len(active_labels),
            "total_toggles": len(TRADING_TOGGLE_DEFAULTS),
            "active_toggle_labels": active_labels,
        },
        "checks": {
            "telonex_key_set": _telonex_key_set(cfg),
            "bot_ok": bot_ok,
            "bot_label": bot_label,
            "data_cache": _dir_stats(data_dir),
            "results_dir": _dir_stats(out_dir),
        },
    }


@app.get("/api/settings")
def api_get_settings() -> Dict[str, Any]:
    cfg = _load_safe_config()
    toggles = resolve_individual_toggles(cfg)
    tel = cfg.get("telonex") or {}
    risk = cfg.get("risk") or {}
    halt = resolve_halt_params(cfg)
    flip = resolve_flip_params(cfg)
    underdog = resolve_underdog_params(cfg)
    key_info = _telonex_key_info(cfg)
    return {
        "use_all_toggles": bool(cfg.get("use_all_toggles", False)),
        "toggles": toggles,
        "toggle_groups": TRADING_TOGGLE_GROUPS,
        "conflict_notes": TOGGLE_CONFLICT_NOTES,
        "telonex_key_set": key_info["is_set"],
        "telonex_key_source": key_info["source"],
        "telonex_key_hint": key_info["hint"],
        "settings": {
            "order_type": str(cfg.get("order_type", "FAK")) if str(cfg.get("order_type", "FAK")) in ("FAK", "FOK") else "FAK",
            "timeframe": int(cfg.get("timeframe", 15)),
            "start_date": str(cfg.get("start_date", "")),
            "end_date": str(cfg.get("end_date", "")),
            "initial_balance": float(cfg.get("initial_balance", 1000.0)),
            "risk_type": str(risk.get("type", "percent")),
            "risk_value": float(risk.get("value", 10.0)),
            "workers": int(cfg.get("workers", 4)),
            "engine_mode": str(cfg.get("engine_mode", "exact")) if str(cfg.get("engine_mode", "exact")) in ("exact", "fast") else "exact",
            "parallel_days": bool(cfg.get("parallel_days", True)),
            "seed": int(cfg.get("seed", 1)),
            "warmup_min": float(cfg.get("warmup_min", 20.0)),
            "tail_min": float(cfg.get("tail_min", 20.0)),
            "telonex_book": str(tel.get("book", "book_snapshot_full")),
            "telonex_binance": str(tel.get("binance", "telonex")) if str(tel.get("binance", "telonex")) in ("telonex", "public") else "telonex",
            "telonex_quotes": str(tel.get("quotes", "all")),
            "telonex_levels": int(tel.get("levels", 0)),
            "telonex_no_trades": bool(tel.get("no_trades", False)),
            "latency_settings": str(cfg.get("latency_settings", "")),
            "halt_daily_stoploss_pct": float(halt["daily_stoploss_pct"]),
            "halt_max_daily_loss_usd": float(halt["max_daily_loss_usd"]),
            "halt_max_drawdown_pct": float(halt["max_drawdown_pct"]),
            "halt_max_consecutive_losses": int(halt["max_consecutive_losses"]),
            "halt_cooldown_minutes": int(halt["cooldown_minutes"]),
            "halt_max_open_usd": float(halt["max_open_usd"]),
            "flip_min_conviction": float(flip["min_conviction"]),
            "flip_min_minutes_left": float(flip["min_minutes_left"]),
            "underdog_take_profit_cents": float(underdog["take_profit_cents"]),
            "underdog_stop_loss_pct": float(underdog["stop_loss_pct"]),
        },
    }


@app.post("/api/settings")
def api_save_settings(payload: SettingsUpdate, request: Request) -> Dict[str, Any]:
    _verify_csrf(request)
    if payload.end_date <= payload.start_date:
        raise HTTPException(status_code=400, detail="End Date must be after Start Date (UTC, exclusive).")
    if payload.risk_type == "percent" and payload.risk_value > 100.0:
        raise HTTPException(status_code=400, detail="Percent risk value must be between 0 and 100.")
    if payload.latency_settings:
        lat_p = resolve_path(payload.latency_settings, payload.latency_settings)
        if not _is_within(lat_p, BASE_DIR):
            raise HTTPException(status_code=400, detail="latency_settings path must stay inside the project folder.")

    cfg = _load_safe_config()
    cfg["use_all_toggles"] = bool(payload.use_all_toggles)
    merged = {k: bool(payload.toggles.get(k, (cfg.get("toggles") or {}).get(k, d))) for k, d in TRADING_TOGGLE_DEFAULTS.items()}
    if merged.get("longshot.only_without_regular_trade"):
        merged["longshot.require_regular_trade"] = False
    if merged.get("ev.parkinson_vol_enabled"):
        merged["ev.regime_vol_drift_enabled"] = False
    cfg["toggles"] = merged
    cfg["order_type"] = payload.order_type
    cfg["timeframe"] = int(payload.timeframe)
    cfg["start_date"] = payload.start_date
    cfg["end_date"] = payload.end_date
    cfg["initial_balance"] = float(payload.initial_balance)
    cfg["risk"] = {"type": payload.risk_type, "value": float(payload.risk_value)}
    cfg["workers"] = int(payload.workers)
    cfg["engine_mode"] = payload.engine_mode
    cfg["parallel_days"] = bool(payload.parallel_days)
    cfg["seed"] = int(payload.seed)
    cfg["warmup_min"] = float(payload.warmup_min)
    cfg["tail_min"] = float(payload.tail_min)
    cfg["latency_settings"] = payload.latency_settings
    cfg["halt"] = {
        "daily_stoploss_pct": float(payload.halt_daily_stoploss_pct),
        "max_daily_loss_usd": float(payload.halt_max_daily_loss_usd),
        "max_drawdown_pct": float(payload.halt_max_drawdown_pct),
        "max_consecutive_losses": int(payload.halt_max_consecutive_losses),
        "cooldown_minutes": int(payload.halt_cooldown_minutes),
        "max_open_usd": float(payload.halt_max_open_usd),
    }
    cfg["flip"] = {
        "min_conviction": float(payload.flip_min_conviction),
        "min_minutes_left": float(payload.flip_min_minutes_left),
    }
    cfg["underdog"] = {
        "take_profit_cents": float(payload.underdog_take_profit_cents),
        "stop_loss_pct": float(payload.underdog_stop_loss_pct),
    }

    tel = dict(cfg.get("telonex") or {})
    tel["book"] = payload.telonex_book
    tel["binance"] = payload.telonex_binance
    tel["quotes"] = payload.telonex_quotes
    tel["levels"] = int(payload.telonex_levels)
    tel["no_trades"] = bool(payload.telonex_no_trades)
    cfg["telonex"] = tel

    _save_config(cfg)
    _STATE.append_log(
        f"Settings saved (use_all_toggles={cfg['use_all_toggles']}, order_type={cfg['order_type']}, "
        f"tf={cfg['timeframe']}m, {cfg['start_date']}->{cfg['end_date']})."
    )
    return {"ok": True, "use_all_toggles": cfg["use_all_toggles"], "toggles": cfg["toggles"]}


@app.post("/api/telonex-key")
def api_save_telonex_key(payload: TelonexKeyUpdate, request: Request) -> Dict[str, Any]:
    _verify_csrf(request)
    if payload.action == "clear":
        cfg = _save_config_api_key("")
        _STATE.append_log("Telonex API key cleared from config.json.")
        return {"ok": True, **_telonex_key_info(cfg)}
    if len(payload.api_key) < 8:
        raise HTTPException(status_code=400, detail="Enter a valid Telonex API key (at least 8 characters).")
    cfg = _save_config_api_key(payload.api_key)
    _STATE.append_log("Telonex API key updated in config.json.")
    return {"ok": True, **_telonex_key_info(cfg)}


def _preflight_issues(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    sd = str(cfg.get("start_date") or "").strip()
    ed = str(cfg.get("end_date") or "").strip()
    sd_ok = bool(DATE_RE.match(sd))
    ed_ok = bool(DATE_RE.match(ed))
    if not sd_ok:
        issues.append({"field": "start_date", "title": "Start Date missing or invalid", "message": "Enter a valid UTC Start Date (YYYY-MM-DD).", "hint": "Pick a Start Date on the dashboard run bar."})
    if not ed_ok:
        issues.append({"field": "end_date", "title": "End Date missing or invalid", "message": "Enter a valid UTC End Date (YYYY-MM-DD).", "hint": "Pick an End Date on the dashboard run bar."})
    if sd_ok and ed_ok and ed <= sd:
        issues.append({"field": "date_range", "title": "Invalid Date Range", "message": f"End Date ({ed}) must be after Start Date ({sd}).", "hint": "End Date is exclusive in UTC (e.g. 2026-12-09 to 2026-12-10 runs 1 full day)."})

    if not _telonex_key_set(cfg):
        issues.append({
            "field": "telonex_api_key",
            "title": "Telonex API key is not set",
            "message": "A Telonex API key is required to fetch real market data (no synthetic data is used).",
            "hint": "Add your key on the Settings page (saves directly to config.json under telonex.api_key).",
        })

    bot_ok, bot_label = _bot_dir_status(cfg)
    if not bot_ok:
        issues.append({
            "field": "strategy_files",
            "title": "Integrated strategy files missing",
            "message": bot_label,
            "hint": "Restore strategy_main.py, strategy_config.json, and bot_*.py inside the POB folder.",
        })

    lat = str(cfg.get("latency_settings") or "").strip()
    if lat:
        lat_p = resolve_path(lat, lat)
        if not _is_within(lat_p, BASE_DIR) or not lat_p.is_file():
            issues.append({"field": "latency_settings", "title": "Latency settings file not found", "message": f"'{lat}' was not found inside the project folder.", "hint": "Clear latency_settings in Settings or generate it first."})

    if float(cfg.get("initial_balance", 0)) < 1.0:
        issues.append({"field": "balance", "title": "Invalid starting balance", "message": "Starting paper balance must be at least $1.00.", "hint": "Update Starting Balance in Settings."})

    risk = cfg.get("risk") or {}
    r_val = float(risk.get("value", 0))
    if r_val <= 0 or (str(risk.get("type", "percent")) == "percent" and r_val > 100):
        issues.append({"field": "risk", "title": "Invalid risk setting", "message": "Risk value must be > 0 (and <= 100 when Risk Type is percent).", "hint": "Update Risk Type / Risk Value in Settings."})
    return issues


@app.post("/api/run")
def api_run(payload: RunRequest, request: Request):
    _verify_csrf(request)
    cfg = _load_safe_config()

    changed = False
    if payload.start_date is not None:
        cfg["start_date"] = payload.start_date
        changed = True
    if payload.end_date is not None:
        cfg["end_date"] = payload.end_date
        changed = True

    issues = _preflight_issues(cfg)
    if issues:
        summary_msg = issues[0]["title"] if len(issues) == 1 else f"{len(issues)} required settings are missing or invalid."
        return JSONResponse({"ok": False, "detail": summary_msg, "issues": issues}, status_code=400)

    if changed:
        _save_config(cfg)

    all_toggles = bool(cfg.get("use_all_toggles", False))
    with _STATE.lock:
        if _STATE.running:
            return JSONResponse(
                {"ok": False, "detail": "A backtest is already running.", "issues": [{"field": "running", "title": "Backtest already running", "message": "Wait for the current run to finish or click Stop first.", "hint": ""}]},
                status_code=409,
            )
        _STATE.reset_for_run(all_toggles, str(cfg.get("start_date", "")), str(cfg.get("end_date", "")))

    t = threading.Thread(target=_run_backtest_job, args=(cfg, all_toggles), daemon=True, name="gtd-backtest")
    _STATE.thread = t
    t.start()
    return {"ok": True, "run": _STATE.snapshot()}


@app.post("/api/stop")
def api_stop(request: Request) -> Dict[str, Any]:
    _verify_csrf(request)
    with _STATE.lock:
        if not _STATE.running:
            return {"ok": True, "message": "No backtest is currently running."}
        _STATE.stop_requested = True
    _STATE.append_log("Stop requested — finishing current active simulation step safely...")
    return {"ok": True, "message": "Stop requested. Active step will stop safely."}


def _latest_existing(paths: List[Path], base: Path) -> Optional[Path]:
    found = [p for p in paths if p.is_file() and _is_within(p, base)]
    if not found:
        return None
    return max(found, key=lambda p: p.stat().st_mtime)


@app.get("/api/results")
def api_results() -> Dict[str, Any]:
    cfg = _load_safe_config()
    _, out_dir = _get_dirs(cfg)
    latest_summary = _latest_existing(
        [out_dir / "runs" / "single" / "summary.json", out_dir / "runs" / "toggle_baseline" / "summary.json"],
        out_dir,
    )
    metrics_dir = latest_summary.parent if latest_summary is not None else None

    metrics: Optional[Dict[str, Any]] = None
    warnings: List[str] = []
    if metrics_dir is not None:
        metrics = _collect_run_metrics(
            metrics_dir.name,
            metrics_dir,
            cfg,
            "Baseline paper run" if metrics_dir.name == "toggle_baseline" else "Paper backtest with active Settings toggles",
        )
        metrics.pop("run_dir", None)
        warnings = _warnings_for_period(cfg, str(cfg.get("start_date", "")), str(cfg.get("end_date", "")))

    trades_rows, trades_total = _df_records(out_dir / "trades.csv", limit=500, tail=True)
    orders_rows, orders_total = _df_records(out_dir / "orders.csv", limit=300, tail=True)
    fills_rows, fills_total = _df_records(out_dir / "fills.csv", limit=300, tail=True)
    day_rank_rows, day_rank_total = _df_records(out_dir / "day_rank.csv", limit=200, tail=False)
    bw_rows, bw_total = _df_records(out_dir / "best_worst_days.csv", limit=200, tail=False)
    toggle_rows, toggle_total = _df_records(out_dir / "toggle_comparison.csv", limit=200, tail=False)
    equity_points = _downsample_equity(out_dir / "equity_curve.csv", max_points=240)

    trade_runs: List[Dict[str, str]] = []
    runs_dir = out_dir / "runs"
    if runs_dir.is_dir():
        label_map = {str(r.get("Run_Name") or r.get("run_name") or ""): str(r.get("Label") or r.get("label") or "") for r in toggle_rows}
        for child in sorted(runs_dir.iterdir()):
            if child.is_dir() and (child / "trades.csv").is_file() and re.fullmatch(r"[a-zA-Z0-9_]+", child.name):
                trade_runs.append({"run": child.name, "label": label_map.get(child.name) or child.name})

    return {
        "has_results": bool(metrics),
        "has_toggle_comparison": bool(toggle_rows),
        "metrics": metrics,
        "warnings": warnings,
        "equity_curve": equity_points,
        "toggle_comparison": {"rows": toggle_rows, "total": toggle_total},
        "trades": {"rows": trades_rows, "total": trades_total, "showing": len(trades_rows)},
        "trade_runs": trade_runs,
        "orders": {"rows": orders_rows, "total": orders_total, "showing": len(orders_rows)},
        "fills": {"rows": fills_rows, "total": fills_total, "showing": len(fills_rows)},
        "day_rank": {"rows": day_rank_rows, "total": day_rank_total},
        "best_worst_days": {"rows": bw_rows, "total": bw_total},
    }


@app.get("/api/results/trades")
def api_results_trades(run: str = "") -> Dict[str, Any]:
    cfg = _load_safe_config()
    _, out_dir = _get_dirs(cfg)
    if not run:
        rows, total = _df_records(out_dir / "trades.csv", limit=500, tail=True)
        return {"run": "", "rows": rows, "total": total, "showing": len(rows)}
    if not re.fullmatch(r"[a-zA-Z0-9_]+", run):
        raise HTTPException(status_code=400, detail="Invalid run identifier.")
    target = (out_dir / "runs" / run / "trades.csv").resolve()
    if not _is_within(target, out_dir):
        raise HTTPException(status_code=403, detail="Access denied.")
    rows, total = _df_records(target, limit=500, tail=True)
    return {"run": run, "rows": rows, "total": total, "showing": len(rows)}


@app.get("/api/logs")
def api_logs(full: bool = False) -> List[str]:
    with _STATE.lock:
        lines = list(_STATE.logs)
    if not lines:
        cfg = _load_safe_config()
        _, out_dir = _get_dirs(cfg)
        cand = _latest_existing(
            [out_dir / "runs" / "single" / "logs" / "app.log", out_dir / "runs" / "toggle_baseline" / "logs" / "app.log"],
            out_dir,
        )
        if cand is not None:
            try:
                raw_lines = cand.read_text(encoding="utf-8", errors="replace").splitlines()
                lines = raw_lines if full else raw_lines[-200:]
            except OSError:
                pass
    return lines if full else lines[-300:]


def _resolve_download_target(out_dir: Path, key: str, rel: str) -> Optional[Path]:
    if key == "app_log":
        return _latest_existing(
            [out_dir / "runs" / "single" / "logs" / "app.log", out_dir / "runs" / "toggle_baseline" / "logs" / "app.log"],
            out_dir,
        )
    fp = out_dir / rel
    return fp if (fp.is_file() and _is_within(fp, out_dir)) else None


@app.get("/api/files")
def api_files() -> List[Dict[str, Any]]:
    cfg = _load_safe_config()
    data_dir, out_dir = _get_dirs(cfg)
    data_stats = _dir_stats(data_dir)
    out_stats = _dir_stats(out_dir)

    items: List[Dict[str, Any]] = []
    for group, key, rel, label, _ in DOWNLOAD_CATALOG:
        if rel == "__zip_results__":
            items.append({"key": key, "group": group, "name": "all_results.zip", "label": label, "exists": out_stats["exists"], "size": out_stats["size_bytes"], "rows": out_stats["files"]})
        elif rel == "__zip_data__":
            items.append({"key": key, "group": group, "name": "data_cache.zip", "label": label, "exists": data_stats["exists"], "size": data_stats["size_bytes"], "rows": data_stats["files"]})
        else:
            fp = _resolve_download_target(out_dir, key, rel)
            exists = fp is not None
            items.append({
                "key": key,
                "group": group,
                "name": fp.name if fp is not None else Path(rel).name,
                "label": label,
                "exists": exists,
                "size": int(fp.stat().st_size) if fp is not None else 0,
                "rows": _count_csv_rows(fp) if (fp is not None and fp.suffix == ".csv") else None,
            })
    return items


@app.get("/api/download/{key}")
def api_download(key: str):
    if key not in DOWNLOAD_MAP:
        raise HTTPException(status_code=404, detail="Unknown download key.")
    _, rel, _, mime = DOWNLOAD_MAP[key]
    cfg = _load_safe_config()
    data_dir, out_dir = _get_dirs(cfg)
    stamp = dt.datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    if rel == "__zip_results__":
        tmp = _build_zip_temp(out_dir, "results")
        return FileResponse(str(tmp), media_type=mime, filename=f"backtest-results-{stamp}.zip",
                            headers={"X-Content-Type-Options": "nosniff"}, background=BackgroundTask(_cleanup_file, tmp))
    if rel == "__zip_data__":
        tmp = _build_zip_temp(data_dir, "data")
        return FileResponse(str(tmp), media_type=mime, filename=f"backtest-data-{stamp}.zip",
                            headers={"X-Content-Type-Options": "nosniff"}, background=BackgroundTask(_cleanup_file, tmp))

    target = _resolve_download_target(out_dir, key, rel)
    if target is None:
        raise HTTPException(status_code=404, detail="Requested file has not been generated yet.")
    return FileResponse(str(target), media_type=mime, filename=f"{target.stem}-{stamp}{target.suffix}",
                        headers={"X-Content-Type-Options": "nosniff"})


def serve(host: str = "127.0.0.1", port: int = 8030) -> None:
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("For security, the dashboard only binds to loopback (127.0.0.1 / localhost / ::1).")
    print(f"[Dashboard] Serving GTD-main Paper Backtester at http://{host}:{port} (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=int(port), log_level="info")


if __name__ == "__main__":
    serve()
