#!/usr/bin/env python3
"""Integrated Paper Backtest & Per-Toggle Comparison Engine for GTD-main.

Runs GTD-main's actual unchanged code directly in-process via sim_engine in
simulated paper-only mode (no live wallet/live copy, zero look-ahead bias,
zero synthetic data, zero placeholders).
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import datetime as dt
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sim_engine
import sim_settings as S
import sim_tools
from fetch_data import resolve_path, verify_no_secrets

BASE_DIR = Path(__file__).resolve().parent
UTC = dt.timezone.utc

# Clean registry of ONLY genuine backtestable trading & risk strategy toggles
# that exist in GTD-main's real source code.
# Live-only / WS / copy / settlement plumbing toggles are intentionally excluded.
TRADING_TOGGLE_GROUPS: List[Dict[str, Any]] = [
    {
        "id": "ev",
        "title": "EV & Model Engine",
        "subtitle": "Probability caps, trend filter, and volatility estimators.",
        "accent": "blue",
        "toggles": [
            {"key": "ev.max_odds_enabled", "label": "Max Odds Cap", "default": False, "desc": "Block regular EV entries above ev.max_odds_cents."},
            {"key": "ev.adx_filter_enabled", "label": "ADX Trend Filter", "default": False, "desc": "Gate 1-second EV pass by minimum ADX (ev.adx_min)."},
            {"key": "ev.regime_vol_drift_enabled", "label": "Regime Vol & Drift", "default": False, "desc": "Use 5m regime-conditional volatility and drift."},
            {"key": "ev.parkinson_vol_enabled", "label": "Parkinson Volatility", "default": False, "desc": "Use Parkinson high-low volatility (overrides Regime Vol when both ON)."},
        ],
    },
    {
        "id": "underdog",
        "title": "Underdog Reversal Strategy",
        "subtitle": "Low-priced reversal entries with momentum and TP/SL controls.",
        "accent": "purple",
        "toggles": [
            {"key": "underdog.enabled", "label": "Enable Underdog Engine", "default": False, "desc": "Master switch for underdog reversal entries."},
            {"key": "underdog.momentum_filter", "label": "Momentum Filter", "default": True, "desc": "Require short-term price momentum confirmation before entry."},
            {"key": "underdog.tp_sl_enabled", "label": "Take-Profit / Stop-Loss", "default": True, "desc": "Enable underdog TP (cents) and SL (%) exits."},
        ],
    },
    {
        "id": "flip",
        "title": "Flip Protection",
        "subtitle": "Allow reversing an open position on high-conviction signal flips.",
        "accent": "amber",
        "toggles": [
            {"key": "flip.enabled", "label": "Enable Position Flip", "default": False, "desc": "Flip sides when conviction and remaining time thresholds are met."},
        ],
    },
    {
        "id": "longshot",
        "title": "Long Shots",
        "subtitle": "Sniper, Maker, and Engine long shot sub-strategies and entry rules.",
        "accent": "emerald",
        "toggles": [
            {"key": "longshot.sniper_enabled", "label": "Sniper Long Shot", "default": True, "desc": "Enable sniper long shot entries."},
            {"key": "longshot.maker_enabled", "label": "Maker Long Shot", "default": True, "desc": "Enable resting maker long shot entries."},
            {"key": "longshot.engine_enabled", "label": "Engine Long Shot", "default": True, "desc": "Enable late-window engine long shot entries."},
            {"key": "longshot.require_regular_trade", "label": "Require Regular Trade", "default": True, "desc": "Only take long shots when a regular EV trade exists in the window."},
            {"key": "longshot.only_without_regular_trade", "label": "Only Without Regular Trade", "default": False, "desc": "Mutually exclusive: takes priority over Require Regular Trade when ON."},
            {"key": "longshot.one_at_a_time", "label": "One Long Shot at a Time", "default": True, "desc": "Limit long shot exposure to one active position."},
            {"key": "longshot.enter_anytime", "label": "Enter Anytime", "default": False, "desc": "Allow long shot entries outside the normal final lookback window."},
        ],
    },
    {
        "id": "halt",
        "title": "Risk & Halt Protection",
        "subtitle": "Circuit breaker and daily stop-loss guards matching bot/halt.py.",
        "accent": "red",
        "toggles": [
            {"key": "halt.enabled", "label": "Enable Circuit Breaker", "default": False, "desc": "Halt entries on daily loss, drawdown, streak, or exposure limits."},
            {"key": "halt.daily_stoploss_enabled", "label": "Enable Daily Stop-Loss (%)", "default": False, "desc": "Pause entries for the UTC day after hitting daily_stoploss_pct."},
        ],
    },
]

TRADING_TOGGLE_META: Dict[str, Dict[str, Any]] = {
    t["key"]: {**t, "group": g["title"], "group_id": g["id"]}
    for g in TRADING_TOGGLE_GROUPS
    for t in g["toggles"]
}

TRADING_TOGGLE_DEFAULTS: Dict[str, bool] = {
    k: bool(v["default"]) for k, v in TRADING_TOGGLE_META.items()
}

TOGGLE_CONFLICT_NOTES: List[str] = [
    "Each toggle is tested separately against the baseline (all GTD-main defaults) when 'Use All Toggles at Once' is ticked, so you can compare what each toggle did individually.",
    "Mutually exclusive pairs: (1) longshot.require_regular_trade vs longshot.only_without_regular_trade, and (2) ev.parkinson_vol_enabled vs ev.regime_vol_drift_enabled. Turning one ON ghosts and disables the other in individual mode.",
    "ev.adx_filter_enabled only gates the 1-second pass in GTD-main, not event-driven entries.",
    "Order type only uses FAK or FOK in simulated paper execution (no live copy, no GTD resting orders).",
]

MUTUAL_EXCLUSIVE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("longshot.require_regular_trade", "longshot.only_without_regular_trade"),
    ("ev.parkinson_vol_enabled", "ev.regime_vol_drift_enabled"),
)


HALT_PARAM_DEFAULTS: Dict[str, Any] = {
    "daily_stoploss_pct": 20.0,
    "max_daily_loss_usd": 0.0,
    "max_drawdown_pct": 0.0,
    "max_consecutive_losses": 0,
    "cooldown_minutes": 60,
    "max_open_usd": 0.0,
}


def resolve_halt_params(config: Dict[str, Any]) -> Dict[str, Any]:
    """Returns normalized halt & daily stop-loss numeric thresholds from config['halt']."""
    raw = config.get("halt") if isinstance(config.get("halt"), dict) else {}

    def _f(k: str, hi: float = 1e9) -> float:
        try:
            v = float(raw.get(k, HALT_PARAM_DEFAULTS[k]))
            return max(0.0, min(hi, v))
        except (TypeError, ValueError):
            return float(HALT_PARAM_DEFAULTS[k])

    def _i(k: str, lo: int = 0, hi: int = 10080) -> int:
        try:
            v = int(float(raw.get(k, HALT_PARAM_DEFAULTS[k])))
            return max(lo, min(hi, v))
        except (TypeError, ValueError):
            return int(HALT_PARAM_DEFAULTS[k])

    return {
        "daily_stoploss_pct": _f("daily_stoploss_pct", 100.0),
        "max_daily_loss_usd": _f("max_daily_loss_usd", 10_000_000.0),
        "max_drawdown_pct": _f("max_drawdown_pct", 100.0),
        "max_consecutive_losses": _i("max_consecutive_losses", 0, 1000),
        "cooldown_minutes": _i("cooldown_minutes", 1, 10080),
        "max_open_usd": _f("max_open_usd", 10_000_000.0),
    }


FLIP_PARAM_DEFAULTS: Dict[str, Any] = {
    "min_conviction": 0.8,
    "min_minutes_left": 9.0,
}


def resolve_flip_params(config: Dict[str, Any]) -> Dict[str, Any]:
    """Returns normalized position flip thresholds from config['flip']."""
    raw = config.get("flip") if isinstance(config.get("flip"), dict) else {}
    try:
        conv = max(0.0, min(1.0, float(raw.get("min_conviction", FLIP_PARAM_DEFAULTS["min_conviction"]))))
    except (TypeError, ValueError):
        conv = float(FLIP_PARAM_DEFAULTS["min_conviction"])
    try:
        mins = max(0.0, min(60.0, float(raw.get("min_minutes_left", FLIP_PARAM_DEFAULTS["min_minutes_left"]))))
    except (TypeError, ValueError):
        mins = float(FLIP_PARAM_DEFAULTS["min_minutes_left"])
    return {"min_conviction": conv, "min_minutes_left": mins}


UNDERDOG_PARAM_DEFAULTS: Dict[str, Any] = {
    "take_profit_cents": 25.0,
    "stop_loss_pct": 50.0,
}


def resolve_underdog_params(config: Dict[str, Any]) -> Dict[str, Any]:
    """Returns normalized underdog TP/SL thresholds from config['underdog'] (0 = disabled)."""
    raw = config.get("underdog") if isinstance(config.get("underdog"), dict) else {}
    try:
        _tp = float(raw.get("take_profit_cents", UNDERDOG_PARAM_DEFAULTS["take_profit_cents"]))
        tp = 0.0 if _tp <= 0 else max(5.0, min(99.0, _tp))
    except (TypeError, ValueError):
        tp = float(UNDERDOG_PARAM_DEFAULTS["take_profit_cents"])
    try:
        _sl = float(raw.get("stop_loss_pct", UNDERDOG_PARAM_DEFAULTS["stop_loss_pct"]))
        sl = 0.0 if _sl <= 0 else max(5.0, min(100.0, _sl))
    except (TypeError, ValueError):
        sl = float(UNDERDOG_PARAM_DEFAULTS["stop_loss_pct"])
    return {"take_profit_cents": tp, "stop_loss_pct": sl}


def _safe_run_slug(key: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", key).strip("_").lower()


def resolve_individual_toggles(config: Dict[str, Any]) -> Dict[str, bool]:
    """Returns clean trading toggle values from config['toggles'] with defaults and conflict rules."""
    raw = config.get("toggles") if isinstance(config.get("toggles"), dict) else {}
    resolved = {k: bool(raw.get(k, d)) for k, d in TRADING_TOGGLE_DEFAULTS.items()}
    if resolved.get("longshot.only_without_regular_trade"):
        resolved["longshot.require_regular_trade"] = False
    if resolved.get("ev.parkinson_vol_enabled"):
        resolved["ev.regime_vol_drift_enabled"] = False
    return resolved


def apply_trading_toggles(config: Dict[str, Any]) -> Dict[str, bool]:
    """Backward-compatible helper returning the active individual toggle map."""
    return resolve_individual_toggles(config)


def build_toggle_suite_specs(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Builds isolated run specs for 'Use All Toggles at Once':
    1. baseline (exact GTD-main default toggle state)
    2. one separate run per trading toggle flipping that toggle vs its default
       so the user sees each toggle's isolated impact separately.
    """
    specs: List[Dict[str, Any]] = [
        {
            "run_name": "toggle_baseline",
            "toggle_key": "baseline",
            "group": "Baseline",
            "label": "Baseline (GTD-main Defaults)",
            "change": "DEFAULT",
            "tested_value": None,
            "toggles_override": dict(TRADING_TOGGLE_DEFAULTS),
        }
    ]
    for key, meta in TRADING_TOGGLE_META.items():
        base_val = bool(meta["default"])
        test_val = not base_val
        tmap = dict(TRADING_TOGGLE_DEFAULTS)
        tmap[key] = test_val
        if key == "longshot.only_without_regular_trade" and test_val:
            tmap["longshot.require_regular_trade"] = False
        elif key == "longshot.require_regular_trade" and test_val:
            tmap["longshot.only_without_regular_trade"] = False
        elif key == "ev.parkinson_vol_enabled" and test_val:
            tmap["ev.regime_vol_drift_enabled"] = False
        elif key == "ev.regime_vol_drift_enabled" and test_val:
            tmap["ev.parkinson_vol_enabled"] = False
        specs.append(
            {
                "run_name": f"toggle_{_safe_run_slug(key)}",
                "toggle_key": key,
                "group": meta["group"],
                "label": meta["label"],
                "change": f"{'ON' if base_val else 'OFF'} -> {'ON' if test_val else 'OFF'}",
                "tested_value": test_val,
                "toggles_override": tmap,
            }
        )
    return specs


def _build_sim_cfg(
    config: Dict[str, Any],
    out_dir: Path,
    run_name: str,
    start_utc: str,
    end_utc: str,
    bot_dir: Path,
    data_dir: Path,
    toggle_override: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """Constructs a validated paper-only simulator config dict via sim_settings.load()."""
    risk = config.get("risk") or {}
    order_type = str(config.get("order_type", "FAK")).strip().upper()
    if order_type not in ("FAK", "FOK"):
        order_type = "FAK"

    bot_set: Dict[str, Any] = dict(toggle_override if toggle_override is not None else resolve_individual_toggles(config))
    bot_set["copy_fak.order_type"] = order_type
    for hk, hv in resolve_halt_params(config).items():
        bot_set[f"halt.{hk}"] = hv
    for fk, fv in resolve_flip_params(config).items():
        bot_set[f"flip.{fk}"] = fv
    for uk, uv in resolve_underdog_params(config).items():
        bot_set[f"underdog.{uk}"] = uv
    # Explicit strategy overrides still take final precedence if present.
    bot_set.update(dict(config.get("strategy") or {}))
    if risk.get("type"):
        bot_set["trading.risk_type"] = str(risk["type"]).lower()
    if risk.get("value") is not None:
        bot_set["trading.risk_value"] = float(risk["value"])

    parts = {str(p): False for p in (config.get("parts_off") or [])}
    start_bal = float(config.get("initial_balance", 1000.0))

    base_dict: Dict[str, Any] = {
        "run": {
            "name": run_name,
            "bot": str(bot_dir),
            "data": str(data_dir),
            "out": str(out_dir / "runs"),
            "start": start_utc,
            "end": end_utc,
            "warmup_min": float(config.get("warmup_min", 20.0)),
            "tail_min": float(config.get("tail_min", 20.0)),
            "seed": int(config.get("seed", 1)),
            "speed": config.get("speed", 0),
            "progress_s": 5.0,
        },
        "bot": {
            "timeframe": int(config.get("timeframe", 15)),
            "symbol": str(config.get("symbol", "BTCUSDT")),
            "live": False,  # Simulated paper-only backtest (no live wallet / no live copy)
            "paper_balance": start_bal,
            "live_balance": start_bal,
            "set": bot_set,
            "consts": dict(config.get("bot_consts") or {}),
        },
    }
    if parts:
        base_dict["parts"] = parts
    if config.get("plugins"):
        base_dict["run"]["plugins"] = [str(resolve_path(p, p)) for p in config["plugins"]]

    for sec, kv in (config.get("sim_overrides") or {}).items():
        if isinstance(kv, dict):
            base_dict.setdefault(sec, {}).update(kv)
        else:
            base_dict[sec] = kv

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_settings = out_dir / f"_settings_{run_name}.json"
    tmp_settings.write_text(json.dumps(base_dict, indent=2), encoding="utf-8")

    files = [str(tmp_settings)]
    lat = str(config.get("latency_settings") or "").strip()
    if lat:
        lat_path = resolve_path(lat, lat)
        if not lat_path.is_file():
            raise FileNotFoundError(f"latency_settings file not found: {lat_path}")
        files.append(str(lat_path))

    cfg = S.load(files, [])
    cfg["run"]["name"] = run_name
    try:
        tmp_settings.unlink(missing_ok=True)
    except OSError:
        pass
    return cfg


def _run_one_worker(
    args: Tuple[str, Dict[str, Any], str, str, str, str, str, Optional[Dict[str, bool]]]
) -> Tuple[str, Optional[str]]:
    name, config, out_dir_s, start_utc, end_utc, bot_dir_s, data_dir_s, toggle_override = args
    try:
        out_dir = Path(out_dir_s)
        run_dir = out_dir / "runs" / name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        cfg = _build_sim_cfg(
            config, out_dir, name, start_utc, end_utc, Path(bot_dir_s), Path(data_dir_s), toggle_override
        )
        summ = sim_engine.run(cfg, quiet=True)
        if (run_dir / "config.json").is_file():
            verify_no_secrets(run_dir)
        return name, summ.get("error")
    except Exception as e:
        return name, f"{type(e).__name__}: {e}"


def _warnings_for_period(config: Dict[str, Any], start_utc: str, end_utc: str) -> List[str]:
    warns: List[str] = []
    if start_utc < "2026-11-21":
        warns.append(
            "Period starts before 2026-11-20T23:59Z: Polymarket taker fee was 0.07 then (0.05 after)."
        )
    if end_utc > "2026-12-14" and not str(config.get("latency_settings") or "").strip():
        warns.append(
            "Period extends past 2026-12-14 (Polymarket NEX cutover) with default pre-NEX latency tables."
        )
    toggles = resolve_individual_toggles(config)
    if toggles.get("ev.adx_filter_enabled") or config.get("use_all_toggles"):
        warns.append("In GTD-main, ev.adx_filter_enabled only gates the 1-second pass, not event-driven entries.")
    return warns


def _parse_iso_ts(val: str) -> Optional[float]:
    try:
        s = str(val).strip().replace("Z", "+00:00").replace(" ", "T", 1)
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=UTC)
        return d.timestamp()
    except Exception:
        return None


def _compute_equity_metrics(run_dir: Path, start_bal: float, col: str = "paper_equity") -> Dict[str, float]:
    eq_path = run_dir / "equity.csv"
    if not eq_path.is_file():
        return {"peak": start_bal, "max_dd": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}
    try:
        df = pd.read_csv(eq_path)
    except Exception:
        return {"peak": start_bal, "max_dd": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}
    if df.empty or col not in df.columns:
        return {"peak": start_bal, "max_dd": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}

    vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return {"peak": start_bal, "max_dd": 0.0, "max_dd_pct": 0.0, "sharpe": 0.0}

    series = np.concatenate(([start_bal], vals))
    peaks = np.maximum.accumulate(series)
    dds = peaks - series
    dd_pcts = np.where(peaks > 0, (dds / peaks) * 100.0, 0.0)
    sharpe = 0.0
    if "time" in df.columns and len(df) >= 2:
        t_vals = pd.to_datetime(df["time"], utc=True, errors="coerce")
        eq_s = pd.Series(pd.to_numeric(df[col], errors="coerce").values, index=t_vals).dropna()
        if len(eq_s) >= 2:
            span_h = (eq_s.index[-1] - eq_s.index[0]).total_seconds() / 3600.0
            if span_h >= 24:
                rets = eq_s.resample("1h").last().dropna().pct_change().dropna()
                ann = math.sqrt(8760.0)
            else:
                rets = eq_s.resample("15min").last().dropna().pct_change().dropna()
                ann = math.sqrt(35040.0)
            if len(rets) >= 3 and float(rets.std()) > 0:
                sharpe = float((rets.mean() / rets.std()) * ann)

    return {
        "peak": round(float(np.max(peaks)), 2),
        "max_dd": round(float(np.max(dds)), 2),
        "max_dd_pct": round(float(np.max(dd_pcts)), 2),
        "sharpe": round(sharpe, 2),
    }


def _trade_breakdowns(run_dir: Path) -> Dict[str, Any]:
    empty = {"rows": 0, "side": {}, "kind": {}, "session": {}, "timing": {}, "profit_factor": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "wl_ratio": 0.0}
    tpath = run_dir / "trades.csv"
    if not tpath.is_file():
        return empty
    try:
        df = pd.read_csv(tpath)
    except Exception:
        return empty
    if df.empty:
        return empty

    status = df["status"].astype(str).str.upper() if "status" in df.columns else pd.Series(["CLOSED"] * len(df))
    closed = df[status != "OPEN"].copy()
    if closed.empty:
        return empty

    pl_col = "paper_profit_loss" if "paper_profit_loss" in closed.columns else "profit_loss"
    amt_col = "paper_amount_usd" if "paper_amount_usd" in closed.columns else "amount_usd"
    closed["_pl"] = pd.to_numeric(closed.get(pl_col, 0.0), errors="coerce")
    closed["_amt"] = pd.to_numeric(closed.get(amt_col, 0.0), errors="coerce")
    closed = closed[closed["_pl"].notna()].copy()
    if closed.empty:
        return empty

    closed["_won"] = closed["_pl"] > 0
    closed["_side"] = closed.get("side", "UNKNOWN").astype(str).str.upper()
    closed["_kind"] = closed.get("opened_by", "EV").fillna("EV").astype(str).str.upper()

    def _agg(group_col: str) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for k, g in closed.groupby(group_col, observed=False):
            if len(g) == 0:
                continue
            staked = float(g["_amt"].fillna(0.0).sum())
            pnl = float(g["_pl"].sum())
            out[str(k)] = {
                "trades": int(len(g)),
                "wins": int(g["_won"].sum()),
                "win_rate": round(float(g["_won"].mean()) * 100.0, 1),
                "staked": round(staked, 2),
                "pnl": round(pnl, 2),
                "roi_pct": round((pnl / staked) * 100.0, 2) if staked > 0 else 0.0,
            }
        return out

    tz_offsets = []
    for _, row in closed.iterrows():
        et = _parse_iso_ts(str(row.get("entry_time", "")))
        slug = str(row.get("market_slug", ""))
        try:
            ws = int(slug.rsplit("-", 1)[1])
            et_raw = str(row.get("entry_time", ""))
            if et is not None and not et_raw.endswith("Z") and "+" not in et_raw[10:]:
                tz_offsets.append(et - ws)
        except Exception:
            pass
    tz_shift_s = 0.0
    if tz_offsets:
        med = float(np.median(tz_offsets))
        if med < 0 or med >= 900:
            tz_shift_s = round(med / 3600.0) * 3600.0

    hours, t_secs = [], []
    for _, row in closed.iterrows():
        et = _parse_iso_ts(str(row.get("entry_time", "")))
        et_utc = (et - tz_shift_s) if et is not None else None
        hours.append(dt.datetime.fromtimestamp(et_utc, UTC).hour if et_utc is not None else -1)
        try:
            ws = int(str(row.get("market_slug", "")).rsplit("-", 1)[1])
            t_secs.append(et_utc - ws if et_utc is not None else np.nan)
        except Exception:
            t_secs.append(np.nan)

    closed["_session"] = [
        "Asia (00-08 UTC)" if 0 <= h < 8 else "Europe (08-16 UTC)" if 8 <= h < 16 else "US (16-24 UTC)" if 16 <= h < 24 else "Unknown"
        for h in hours
    ]
    closed["_t_s"] = t_secs
    closed["_tbin"] = pd.cut(closed["_t_s"], bins=[-1, 60, 180, 360, 600, 900], labels=["0-60s", "60-180s", "180-360s", "360-600s", "600-900s"])

    wins = closed.loc[closed["_pl"] > 0, "_pl"]
    losses = closed.loc[closed["_pl"] <= 0, "_pl"].abs()
    gross_w = float(wins.sum()) if not wins.empty else 0.0
    gross_l = float(losses.sum()) if not losses.empty else 0.0
    avg_w = float(wins.mean()) if not wins.empty else 0.0
    avg_l = float(losses.mean()) if not losses.empty else 0.0

    return {
        "rows": int(len(closed)),
        "pl_col": pl_col,
        "profit_factor": round((gross_w / gross_l) if gross_l > 0 else (999.0 if gross_w > 0 else 0.0), 2),
        "avg_win": round(avg_w, 2),
        "avg_loss": round(avg_l, 2),
        "wl_ratio": round(avg_w / avg_l, 2) if avg_l > 0 else 0.0,
        "side": _agg("_side"),
        "kind": _agg("_kind"),
        "session": _agg("_session"),
        "timing": _agg("_tbin") if closed["_t_s"].notna().any() else {},
    }


def _collect_run_metrics(name: str, run_dir: Path, config: Dict[str, Any], description: str = "") -> Dict[str, Any]:
    s_path = run_dir / "summary.json"
    if not s_path.is_file():
        bal = float(config.get("initial_balance", 1000.0))
        return {"name": name, "description": description, "run_dir": str(run_dir),
                "error": "missing summary.json (the simulation did not finish: see the console log)",
                "network_tries": 0, "unanswered_requests": 0, "settled_against_market": 0, "loader_refusals": [],
                "start_paper": bal, "paper_balance": bal, "paper_result": 0.0, "paper_return_pct": 0.0, "paper_bets": 0,
                "paper_won": 0, "paper_win_rate": 0.0, "paper_per_dollar": 0.0, "paper_eq": _compute_equity_metrics(run_dir, bal),
                "paper_bd": _trade_breakdowns(run_dir), "hung": None, "tasks_that_died": []}
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    pa = summary.get("paper") or {}

    start_paper = float(config.get("initial_balance", 1000.0))
    eq_paper = _compute_equity_metrics(run_dir, start_paper, "paper_equity")
    bd_paper = _trade_breakdowns(run_dir)

    loader_refusals: List[str] = []
    bv_path = run_dir / "bot_view.json"
    if bv_path.is_file():
        try:
            bv = json.loads(bv_path.read_text(encoding="utf-8"))
            loader_refusals = [str(x) for x in (bv.get("loader_said") or []) if any(w in str(x).lower() for w in ("fail", "error", "refus"))]
        except Exception:
            pass

    paper_end = float(pa.get("balance", start_paper))
    paper_res = float(pa.get("result", paper_end - start_paper))
    sam = summary.get("settled_against_the_market")
    sam_count = int(sam.get("bets", 0) or 0) if isinstance(sam, dict) else int(sam or 0)

    return {
        "name": name,
        "description": description,
        "run_dir": str(run_dir),
        "error": summary.get("error"),
        "network_tries": int(summary.get("network_tries", 0) or 0),
        "unanswered_requests": int(summary.get("unanswered_requests", 0) or 0),
        "settled_against_market": sam_count,
        "loader_refusals": loader_refusals,
        "start_paper": start_paper,
        "paper_balance": round(paper_end, 2),
        "paper_result": round(paper_res, 2),
        "paper_return_pct": round((paper_res / start_paper) * 100.0, 2) if start_paper > 0 else 0.0,
        "paper_bets": int(pa.get("bets", 0) or 0),
        "paper_won": int(pa.get("won", 0) or 0),
        "paper_win_rate": round(100.0 * float(pa.get("won", 0)) / float(pa.get("bets", 1)), 2) if pa.get("bets") else 0.0,
        "paper_per_dollar": round(float(pa.get("per_dollar") or 0.0), 4),
        "paper_eq": eq_paper,
        "paper_bd": bd_paper,
        "hung": summary.get("hung"),
        "tasks_that_died": summary.get("tasks_that_died") or [],
    }


def _run_day_rank(run_dir: Path, out_csv: Path) -> str:
    eq_path = run_dir / "equity.csv"
    if not eq_path.is_file() or eq_path.stat().st_size == 0:
        return ""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            sim_tools.day_rank_main(["--whole", str(run_dir), "--csv", str(out_csv)])
    except (IndexError, ValueError, KeyError):
        return ""
    return buf.getvalue().strip()


def _copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _format_live_progress(prog: Dict[str, Any]) -> Tuple[int, str]:
    done_f = max(0.0, min(1.0, float(prog.get("done", 0.0) or 0.0)))
    pct = int(round(done_f * 100.0))
    sim_t = str(prog.get("simulated_time") or "").replace("T", " ").replace("Z", " UTC")
    rate = float(prog.get("times_real", 0.0) or 0.0)
    bets = int(prog.get("bets", 0) or 0)
    paper = float(prog.get("paper", 0.0) or 0.0)
    msg = f"{sim_t} · {done_f * 100.0:.1f}% · {rate:,.0f}x real · {bets} bets · paper ${paper:,.2f}"
    return pct, msg


def _run_one_subprocess(
    name: str,
    config: Dict[str, Any],
    out_dir: Path,
    start_utc: str,
    end_utc: str,
    bot_dir: Path,
    data_dir: Path,
    toggle_override: Optional[Dict[str, bool]] = None,
    progress_cb: Optional[Callable[..., None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[str]:
    """Runs a single sim_engine simulation in an isolated child process so
    NetGuard, time_machine, os.chdir, sys.stdout, and the Python GIL never
    touch or stall the FastAPI web dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    job_path = out_dir / f"_job_{name}.json"
    res_path = out_dir / f"_job_{name}_result.json"
    prog_path = out_dir / "runs" / name / "progress.json"
    res_path.unlink(missing_ok=True)

    job_payload = {
        "name": name,
        "config": config,
        "out_dir": str(out_dir),
        "start_utc": start_utc,
        "end_utc": end_utc,
        "bot_dir": str(bot_dir),
        "data_dir": str(data_dir),
        "toggle_override": toggle_override,
        "result_path": str(res_path),
    }
    job_path.write_text(json.dumps(job_payload), encoding="utf-8")

    t0_wall = time.monotonic()
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--run-job", str(job_path)],
        cwd=str(BASE_DIR),
        env=env,
    )
    print(f"[Sim] Started isolated worker PID={proc.pid} for '{name}' ({start_utc} -> {end_utc})")
    last_mtime = -1.0
    last_log_t = 0.0
    try:
        while proc.poll() is None:
            if stop_check is not None and stop_check():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
                print(f"[Sim] Terminated worker PID={proc.pid} ('{name}') — stopped by user.")
                raise InterruptedError("Stopped by user during simulation.")
            if prog_path.is_file():
                try:
                    mt = prog_path.stat().st_mtime
                    if mt != last_mtime:
                        last_mtime = mt
                        prog = json.loads(prog_path.read_text(encoding="utf-8"))
                        pct, msg = _format_live_progress(prog)
                        if progress_cb is not None:
                            progress_cb("running", pct, 100, msg, {})
                        now_m = time.monotonic()
                        if now_m - last_log_t >= 4.0 or pct >= 100:
                            last_log_t = now_m
                            print(f"[Sim] {msg}", flush=True)
                except Exception:
                    pass
            time.sleep(0.5)

        elapsed = time.monotonic() - t0_wall
        err_msg: Optional[str] = None
        if res_path.is_file():
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
                err_msg = data.get("error")
            except Exception:
                pass
        if err_msg is None and proc.returncode != 0:
            err_msg = f"Simulation process exited with code {proc.returncode}"

        if err_msg:
            print(f"[Sim] ERROR in '{name}' after {elapsed:.1f}s: {err_msg}", flush=True)
            con_log = out_dir / "runs" / name / "logs" / "console.log"
            if con_log.is_file():
                try:
                    tail_lines = con_log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                    for tl in tail_lines:
                        if tl.strip():
                            print(f"  [bot] {tl[:160]}", flush=True)
                except OSError:
                    pass
        else:
            print(f"[Sim] Finished '{name}' cleanly in {elapsed:.1f}s.", flush=True)
        return err_msg
    finally:
        job_path.unlink(missing_ok=True)
        res_path.unlink(missing_ok=True)


def _clear_outputs(out_dir: Path) -> None:
    """Removes the last run's reports, so that none of them is shown as this run's."""
    for name in ("trades.csv", "orders.csv", "fills.csv", "equity_curve.csv", "run_summary.json", "day_rank.csv",
                 "toggle_comparison.csv", "toggle_comparison.md", "summary_report.md",
                 "best_worst_days.md", "best_worst_days.csv", "best_worst_days_trades.csv",
                 "runs/single/summary.json", "runs/toggle_baseline/summary.json"):
        (out_dir / name).unlink(missing_ok=True)


def _iter_utc_days(start_utc: str, end_utc: str) -> List[Tuple[str, str]]:
    """Splits a YYYY-MM-DD -> YYYY-MM-DD UTC range into 1-day (start, end) slices."""
    try:
        d0 = dt.date.fromisoformat(str(start_utc)[:10])
        d1 = dt.date.fromisoformat(str(end_utc)[:10])
    except ValueError:
        return [(start_utc, end_utc)]
    if d1 <= d0 + dt.timedelta(days=1):
        return [(start_utc, end_utc)]
    out: List[Tuple[str, str]] = []
    cur = d0
    while cur < d1:
        nxt = min(cur + dt.timedelta(days=1), d1)
        out.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt
    return out


def _stitch_day_runs(day_specs: List[Tuple[str, Path]], out_dir: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """Joins 1-day exact runs in UTC order into top-level trades.csv, orders.csv, fills.csv and equity_curve.csv.
    Every day starts from the initial balance. With percent risk a day's money is scaled to the balance carried into it;
    with fixed risk it is added on."""
    start_bal = float(config.get("initial_balance", 1000.0))
    fixed = str((config.get("risk") or {}).get("type", "percent")).lower() == "fixed"
    frames: Dict[str, List[pd.DataFrame]] = {"trades.csv": [], "orders.csv": [], "fills.csv": [], "equity.csv": []}
    running_bal = start_bal
    for _, rdir in day_specs:
        day: Dict[str, pd.DataFrame] = {}
        for name in frames:
            try:
                df = pd.read_csv(rdir / name)
            except (OSError, ValueError):
                continue
            if not df.empty:
                day[name] = df
        scale = 1.0 if fixed or start_bal <= 0 else running_bal / start_bal
        shift = running_bal - start_bal if fixed else 0.0
        trades = day.get("trades.csv")
        if trades is not None:
            for col in ("amount_usd", "profit_loss", "paper_amount_usd", "paper_profit_loss"):
                if col in trades.columns:
                    trades[col] = (pd.to_numeric(trades[col], errors="coerce") * scale).round(4)
        equity = day.get("equity.csv")
        if equity is not None and "paper_equity" in equity.columns:
            equity["paper_equity"] = (pd.to_numeric(equity["paper_equity"], errors="coerce") * scale + shift).round(4)
            if equity["paper_equity"].notna().any():
                running_bal = float(equity["paper_equity"].dropna().iloc[-1])
        for name, df in day.items():
            frames[name].append(df)

    for name, parts in frames.items():
        dst = out_dir / ("equity_curve.csv" if name == "equity.csv" else name)
        if not parts:
            dst.unlink(missing_ok=True)
            continue
        joined = pd.concat(parts, ignore_index=True)
        for tcol in ("entry_time", "time", "created_at"):
            if tcol in joined.columns:
                joined = joined.sort_values(tcol, kind="mergesort")
                break
        joined.to_csv(dst, index=False)

    # Combine summary.json stats
    total_bets = total_won = net_tries = unanswered = sam = 0
    errors: List[str] = []
    tasks_died: List[Any] = []
    for label, rdir in day_specs:
        sp = rdir / "summary.json"
        if not sp.is_file():
            errors.append(f"{label}: missing summary.json")
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        if s.get("error"):
            errors.append(f"{label}: {s['error']}")
        pa = s.get("paper") or {}
        total_bets += int(pa.get("bets", 0) or 0)
        total_won += int(pa.get("won", 0) or 0)
        net_tries += int(s.get("network_tries", 0) or 0)
        unanswered += int(s.get("unanswered_requests", 0) or 0)
        sv = s.get("settled_against_the_market")
        sam += int(sv.get("bets", 0) or 0) if isinstance(sv, dict) else int(sv or 0)
        tasks_died.extend(s.get("tasks_that_died") or [])

    paper_res = running_bal - start_bal
    staked = 0.0
    if (out_dir / "trades.csv").is_file():
        try:
            tdf = pd.read_csv(out_dir / "trades.csv")
            col = "paper_amount_usd" if "paper_amount_usd" in tdf.columns else ("amount_usd" if "amount_usd" in tdf.columns else None)
            if col:
                staked = float(pd.to_numeric(tdf[col], errors="coerce").fillna(0.0).sum())
        except Exception:
            pass
    merged_summary = {
        "error": "; ".join(errors) if errors else None,
        "network_tries": net_tries,
        "unanswered_requests": unanswered,
        "settled_against_the_market": sam,
        "tasks_that_died": tasks_died,
        "parallel_days_stitched": len(day_specs),
        "paper": {
            "balance": round(running_bal, 2),
            "result": round(paper_res, 2),
            "bets": total_bets,
            "won": total_won,
            "per_dollar": round(paper_res / staked, 4) if staked > 0 else 0.0,
        },
    }
    single_dir = out_dir / "runs" / "single"
    single_dir.mkdir(parents=True, exist_ok=True)
    for fn_src, fn_dst in (("equity_curve.csv", "equity.csv"), ("trades.csv", "trades.csv"), ("orders.csv", "orders.csv"), ("fills.csv", "fills.csv")):
        _copy_if_exists(out_dir / fn_src, single_dir / fn_dst)
    (single_dir / "summary.json").write_text(json.dumps(merged_summary, indent=2), encoding="utf-8")
    (out_dir / "run_summary.json").write_text(json.dumps(merged_summary, indent=2), encoding="utf-8")
    return merged_summary


def run_simulation(
    config: Dict[str, Any],
    bot_dir: Path,
    data_dir: Path,
    start_utc: str,
    end_utc: str,
    progress_cb: Optional[Callable[..., None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    out_dir = resolve_path((config.get("paths") or {}).get("output_dir", "results"), "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    _clear_outputs(out_dir)
    run_name = "single"
    run_dir = out_dir / "runs" / run_name
    if run_dir.exists():
        shutil.rmtree(run_dir)

    active_toggles = resolve_individual_toggles(config)
    on_count = sum(1 for v in active_toggles.values() if v)
    days = _iter_utc_days(start_utc, end_utc)
    workers = max(1, int(config.get("workers", 1)))
    use_parallel_days = bool(config.get("parallel_days", True)) and len(days) > 1 and workers > 1

    if use_parallel_days:
        total = len(days)
        if progress_cb is not None:
            progress_cb("running", 0, total, f"Splitting {total} days across {min(workers, total)} CPU workers...", {})
        print(f"[Sim] Running {total} UTC days in parallel (workers={min(workers, total)}, {on_count}/{len(active_toggles)} toggles ON) ...")
        day_specs: List[Tuple[str, Path]] = []
        tasks = []
        for ds, de in days:
            nm = f"day_{ds}"
            d_dir = out_dir / "runs" / nm
            if d_dir.exists():
                shutil.rmtree(d_dir)
            day_specs.append((ds, d_dir))
            tasks.append((nm, config, str(out_dir), ds, de, str(bot_dir), str(data_dir), active_toggles))

        done_count = 0
        with cf.ProcessPoolExecutor(max_workers=min(workers, total)) as ex:
            futs = {ex.submit(_run_one_worker, t): t[0] for t in tasks}
            for fut in cf.as_completed(futs):
                if stop_check is not None and stop_check():
                    for pending in futs:
                        pending.cancel()
                    raise InterruptedError("Stopped by user — cancelled remaining days.")
                nm, err = fut.result()
                done_count += 1
                print(f"  [{done_count}/{total}] {nm}: {'OK' if not err else 'ERR: ' + err}")
                if progress_cb is not None:
                    progress_cb("running", done_count, total, f"Completed {nm} ({done_count}/{total} days)", {})

        _stitch_day_runs(day_specs, out_dir, config)
    else:
        if progress_cb is not None:
            progress_cb("running", 0, 100, f"Starting isolated simulation ({on_count}/{len(active_toggles)} toggles ON)...", {})
        print(f"[Sim] Running exact paper backtest in isolated process ({start_utc} -> {end_utc}, order_type={config.get('order_type', 'FAK')}) ...")
        _run_one_subprocess(
            run_name, config, out_dir, start_utc, end_utc, bot_dir, data_dir, active_toggles,
            progress_cb=progress_cb, stop_check=stop_check,
        )
        for src_name, dst_name in [
            ("trades.csv", "trades.csv"),
            ("orders.csv", "orders.csv"),
            ("fills.csv", "fills.csv"),
            ("equity.csv", "equity_curve.csv"),
            ("summary.json", "run_summary.json"),
        ]:
            _copy_if_exists(run_dir / src_name, out_dir / dst_name)

    if progress_cb is not None:
        progress_cb("running", 100, 100, "Simulation finished — collecting metrics", {})

    metrics = _collect_run_metrics(run_name, run_dir, config, "Paper backtest with active Settings toggles")
    metrics["active_toggles"] = active_toggles
    day_rank_txt = _run_day_rank(run_dir, out_dir / "day_rank.csv")

    return {
        "mode": "single",
        "metrics": metrics,
        "day_rank_text": day_rank_txt,
        "warnings": _warnings_for_period(config, start_utc, end_utc),
        "start_utc": start_utc,
        "end_utc": end_utc,
        "output_dir": str(out_dir),
    }


def export_best_worst_days(out_dir: Path, top_n: int = 5) -> Optional[Path]:
    """Ranks all UTC days from trades.csv and exports best/worst days summary + trades."""
    trades_path = out_dir / "trades.csv"
    if not trades_path.is_file() or trades_path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(trades_path)
    except Exception:
        return None
    if df.empty:
        return None

    pnl_col = next((c for c in ("paper_profit_loss", "profit_loss", "pnl") if c in df.columns), None)
    amt_col = next((c for c in ("paper_amount_usd", "amount_usd", "amount") if c in df.columns), None)
    t_col = next((c for c in ("exit_time", "entry_time", "time", "created_at") if c in df.columns), None)
    if pnl_col is None or t_col is None:
        return None

    work = df.copy()
    work["_pnl"] = pd.to_numeric(work[pnl_col], errors="coerce").fillna(0.0)
    work["_amt"] = pd.to_numeric(work[amt_col], errors="coerce").fillna(0.0) if amt_col else 0.0
    ts = pd.to_datetime(work[t_col], errors="coerce", utc=True)
    work["_day"] = ts.dt.strftime("%Y-%m-%d")
    work = work[work["_day"].notna() & (work["_day"] != "NaT")]
    if work.empty:
        return None

    day_rows: List[Dict[str, Any]] = []
    for day_str, grp in work.groupby("_day", sort=True):
        pnls = grp["_pnl"]
        amts = grp["_amt"]
        wins = int((pnls > 0).sum())
        losses = int((pnls < 0).sum())
        trades_n = int(len(grp))
        staked = float(amts.sum())
        net_pnl = float(pnls.sum())
        gross_win = float(pnls[pnls > 0].sum())
        gross_loss = float(abs(pnls[pnls < 0].sum()))
        pf = (gross_win / gross_loss) if gross_loss > 0 else (99.99 if gross_win > 0 else 0.0)
        day_rows.append({
            "Day": day_str,
            "Trades": trades_n,
            "Wins": wins,
            "Losses": losses,
            "WinRate_Pct": round(100.0 * wins / trades_n, 2) if trades_n else 0.0,
            "Staked_USD": round(staked, 2),
            "PnL_USD": round(net_pnl, 2),
            "ROI_Pct": round(100.0 * net_pnl / staked, 2) if staked > 0 else 0.0,
            "Profit_Factor": round(pf, 2),
            "Avg_Win_USD": round(float(pnls[pnls > 0].mean()), 2) if wins else 0.0,
            "Avg_Loss_USD": round(float(pnls[pnls < 0].mean()), 2) if losses else 0.0,
            "Best_Trade_USD": round(float(pnls.max()), 2),
            "Worst_Trade_USD": round(float(pnls.min()), 2),
        })

    if not day_rows:
        return None

    day_rows.sort(key=lambda r: (r["PnL_USD"], r["WinRate_Pct"]), reverse=True)
    n_days = len(day_rows)
    k = max(1, min(int(top_n), n_days))
    best_set = {r["Day"] for r in day_rows[:k]}
    worst_set = {r["Day"] for r in day_rows[-k:]} - best_set if n_days > k else set()

    for rank, r in enumerate(day_rows, 1):
        r["Rank"] = rank
        r["Bucket"] = "BEST" if r["Day"] in best_set else ("WORST" if r["Day"] in worst_set else "OTHER")

    # 1) Daily summary CSV
    ordered_cols = [
        "Rank", "Bucket", "Day", "Trades", "Wins", "Losses", "WinRate_Pct",
        "Staked_USD", "PnL_USD", "ROI_Pct", "Profit_Factor",
        "Avg_Win_USD", "Avg_Loss_USD", "Best_Trade_USD", "Worst_Trade_USD",
    ]
    pd.DataFrame(day_rows)[ordered_cols].to_csv(out_dir / "best_worst_days.csv", index=False)

    # 2) Trades CSV for best & worst days
    bucket_map = {r["Day"]: (r["Bucket"], r["Rank"]) for r in day_rows if r["Bucket"] in ("BEST", "WORST")}
    bw_trades = work[work["_day"].isin(bucket_map.keys())].copy()
    bw_trades.insert(0, "Rank", bw_trades["_day"].map(lambda d: bucket_map[d][1]))
    bw_trades.insert(1, "Bucket", bw_trades["_day"].map(lambda d: bucket_map[d][0]))
    bw_trades.insert(2, "Day", bw_trades["_day"])
    bw_trades = bw_trades.drop(columns=["_pnl", "_amt", "_day"], errors="ignore")
    bw_trades = bw_trades.sort_values(["Rank", t_col], ascending=[True, True], kind="mergesort")
    bw_trades.to_csv(out_dir / "best_worst_days_trades.csv", index=False)

    # 3) Human-readable Markdown report with summaries + trades per day
    def _fmt_day_section(title: str, subset: List[Dict[str, Any]]) -> List[str]:
        out: List[str] = ["", f"## {title}"]
        if not subset:
            out.append("_None._")
            return out
        out.append("| Rank | Day | Trades | Wins | Losses | Win Rate | Staked | P&L | ROI | PF |")
        out.append("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in subset:
            out.append(
                f"| {r['Rank']} | `{r['Day']}` | {r['Trades']} | {r['Wins']} | {r['Losses']} "
                f"| {r['WinRate_Pct']:.1f}% | ${r['Staked_USD']:,.2f} | ${r['PnL_USD']:+,.2f} "
                f"| {r['ROI_Pct']:+.2f}% | {r['Profit_Factor']:.2f} |"
            )
        pick_cols = [c for c in ("entry_time", "exit_time", "market_slug", "side", "opened_by", "paper_entry_price", "paper_amount_usd", "paper_profit_loss") if c in df.columns]
        if not pick_cols:
            pick_cols = list(df.columns)[:8]
        for r in subset:
            d_trades = work[work["_day"] == r["Day"]].sort_values(t_col, kind="mergesort")
            out.extend(["", f"### {r['Day']} — ${r['PnL_USD']:+,.2f} ({r['Trades']} trades, {r['WinRate_Pct']:.1f}% WR)"])
            out.append("| " + " | ".join(pick_cols) + " |")
            out.append("| " + " | ".join("---" for _ in pick_cols) + " |")
            for _, tr in d_trades.iterrows():
                vals = [str(tr.get(c, "")) for c in pick_cols]
                out.append("| " + " | ".join(vals) + " |")
        return out

    best_rows = [r for r in day_rows if r["Bucket"] == "BEST"]
    worst_rows = sorted([r for r in day_rows if r["Bucket"] == "WORST"], key=lambda r: r["PnL_USD"])

    md_lines = [
        "# Best & Worst Days Report",
        "",
        f"**Generated:** {dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        f"**Total Active Days:** {n_days}  ",
        f"**Best Days Shown:** {len(best_rows)} | **Worst Days Shown:** {len(worst_rows)}  ",
        "",
        "## All Days Ranked (Best → Worst)",
        "| Rank | Bucket | Day | Trades | Win Rate | Staked | P&L | ROI | PF |",
        "| ---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in day_rows:
        md_lines.append(
            f"| {r['Rank']} | `{r['Bucket']}` | `{r['Day']}` | {r['Trades']} | {r['WinRate_Pct']:.1f}% "
            f"| ${r['Staked_USD']:,.2f} | ${r['PnL_USD']:+,.2f} | {r['ROI_Pct']:+.2f}% | {r['Profit_Factor']:.2f} |"
        )
    md_lines.extend(_fmt_day_section("Best Days (Summary & Trades)", best_rows))
    md_lines.extend(_fmt_day_section("Worst Days (Summary & Trades)", worst_rows))
    report_p = out_dir / "best_worst_days.md"
    report_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report_p


def export_results(results: Dict[str, Any], out_dir: Path) -> Path:
    m = results["metrics"]
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# GTD-main Paper Backtest Report",
        "",
        f"**Generated:** {dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        f"**Period (UTC):** `{results['start_utc']}` → `{results['end_utc']}`  ",
        f"**Data Source:** `TELONEX`  ",
        f"**Execution:** Simulated Paper (`FAK` / `FOK`)  ",
    ]
    for w in results.get("warnings") or []:
        lines.append(f"\n> **WARNING:** {w}")

    lines.extend([
        "",
        "## 1. Integrity Checks",
        "| Check | Value |",
        "| :--- | :--- |",
        f"| Runtime Error | `{m.get('error') or 'None'}` |",
        f"| Network Escape Attempts | `{m.get('network_tries', 0)}` (must be 0) |",
        f"| Unanswered Requests | `{m.get('unanswered_requests', 0)}` (must be 0) |",
        f"| Settled Against Market | `{m.get('settled_against_market', 0)}` |",
        f"| Loader Refusals (`bot_view.json`) | `{len(m.get('loader_refusals') or [])}` |",
        f"| Unhandled Dead Tasks | `{len(m.get('tasks_that_died') or [])}` |",
        "",
        "## 2. Paper Performance Summary",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Start Balance | ${m['start_paper']:,.2f} |",
        f"| End Balance | ${m['paper_balance']:,.2f} |",
        f"| Net P&L | ${m['paper_result']:+,.2f} ({m['paper_return_pct']:+.2f}%) |",
        f"| Bets / Won (Win Rate) | {m['paper_bets']} / {m['paper_won']} ({m['paper_win_rate']:.1f}%) |",
        f"| Result per $1 Staked | {m['paper_per_dollar']:+.2%} |",
        f"| Profit Factor | {m['paper_bd']['profit_factor']:.2f} |",
        f"| Peak / Max Drawdown | ${m['paper_eq']['peak']:,.2f} / -${m['paper_eq']['max_dd']:,.2f} (-{m['paper_eq']['max_dd_pct']:.2f}%) |",
        f"| Sharpe (annualized from equity) | {m['paper_eq']['sharpe']:.2f} |",
        f"| Avg Win / Avg Loss | +${m['paper_bd']['avg_win']:.2f} / -${m['paper_bd']['avg_loss']:.2f} |",
    ])

    bd = m["paper_bd"]
    for title, key in [
        ("3. Side Breakdown (UP vs DOWN)", "side"),
        ("4. Strategy / Bet Kind Breakdown (`opened_by`)", "kind"),
        ("5. UTC Session Breakdown", "session"),
        ("6. Window Entry Timing Breakdown", "timing"),
    ]:
        data = bd.get(key) or {}
        if not data:
            continue
        lines.extend(["", f"## {title}", "| Bucket | Trades | Wins | Win Rate | Staked | P&L | ROI |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for bucket, s in data.items():
            lines.append(f"| `{bucket}` | {s['trades']} | {s['wins']} | {s['win_rate']:.1f}% | ${s['staked']:,.2f} | ${s['pnl']:+,.2f} | {s['roi_pct']:+.2f}% |")

    if results.get("day_rank_text"):
        lines.extend(["", "## 7. Day / Span Ranking", "```text", results["day_rank_text"], "```"])

    lines.extend(["", "---", "*Computed directly from GTD-main's real code with strict arrival-time replay and zero look-ahead bias.*"])
    report_path = out_dir / "summary_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    export_best_worst_days(out_dir)
    return report_path


def run_toggle_comparison_suite(
    config: Dict[str, Any],
    bot_dir: Path,
    data_dir: Path,
    start_utc: str,
    end_utc: str,
    progress_cb: Optional[Callable[..., None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Runs Baseline + ONE separate isolated paper backtest per trading toggle so
    the user can inspect what each toggle did individually."""
    out_dir = resolve_path((config.get("paths") or {}).get("output_dir", "results"), "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    _clear_outputs(out_dir)
    specs = build_toggle_suite_specs(config)
    workers = max(1, int(config.get("workers", max(1, (os.cpu_count() or 2) - 1))))
    total = len(specs)

    tasks = [
        (sp["run_name"], config, str(out_dir), start_utc, end_utc, str(bot_dir), str(data_dir), sp["toggles_override"])
        for sp in specs
    ]
    print(f"[Toggles] Running Baseline + {total - 1} separate toggle backtests (workers={workers}) ...")
    if progress_cb is not None:
        progress_cb("running", 0, total, f"Running {total} separate toggle simulations...", {})

    done_count = 0
    spec_by_name = {sp["run_name"]: sp for sp in specs}
    if workers == 1 or total == 1:
        for idx, sp in enumerate(specs):
            if stop_check is not None and stop_check():
                raise InterruptedError("Stopped by user before next toggle simulation.")
            lbl = sp["label"]

            def _sub_prog(sub_pct: int, sub_msg: str, _idx: int = idx, _lbl: str = lbl) -> None:
                if progress_cb is not None:
                    frac = (_idx + max(0.0, min(100.0, float(sub_pct))) / 100.0) * 100.0 / max(1, total)
                    progress_cb("running", int(round(frac)), 100, f"[{_idx + 1}/{total}] {_lbl}: {sub_msg}", {})

            err = _run_one_subprocess(
                sp["run_name"], config, out_dir, start_utc, end_utc, bot_dir, data_dir, sp["toggles_override"],
                progress_cb=_sub_prog if progress_cb is not None else None,
                stop_check=stop_check,
            )
            done_count += 1
            print(f"  [{done_count}/{total}] {lbl}: {'OK' if not err else 'ERR: ' + err}")
            if progress_cb is not None:
                pct_done = int(round(100.0 * done_count / max(1, total)))
                progress_cb("running", pct_done, 100, f"Finished {lbl} ({done_count}/{total})", {})
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one_worker, t): t[0] for t in tasks}
            pending = set(futs.keys())
            while pending:
                if stop_check is not None and stop_check():
                    for p_fut in pending:
                        p_fut.cancel()
                    raise InterruptedError("Stopped by user — cancelled remaining toggle runs.")
                done_now, pending = cf.wait(pending, timeout=5.0, return_when=cf.FIRST_COMPLETED)
                for fut in done_now:
                    nm, err = fut.result()
                    done_count += 1
                    lbl = spec_by_name[nm]["label"]
                    print(f"  [{done_count}/{total}] {lbl}: {'OK' if not err else 'ERR: ' + err}", flush=True)
                if progress_cb is not None:
                    # Estimate live fraction from finished runs + active progress.json files
                    in_prog_sum = 0.0
                    active_hint = ""
                    for p_fut in pending:
                        nm_p = futs[p_fut]
                        pp = out_dir / "runs" / nm_p / "progress.json"
                        if pp.is_file():
                            try:
                                jd = json.loads(pp.read_text(encoding="utf-8"))
                                df = max(0.0, min(1.0, float(jd.get("done", 0.0) or 0.0)))
                                in_prog_sum += df
                                if not active_hint:
                                    active_hint = f"{spec_by_name[nm_p]['label']} {df * 100.0:.0f}%"
                            except Exception:
                                pass
                    pct_live = min(99 if pending else 100, int(round(100.0 * (done_count + in_prog_sum) / max(1, total))))
                    msg = f"{done_count}/{total} toggles done" + (f" · active: {active_hint}" if active_hint else "")
                    progress_cb("running", pct_live, 100, msg, {})

    results_list: List[Dict[str, Any]] = []
    baseline_pnl = 0.0
    baseline_wr = 0.0
    baseline_bets = 0
    for sp in specs:
        run_dir = out_dir / "runs" / sp["run_name"]
        m = _collect_run_metrics(sp["run_name"], run_dir, config, f"{sp['label']} ({sp['change']})")
        row = {
            "run_name": sp["run_name"],
            "toggle_key": sp["toggle_key"],
            "group": sp["group"],
            "label": sp["label"],
            "change": sp["change"],
            "tested_value": sp["tested_value"],
            "error": m.get("error"),
            "network_tries": m.get("network_tries", 0),
            "unanswered_requests": m.get("unanswered_requests", 0),
            "start_paper": m.get("start_paper", float(config.get("initial_balance", 1000.0))),
            "paper_balance": m.get("paper_balance", 0.0),
            "paper_result": m.get("paper_result", 0.0),
            "paper_return_pct": m.get("paper_return_pct", 0.0),
            "paper_bets": m.get("paper_bets", 0),
            "paper_won": m.get("paper_won", 0),
            "paper_win_rate": m.get("paper_win_rate", 0.0),
            "paper_per_dollar": m.get("paper_per_dollar", 0.0),
            "profit_factor": (m.get("paper_bd") or {}).get("profit_factor", 0.0),
            "max_dd_pct": (m.get("paper_eq") or {}).get("max_dd_pct", 0.0),
            "sharpe": (m.get("paper_eq") or {}).get("sharpe", 0.0),
        }
        if sp["toggle_key"] == "baseline" and not row["error"]:
            baseline_pnl = float(row["paper_result"])
            baseline_wr = float(row["paper_win_rate"])
            baseline_bets = int(row["paper_bets"])
        results_list.append(row)

    for row in results_list:
        if row["error"] or row["toggle_key"] == "baseline":
            row["delta_pnl"] = 0.0
            row["delta_wr"] = 0.0
            row["delta_bets"] = 0
        else:
            row["delta_pnl"] = round(float(row["paper_result"]) - baseline_pnl, 2)
            row["delta_wr"] = round(float(row["paper_win_rate"]) - baseline_wr, 2)
            row["delta_bets"] = int(row["paper_bets"]) - baseline_bets

    # Copy baseline artifacts to top-level results/ so dashboard Summary/Trades/Orders always reflect a real baseline run.
    base_dir = out_dir / "runs" / "toggle_baseline"
    for src_name, dst_name in [
        ("trades.csv", "trades.csv"),
        ("orders.csv", "orders.csv"),
        ("fills.csv", "fills.csv"),
        ("equity.csv", "equity_curve.csv"),
        ("summary.json", "run_summary.json"),
    ]:
        _copy_if_exists(base_dir / src_name, out_dir / dst_name)
    _run_day_rank(base_dir, out_dir / "day_rank.csv")

    return {
        "mode": "all_toggles",
        "rows": results_list,
        "warnings": _warnings_for_period(config, start_utc, end_utc),
        "start_utc": start_utc,
        "end_utc": end_utc,
        "output_dir": str(out_dir),
    }


def export_toggle_comparison(suite: Dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = suite["rows"]

    csv_rows = [
        {
            "Toggle_Key": r["toggle_key"],
            "Group": r["group"],
            "Label": r["label"],
            "Change": r["change"],
            "Bets": r["paper_bets"],
            "WinRate_Pct": r["paper_win_rate"],
            "Paper_Balance": r["paper_balance"],
            "Paper_PnL_USD": r["paper_result"],
            "Return_Pct": r["paper_return_pct"],
            "Delta_PnL_vs_Base": r["delta_pnl"],
            "Delta_WR_vs_Base": r["delta_wr"],
            "Delta_Bets_vs_Base": r["delta_bets"],
            "Profit_Factor": r["profit_factor"],
            "Max_DD_Pct": r["max_dd_pct"],
            "Sharpe": r["sharpe"],
            "Network_Tries": r["network_tries"],
            "Unanswered": r["unanswered_requests"],
            "Error": r.get("error") or "",
        }
        for r in rows
    ]
    pd.DataFrame(csv_rows).to_csv(out_dir / "toggle_comparison.csv", index=False)

    lines = [
        "# GTD-main Per-Toggle Paper Backtest Comparison",
        "",
        f"**Generated:** {dt.datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}  ",
        f"**Period (UTC):** `{suite['start_utc']}` → `{suite['end_utc']}`  ",
        f"**Data Source:** `TELONEX`  ",
        f"**Separate Simulations:** {len(rows)} (Baseline + {len(rows) - 1} individual toggles)  ",
    ]
    for w in suite.get("warnings") or []:
        lines.append(f"\n> **WARNING:** {w}")

    lines.extend([
        "",
        "| Group | Toggle | Change | Bets | Win Rate | Net P&L | Delta vs Base | PF | Max DD | Checks |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in rows:
        if r.get("error"):
            lines.append(f"| {r['group']} | `{r['toggle_key']}` | {r['change']} | - | - | ERROR: {r['error']} | - | - | - | FAIL |")
            continue
        chk = "OK" if (r["network_tries"] == 0 and r["unanswered_requests"] == 0) else "CHECK"
        delta_s = "-" if r["toggle_key"] == "baseline" else f"${r['delta_pnl']:+,.2f}"
        lines.append(
            f"| {r['group']} | {r['label']} (`{r['toggle_key']}`) | `{r['change']}` "
            f"| {r['paper_bets']} | {r['paper_win_rate']:.1f}% | ${r['paper_result']:+,.2f} "
            f"| {delta_s} | {r['profit_factor']:.2f} | -{r['max_dd_pct']:.2f}% | {chk} |"
        )

    lines.extend(["", "---", "*Each toggle ran in its own isolated simulation against identical Telonex arrival-time data.*"])
    report_path = out_dir / "toggle_comparison.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    export_best_worst_days(out_dir)
    return report_path


def _toggles_to_fast_params(config: Dict[str, Any], tmap: Dict[str, bool]) -> Dict[str, float]:
    """Maps POB's 17 trading toggles + flip/halt/underdog/risk values to fast_rules parameter keys."""
    import fast_rules
    tf = int(config.get("timeframe", 15))
    p = {k: float(v) for k, v in fast_rules.defaults(tf).items() if isinstance(v, (int, float, bool))}
    risk = config.get("risk") or {}
    r_type = str(risk.get("type", "percent")).lower()
    r_val = float(risk.get("value", 10.0))
    if r_type == "fixed":
        p["stake_pct"] = 0.0
        p["risk_fixed"] = r_val
    else:
        p["stake_pct"] = r_val
        p["risk_fixed"] = 0.0

    p["start_usd"] = float(config.get("initial_balance", 1000.0))
    p["wallet_on"] = 0.0
    p["max_odds_cents"] = 25.0 if tmap.get("ev.max_odds_enabled") else 0.0
    p["adx_on"] = 1.0 if tmap.get("ev.adx_filter_enabled") else 0.0
    p["vol_regime"] = 1.0 if tmap.get("ev.regime_vol_drift_enabled") else 0.0
    p["vol_parkinson"] = 1.0 if tmap.get("ev.parkinson_vol_enabled") else 0.0

    ud = resolve_underdog_params(config)
    p["underdog_on"] = 1.0 if tmap.get("underdog.enabled") else 0.0
    p["ud_momentum"] = 1.0 if tmap.get("underdog.momentum_filter") else 0.0
    p["tp_sl_on"] = 1.0 if tmap.get("underdog.tp_sl_enabled") else 0.0
    p["tp_cents"] = float(ud["take_profit_cents"])
    p["sl_pct"] = float(ud["stop_loss_pct"])

    fl = resolve_flip_params(config)
    p["flip_on"] = 1.0 if tmap.get("flip.enabled") else 0.0
    p["flip_conviction"] = float(fl["min_conviction"])
    p["flip_min_left_min"] = float(fl["min_minutes_left"])

    p["ls_sniper"] = 1.0 if tmap.get("longshot.sniper_enabled") else 0.0
    p["ls_maker"] = 1.0 if tmap.get("longshot.maker_enabled") else 0.0
    p["ls_engine"] = 1.0 if tmap.get("longshot.engine_enabled") else 0.0
    p["ls_require_regular"] = 1.0 if tmap.get("longshot.require_regular_trade") else 0.0
    p["ls_only_without"] = 1.0 if tmap.get("longshot.only_without_regular_trade") else 0.0
    p["ls_one_at_a_time"] = 1.0 if tmap.get("longshot.one_at_a_time") else 0.0
    p["ls_anytime"] = 1.0 if tmap.get("longshot.enter_anytime") else 0.0

    hl = resolve_halt_params(config)
    p["halt_on"] = 1.0 if tmap.get("halt.enabled") else 0.0
    p["dsl_on"] = 1.0 if tmap.get("halt.daily_stoploss_enabled") else 0.0
    p["dsl_pct"] = float(hl["daily_stoploss_pct"])
    p["halt_daily_loss_usd"] = float(hl["max_daily_loss_usd"])
    p["halt_drawdown_pct"] = float(hl["max_drawdown_pct"])
    p["halt_streak"] = float(hl["max_consecutive_losses"])
    p["halt_cooldown_min"] = float(hl["cooldown_minutes"])
    p["halt_max_open_usd"] = float(hl["max_open_usd"])
    return p


FAST_UNSUPPORTED: Dict[str, str] = {}


def _fast_note(config: Dict[str, Any], key: str, tmap: Dict[str, bool]) -> str:
    """Why a toggle can't change anything as things are set, or ""."""
    if key.startswith("underdog.") and key != "underdog.enabled" and not tmap.get("underdog.enabled"):
        return "no effect while the underdog engine is off"
    hl = resolve_halt_params(config)
    if key == "halt.enabled" and not any(float(hl[k]) for k in ("max_daily_loss_usd", "max_drawdown_pct",
                                                                "max_consecutive_losses", "max_open_usd")):
        return "no effect: every circuit-breaker limit is 0"
    return ""


def run_fast_sweep(
    config: Dict[str, Any],
    data_dir: Path,
    start_utc: str,
    end_utc: str,
    all_toggles: bool = False,
    progress_cb: Optional[Callable[..., None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Vectorized PyTorch fast sweep (auto CUDA GPU if available, else CPU).
    Sweeps 1 setting or all 18 Baseline+per-toggle specs simultaneously over
    months of Telonex data in seconds/minutes."""
    import torch
    import fast_features
    import fast_gpu
    from sim_clock import parse_time

    out_dir = resolve_path((config.get("paths") or {}).get("output_dir", "results"), "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    tf = int(config.get("timeframe", 15))
    workers = max(1, int(config.get("workers", 4)))
    start_bal = float(config.get("initial_balance", 1000.0))
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "CUDA"
        dev_label = f"GPU ({gpu_name})"
    else:
        dev_label = "CPU (PyTorch vectorized)"

    sim_cfg = S.load([], [
        f"run.data={json.dumps(str(data_dir))}",
        f"run.start={json.dumps(start_utc)}",
        f"run.end={json.dumps(end_utc)}",
        f"run.seed={int(config.get('seed', 1))}",
        f"bot.timeframe={tf}",
        "bot.live=false",
    ])
    _clear_outputs(out_dir)
    t_from = parse_time(start_utc)
    t_to = parse_time(end_utc)
    feeds = dict(sim_cfg.get("feeds") or {})

    if progress_cb is not None:
        progress_cb("running", 10, 100, f"Building vectorized feature arrays ({dev_label})...", {})
    t0_feat = time.monotonic()
    print(f"[FastSweep] Building feature arrays for {start_utc} -> {end_utc} ({tf}m, workers={workers}) on {dev_label} ...", flush=True)

    def _feat_prog(done_j: int, total_j: int, msg: str) -> None:
        if progress_cb is not None and total_j > 0:
            pct = 10 + int(round(20.0 * done_j / total_j))
            progress_cb("running", pct, 100, msg.strip(), {})

    feat_folder = fast_features.build(
        str(data_dir), tf, t_from, t_to, feeds,
        opts=None, workers=workers, again=False, say=print, progress_cb=_feat_prog,
    )
    print(f"[FastSweep] Feature arrays ready in {time.monotonic() - t0_feat:.1f}s.", flush=True)
    if stop_check is not None and stop_check():
        raise InterruptedError("Stopped by user before vectorized sweep.")

    specs = build_toggle_suite_specs(config) if all_toggles else [{
        "run_name": "single",
        "toggle_key": "active",
        "group": "Active Settings",
        "label": "Active Settings Toggles",
        "change": "CUSTOM",
        "tested_value": None,
        "toggles_override": resolve_individual_toggles(config),
    }]
    param_rows = [_toggles_to_fast_params(config, sp["toggles_override"]) for sp in specs]
    all_keys = sorted(set().union(*(r.keys() for r in param_rows)))
    grid = {k: np.array([float(r.get(k, 0.0)) for r in param_rows], dtype=np.float64) for k in all_keys}

    unsupported = [[n for k, n in FAST_UNSUPPORTED.items() if sp["toggles_override"].get(k)] for sp in specs]
    if not all_toggles and unsupported[0]:
        raise RuntimeError("Fast Sweep cannot apply: " + ", ".join(unsupported[0]) + ". Switch it off or use Exact Mode.")
    # Split sweeps by (vol_model, adx_on) so Parkinson, Regime Vol & Drift, and ADX each use their real feature columns.
    models: Dict[Tuple[str, bool], List[int]] = {}
    for i, sp in enumerate(specs):
        ov = sp["toggles_override"]
        vol_model = (
            "parkinson" if ov.get("ev.parkinson_vol_enabled")
            else ("regime" if ov.get("ev.regime_vol_drift_enabled") else "usual")
        )
        adx_on = bool(ov.get("ev.adx_filter_enabled"))
        models.setdefault((vol_model, adx_on), []).append(i)
    sweeps = {
        mkey: fast_gpu.Sweep(
            {k: v[ids] for k, v in grid.items()}, tf, sim_cfg,
            device="auto", seed=int(config.get("seed", 1)),
            collect=[0] if 0 in ids else None, whole=True, wallet=False,
        )
        for mkey, ids in models.items()
    }

    wanted = {}
    d0 = int(t_from // 86400) * 86400
    while d0 < t_to:
        wanted[time.strftime("%Y-%m-%d", time.gmtime(d0))] = d0
        d0 += 86400
    days_list = sorted(d for d in wanted if (Path(feat_folder) / f"{d}.npz").exists())
    missing = sorted(set(wanted) - set(days_list))
    if missing:
        print(f"[FastSweep] WARNING: no data for {len(missing)} of {len(wanted)} day(s): {', '.join(missing)}", flush=True)
    for d in days_list:
        with np.load(Path(feat_folder) / f"{d}.npz") as z:
            have = len(z["starts"])
        if have < 1440 // tf:
            print(f"[FastSweep] WARNING: {d} has only {have} of {1440 // tf} markets.", flush=True)
    if not days_list:
        raise RuntimeError(f"No feature days were built in {feat_folder} for {start_utc} -> {end_utc}.")

    total_d = len(days_list)
    t0_sw = time.monotonic()
    print(f"[FastSweep] Starting vectorized sweep: {total_d} days × {len(specs)} configs on {dev_label} ...", flush=True)
    if progress_cb is not None:
        progress_cb("running", 30, 100, f"[{dev_label}] Starting sweep ({total_d} days × {len(specs)} configs)...", {})
    for idx, day_name in enumerate(days_list, 1):
        if stop_check is not None and stop_check():
            raise InterruptedError("Stopped by user during fast sweep.")
        f = fast_features.load_day(feat_folder, day_name)
        for (vol_model, adx_on), sweep in sweeps.items():
            f_use = dict(f)
            if vol_model == "parkinson" and "spk" in f:
                f_use["sig"] = f["spk"]
                if "l_spk" in f:
                    f_use["l_sig"] = f["l_spk"]
            elif vol_model == "regime" and "srv" in f:
                f_use["sig"] = f["srv"]
                if "l_srv" in f:
                    f_use["l_sig"] = f["l_srv"]
                f_use["_use_drift"] = True
            if adx_on:
                idx0 = models[(vol_model, adx_on)][0]
                f_use["_adx_min"] = float(grid["adx_min"][idx0]) if "adx_min" in grid else 20.0
            sweep.run_day(f_use)
        pct = 30 + int(round(65.0 * idx / total_d))
        elapsed = time.monotonic() - t0_sw
        msg = f"[{dev_label}] Swept {day_name} ({idx}/{total_d} days · {len(specs)} configs · {elapsed:.1f}s)"
        print(f"[FastSweep] {msg}", flush=True)
        if progress_cb is not None:
            progress_cb("running", pct, 100, msg, {})

    # book_*: the whole bot (regular bets, long shots, underdog, flips, halts). paper_* is the regular bet alone.
    res: Dict[str, np.ndarray] = {}
    for mkey, ids in models.items():
        for k, v in sweeps[mkey].results().items():
            res.setdefault(k, np.zeros(len(specs)))[ids] = v
    ov0 = specs[0]["toggles_override"]
    mkey0 = (
        "parkinson" if ov0.get("ev.parkinson_vol_enabled")
        else ("regime" if ov0.get("ev.regime_vol_drift_enabled") else "usual"),
        bool(ov0.get("ev.adx_filter_enabled")),
    )
    first = sweeps[mkey0]
    bets_list = sorted(first.walk.rows, key=lambda r: r["exit_t"])

    # Export trades.csv from collected config 0 (Baseline or Active Settings)
    trades_path = out_dir / "trades.csv"
    if bets_list:
        tdf = pd.DataFrame(bets_list)
        tdf["market_slug"] = tdf["slug"]
        tdf["side"] = np.where(tdf["up"], "UP", "DOWN")
        tdf["paper_entry_price"] = tdf["price"]
        tdf["paper_amount_usd"] = tdf["amount"].round(2)
        tdf["paper_profit_loss"] = tdf["pnl"].round(2)
        tdf["status"] = "CLOSED"
        tdf["opened_by"] = tdf["kind"] if "kind" in tdf.columns else "FAST_SWEEP"
        iso = lambda s: pd.to_datetime(s, unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        tdf["entry_time"] = iso(tdf["entry_t"])
        tdf["exit_time"] = iso(tdf["exit_t"])
        tdf.to_csv(trades_path, index=False)
    else:
        trades_path.unlink(missing_ok=True)

    def _totals(i: int) -> Tuple[float, int, int, float, float]:
        both = lambda k: float(res[f"regular_{k}"][i]) + float(res[f"longshot_{k}"][i])
        staked = both("staked")
        return (start_bal * float(res["book_growth"][i]), int(round(both("bets"))), int(round(both("won"))),
                float(res["book_worst_drop"][i]) * 100.0, both("result") / staked if staked > 0 else 0.0)

    # Export summary.json + equity_curve.csv for config 0
    end0, bets0, won0, dd0, ppd = _totals(0)
    end_bal = round(end0, 2)
    pnl0 = round(end_bal - start_bal, 2)
    mdd0 = round(dd0, 2)
    ppd0 = round(ppd, 4)

    eq_rows = [{"time": str(start_utc)[:10] + "T00:00:00Z", "paper_equity": round(start_bal, 2)}]
    if bets_list:
        bal_e = start_bal
        for _, r in pd.read_csv(trades_path).iterrows():
            bal_e = max(0.0, bal_e + float(r["paper_profit_loss"]))
            eq_rows.append({"time": str(r.get("exit_time", "")), "paper_equity": round(bal_e, 2)})
    else:
        eq_rows.append({"time": end_utc, "paper_equity": end_bal})
    pd.DataFrame(eq_rows).to_csv(out_dir / "equity_curve.csv", index=False)

    run_sub = out_dir / "runs" / ("toggle_baseline" if all_toggles else "single")
    run_sub.mkdir(parents=True, exist_ok=True)
    summary_obj = {
        "error": None,
        "engine_mode": "fast",
        "device": dev_label,
        "network_tries": 0,
        "unanswered_requests": 0,
        "settled_against_the_market": 0,
        "tasks_that_died": [],
        "paper": {
            "balance": end_bal,
            "result": pnl0,
            "bets": bets0,
            "won": won0,
            "per_dollar": ppd0,
        },
    }
    (run_sub / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    (out_dir / "run_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    _copy_if_exists(out_dir / "trades.csv", run_sub / "trades.csv")
    _copy_if_exists(out_dir / "equity_curve.csv", run_sub / "equity.csv")
    export_best_worst_days(out_dir)
    if (out_dir / "best_worst_days.csv").is_file() and not (out_dir / "day_rank.csv").is_file():
        _copy_if_exists(out_dir / "best_worst_days.csv", out_dir / "day_rank.csv")

    if all_toggles:
        rows = []
        base_pnl = pnl0
        base_wr = round(100.0 * won0 / bets0, 2) if bets0 else 0.0
        for i, sp in enumerate(specs):
            end_i, bets_i, won_i, dd, ppd_i = _totals(i)
            dd_i = round(dd, 2)
            skip = ("Not tested: Fast Sweep cannot apply " + ", ".join(unsupported[i]) + ". Use Exact Mode."
                    if unsupported[i] else "")
            if skip:
                end_i, bets_i, won_i, dd_i, ppd_i = start_bal, 0, 0, 0.0, 0.0
            pnl_i = round(end_i - start_bal, 2)
            wr_i = round(100.0 * won_i / bets_i, 2) if bets_i else 0.0
            note = _fast_note(config, sp["toggle_key"], sp["toggles_override"])
            rows.append({
                "run_name": sp["run_name"],
                "toggle_key": sp["toggle_key"],
                "group": sp["group"],
                "label": sp["label"] + (f" ({note})" if note else ""),
                "change": sp["change"],
                "tested_value": sp["tested_value"],
                "error": skip or None,
                "network_tries": 0,
                "unanswered_requests": 0,
                "start_paper": start_bal,
                "paper_balance": round(end_i, 2),
                "paper_result": pnl_i,
                "paper_return_pct": round(100.0 * pnl_i / start_bal, 2) if start_bal else 0.0,
                "paper_bets": bets_i,
                "paper_won": won_i,
                "paper_win_rate": wr_i,
                "paper_per_dollar": round(ppd_i, 4),
                "profit_factor": 0.0,
                "max_dd_pct": dd_i,
                "sharpe": 0.0,
                "delta_pnl": 0.0 if skip or sp["toggle_key"] == "baseline" else round(pnl_i - base_pnl, 2),
                "delta_wr": 0.0 if skip or sp["toggle_key"] == "baseline" else round(wr_i - base_wr, 2),
                "delta_bets": 0 if skip or sp["toggle_key"] == "baseline" else bets_i - bets0,
            })
        return {
            "mode": "all_toggles",
            "engine_mode": "fast",
            "device": dev_label,
            "rows": rows,
            "warnings": _warnings_for_period(config, start_utc, end_utc) + [f"Fast vectorized sweep ran on {dev_label}."],
            "start_utc": start_utc,
            "end_utc": end_utc,
            "output_dir": str(out_dir),
        }

    metrics = _collect_run_metrics("single", run_sub, config, f"Fast vectorized sweep ({dev_label})")
    metrics["paper_eq"]["max_dd_pct"] = mdd0
    return {
        "mode": "single",
        "engine_mode": "fast",
        "device": dev_label,
        "metrics": metrics,
        "day_rank_text": "",
        "warnings": _warnings_for_period(config, start_utc, end_utc) + [f"Fast vectorized sweep ran on {dev_label}."],
        "start_utc": start_utc,
        "end_utc": end_utc,
        "output_dir": str(out_dir),
    }


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--run-job":
    _job_file = Path(sys.argv[2])
    _job = json.loads(_job_file.read_text(encoding="utf-8"))
    _nm, _err = _run_one_worker((
        _job["name"],
        _job["config"],
        _job["out_dir"],
        _job["start_utc"],
        _job["end_utc"],
        _job["bot_dir"],
        _job["data_dir"],
        _job.get("toggle_override"),
    ))
    Path(_job["result_path"]).write_text(json.dumps({"name": _nm, "error": _err}), encoding="utf-8")
    sys.exit(0)
