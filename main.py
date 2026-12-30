#!/usr/bin/env python3
"""Unified entrypoint for the GTD-main Paper Backtester.

By default, running `python main.py` launches the local web dashboard
(http://127.0.0.1:8030), even before a Telonex API key is set in config.json.

Usage:
    python main.py                      (launches the web dashboard)
    python main.py --cli                (runs paper backtest in terminal)
    python main.py --cli --all-toggles  (runs Baseline + each toggle separately)
    python main.py --from 2026-12-09 --to 2026-12-10
    python main.py --calibrate path/app.log --since 2026-12-14T08:13
    python main.py --against real_trades.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import sim_tools
from backtest import (
    export_results,
    export_toggle_comparison,
    run_simulation,
    run_toggle_comparison_suite,
)
from fetch_data import load_config, prepare_dataset, resolve_path, verify_original_bot


def print_banner(all_toggles: bool) -> None:
    mode_text = "PER-TOGGLE COMPARISON (Baseline + each toggle separately)" if all_toggles else "PAPER BACKTEST (active Settings toggles)"
    print("\n" + "=" * 84)
    print("                     GTD-MAIN PAPER BACKTESTER")
    print(f"              [{mode_text}]")
    print("=" * 84)


def display_single_summary(results: dict) -> None:
    m = results["metrics"]
    print("\n" + "=" * 84)
    print("                         PAPER BACKTEST SUMMARY")
    print("=" * 84)
    for w in results.get("warnings") or []:
        print(f"[!] {w}")
    print(f" Period (UTC)          : {results['start_utc']} -> {results['end_utc']}")
    print(f" Integrity             : error={m.get('error')} | net_tries={m['network_tries']} | unanswered={m['unanswered_requests']}")
    print(f" Paper Balance         : ${m['start_paper']:,.2f} -> ${m['paper_balance']:,.2f} (${m['paper_result']:+,.2f}, {m['paper_return_pct']:+.2f}%)")
    print(f" Bets / Win Rate       : {m['paper_bets']} bets, {m['paper_won']} won ({m['paper_win_rate']:.1f}%) | per $: {m['paper_per_dollar']:+.2%}")
    print(f" Profit Factor         : {m['paper_bd']['profit_factor']:.2f}")
    print(f" Max DD / Sharpe       : -{m['paper_eq']['max_dd_pct']:.2f}% / {m['paper_eq']['sharpe']:.2f}")
    print("=" * 84)


def display_toggle_summary(suite: dict) -> None:
    print("\n" + "=" * 98)
    print("                 PER-TOGGLE BACKTEST COMPARISON (each toggle run separately)")
    print("=" * 98)
    for w in suite.get("warnings") or []:
        print(f"[!] {w}")
    print(f"{'Toggle':<34} {'Change':<12} {'Bets/WR':<12} {'Net P&L':<13} {'Delta vs Base':<14} {'Checks'}")
    print("-" * 98)
    for r in suite["rows"]:
        if r.get("error"):
            print(f"{r['toggle_key']:<34} {r['change']:<12} ERROR: {r['error']}")
            continue
        chk = "OK" if (r["network_tries"] == 0 and r["unanswered_requests"] == 0) else "CHECK"
        delta_s = "-" if r["toggle_key"] == "baseline" else f"${r['delta_pnl']:>+10,.2f}"
        print(
            f"{r['toggle_key']:<34} {r['change']:<12} {r['paper_bets']:>3}/{r['paper_win_rate']:>5.1f}%  "
            f"${r['paper_result']:>+10,.2f}  {delta_s:<14} {chk}"
        )
    print("=" * 98)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CURRENT_DIR / "config.json"))
    ap.add_argument("--cli", action="store_true", help="run the backtest in the terminal instead of launching the dashboard")
    ap.add_argument("--dashboard", action="store_true", help="launch the local FastAPI web dashboard (default)")
    ap.add_argument("--all-toggles", action="store_true", help="run Baseline + each trading toggle separately (CLI mode)")
    ap.add_argument("--from", dest="start_date", help="override start_date (UTC)")
    ap.add_argument("--to", dest="end_date", help="override end_date (UTC, exclusive)")
    ap.add_argument("--calibrate", metavar="APP_LOG", help="calibrate latency settings -> results/latency.toml")
    ap.add_argument("--since", metavar="ISO_UTC", help="optional --since timestamp for --calibrate (e.g. 2026-12-14T08:13)")
    ap.add_argument("--against", metavar="TRADES_CSV", help="compare results/runs/single against a real bot trades export")
    ap.add_argument("--host", default="127.0.0.1", help="loopback host for the dashboard (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8030, help="port for the dashboard (default: 8030)")
    args = ap.parse_args(argv)

    has_cli_action = bool(args.cli or args.all_toggles or args.start_date or args.end_date or args.calibrate or args.against)
    if args.dashboard or not has_cli_action:
        import dashboard
        dashboard.serve(host=args.host, port=args.port)
        return 0

    cfg = load_config(args.config)
    if args.all_toggles:
        cfg["use_all_toggles"] = True
    if args.start_date:
        cfg["start_date"] = args.start_date
    if args.end_date:
        cfg["end_date"] = args.end_date

    out_dir = resolve_path((cfg.get("paths") or {}).get("output_dir", "results"), "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.calibrate:
        out_lat = out_dir / "latency.toml"
        cargs = [args.calibrate, "--write", str(out_lat)]
        if args.since:
            cargs += ["--since", args.since]
        rc = sim_tools.calibrate_main(cargs)
        if rc == 0:
            print(f"[OK] Wrote calibrated latency settings to {out_lat}")
        return rc

    if args.against:
        run_dir = out_dir / "runs" / "single"
        return sim_tools.report_main([str(run_dir), "--against", args.against])

    try:
        bot_dir = verify_original_bot(cfg)
        all_toggles = bool(cfg.get("use_all_toggles", False))
        data_dir, start_utc, end_utc = prepare_dataset(cfg)
        print_banner(all_toggles)

        if all_toggles:
            suite = run_toggle_comparison_suite(cfg, bot_dir, data_dir, start_utc, end_utc)
            report_path = export_toggle_comparison(suite, out_dir)
            display_toggle_summary(suite)
            print(f"\n[OK] Exported per-toggle comparison to: {out_dir}")
            print(f"     - Report       : {report_path}")
            print(f"     - Comparison   : {out_dir / 'toggle_comparison.csv'}")
            print(f"     - Base Trades  : {out_dir / 'trades.csv'}\n")
            return 0
        else:
            results = run_simulation(cfg, bot_dir, data_dir, start_utc, end_utc)
            report_path = export_results(results, out_dir)
            display_single_summary(results)
            print(f"\n[OK] Exported backtest results to: {out_dir}")
            print(f"     - Report       : {report_path}")
            print(f"     - Trades       : {out_dir / 'trades.csv'}")
            print(f"     - Orders       : {out_dir / 'orders.csv'}")
            print(f"     - Fills        : {out_dir / 'fills.csv'}")
            print(f"     - Equity Curve : {out_dir / 'equity_curve.csv'}\n")
            return 1 if results["metrics"].get("error") else 0
    except (EnvironmentError, FileNotFoundError, ValueError, RuntimeError, InterruptedError) as exc:
        print(f"\n[!] {exc}")
        print("\nTip: Run the web dashboard (starts even without a Telonex API key set):")
        print("  python main.py\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
