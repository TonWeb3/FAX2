# POB Paper Backtester

A **100% self-contained** paper-only backtester with the full trading strategy integrated flat inside this single folder — **zero external `GTD-main` folder dependency**, zero separate `tog_sim_kit/` or `bot/` subfolders, zero synthetic data, and zero hardcoded API keys.

## Launch the Dashboard
```powershell
cd WORK\POB
python main.py
```
Open `http://127.0.0.1:8030`. The dashboard starts even before your Telonex API key is set; clicking **Start Backtest** pops up a clear checklist if the key or any setting is missing.

Add your key on the **Settings** page (saves directly to `config.json` under `telonex.api_key`).

## How It Works
- **Dashboard (`/`)**: Pick UTC Start/End dates, see the exact active toggles from Settings, start/stop a run (one Start button), watch live progress across **Download Data → Prepare Arrays → Run Simulation → Export Results**, inspect Paper Equity/P&L/Win Rate/Profit Factor/Drawdown, **Per-Toggle Results**, Trades, Orders & Fills, Console Logs, and download CSVs/reports/ZIP bundles.
- **Settings (`/settings`)**:
  1. **Use All Toggles at Once**: Ghosts the individual toggles and runs **Baseline + 1 separate isolated backtest per trading toggle** (17 toggles) so you can see exactly what each toggle did on its own.
  2. **Backtest Run Configuration**: Dates, Timeframe (`15m`/`5m`), Order Type (`FAK`/`FOK`), Starting Paper Balance, Risk, Workers, Seed, and Telonex data options.
  3. **Trading Strategy Toggles**: 17 genuine `GTD-main` strategy & risk toggles (live-only WS, copy, and settlement plumbing toggles are intentionally excluded).

## CLI Options
```powershell
python main.py --cli --from 2026-12-09 --to 2026-12-10
python main.py --cli --all-toggles --from 2026-12-09 --to 2026-12-10
python main.py --calibrate C:\path\to\app.log --since 2026-12-14T08:13
python main.py --against C:\path\to\15m-trades.csv
```
