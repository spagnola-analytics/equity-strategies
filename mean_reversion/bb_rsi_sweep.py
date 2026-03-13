"""
BB+RSI Parameter Sweep — Find More Trades While Keeping Edge
=============================================================
Sweeps RSI threshold, BB width, stop size, and ticker count
on the 15m timeframe to find settings that maximize trade count
while maintaining PF > 1.2.

Usage: python3 bb_rsi_sweep.py
"""

from __future__ import annotations

import os
import sys
import itertools
from datetime import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

# Import the backtest engine
from mean_reversion_intraday import (
    fetch_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    BB_PERIOD, POSITION_SIZE,
)

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "outputs", "sweep")
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "polygon_cache")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"

# ─── Ticker Universes ────────────────────────────────────────────────────

TICKERS_6 = ["AMZN", "NVDA", "AAPL", "META", "MSFT", "GOOGL"]

TICKERS_15 = TICKERS_6 + [
    "AMD", "CRM", "NFLX", "ADBE", "INTC",
    "JPM", "UNH", "COP", "XOM",
]

TICKERS_30 = TICKERS_15 + [
    "TSLA", "V", "MA", "COST", "PEP",
    "AVGO", "LLY", "ORCL", "CSCO", "TXN",
    "QCOM", "AMAT", "MU", "LRCX", "PYPL",
]

TICKER_SETS = {
    6: TICKERS_6,
    15: TICKERS_15,
    30: TICKERS_30,
}

# ─── Sweep Grid ──────────────────────────────────────────────────────────

RSI_ENTRIES = [25, 30, 35, 40]
BB_STDS = [1.5, 1.75, 2.0, 2.25]
STOP_PCTS = [0.015, 0.02, 0.025, 0.03]
TICKER_COUNTS = [6, 15, 30]

# Only sweep on 15m (best balance of frequency vs edge)
TF_MINUTES = 15


def main():
    print(f"BB+RSI Parameter Sweep | 15m timeframe")
    print(f"Grid: {len(RSI_ENTRIES)} RSI x {len(BB_STDS)} BB x "
          f"{len(STOP_PCTS)} stop x {len(TICKER_COUNTS)} ticker sets "
          f"= {len(RSI_ENTRIES)*len(BB_STDS)*len(STOP_PCTS)*len(TICKER_COUNTS)} combos")
    print()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Pre-fetch all data for the largest ticker set
    print("Fetching/loading data for all tickers...")
    all_data = {}
    for ticker in TICKERS_30:
        print(f"  {ticker}...", end=" ", flush=True)
        df = fetch_bars(ticker, TF_MINUTES, DATE_START, DATE_END)
        if df.empty:
            print("no data")
            continue
        df = filter_rth(df)
        if len(df) < BB_PERIOD + 20:
            print(f"too few bars ({len(df)})")
            continue
        print(f"{len(df)} bars")
        all_data[ticker] = df

    print(f"\nLoaded {len(all_data)} tickers. Running sweep...\n")

    results = []
    total = len(RSI_ENTRIES) * len(BB_STDS) * len(STOP_PCTS) * len(TICKER_COUNTS)
    i = 0

    for rsi_entry, bb_std, stop_pct, n_tickers in itertools.product(
        RSI_ENTRIES, BB_STDS, STOP_PCTS, TICKER_COUNTS
    ):
        i += 1
        tickers = TICKER_SETS[n_tickers]
        all_trades = []

        for ticker in tickers:
            df = all_data.get(ticker)
            if df is None:
                continue
            trades = run_bb_rsi_longs(
                df, ticker, TF_MINUTES,
                bb_period=BB_PERIOD,
                bb_std=bb_std,
                rsi_period=14,
                rsi_entry=rsi_entry,
                stop_pct=stop_pct,
                is_daily=False,
            )
            all_trades.extend(trades)

        pnls = [t.pnl_dollars for t in all_trades]
        s = compute_stats(pnls)

        if s.get("trades", 0) > 0:
            results.append({
                "rsi_entry": rsi_entry,
                "bb_std": bb_std,
                "stop_pct": stop_pct,
                "n_tickers": n_tickers,
                "trades": s["trades"],
                "wr": round(s["wr"], 1),
                "pf": round(s["pf"], 2),
                "total_pnl": round(s["total_pnl"], 0),
                "max_dd": round(s["max_dd"], 0),
                "pnl_dd": round(s["pnl_dd"], 1),
                "per_trade": round(s["per_trade"], 1),
            })

        if i % 16 == 0 or i == total:
            print(f"  [{i}/{total}] RSI<{rsi_entry} BB({bb_std}) "
                  f"stop={stop_pct} tickers={n_tickers} → "
                  f"{s.get('trades',0)}t PF={s.get('pf',0):.2f}")

    # Sort and display
    df_results = pd.DataFrame(results)
    if df_results.empty:
        print("\nNo results!")
        return

    # Filter to PF > 1.2
    viable = df_results[df_results["pf"] >= 1.2].sort_values("trades", ascending=False)
    all_sorted = df_results.sort_values("pf", ascending=False)

    print(f"\n{'='*100}")
    print(f"SWEEP RESULTS — PF >= 1.2 | Sorted by trade count (most first)")
    print(f"{'='*100}")
    print(f"{'RSI':>4}  {'BB':>5}  {'Stop':>5}  {'Tickers':>7}  {'Trades':>7}  "
          f"{'WR':>5}  {'PF':>5}  {'P&L':>9}  {'MaxDD':>7}  {'P&L/DD':>6}  {'$/trade':>8}")
    print(f"{'-'*85}")

    for _, r in viable.head(30).iterrows():
        print(f"{r['rsi_entry']:>4}  {r['bb_std']:>5.2f}  {r['stop_pct']:>5.3f}  "
              f"{r['n_tickers']:>7}  {r['trades']:>7}  {r['wr']:>4.1f}%  "
              f"{r['pf']:>5.2f}  ${r['total_pnl']:>8,.0f}  ${r['max_dd']:>6,.0f}  "
              f"{r['pnl_dd']:>6.1f}  ${r['per_trade']:>7,.1f}")

    print(f"\n{len(viable)} combos with PF >= 1.2 out of {len(df_results)} total")

    # Also show top 10 by PF regardless
    print(f"\nTop 10 by Profit Factor (any trade count):")
    print(f"{'RSI':>4}  {'BB':>5}  {'Stop':>5}  {'Tickers':>7}  {'Trades':>7}  "
          f"{'WR':>5}  {'PF':>5}  {'P&L':>9}")
    print(f"{'-'*65}")
    for _, r in all_sorted.head(10).iterrows():
        print(f"{r['rsi_entry']:>4}  {r['bb_std']:>5.2f}  {r['stop_pct']:>5.3f}  "
              f"{r['n_tickers']:>7}  {r['trades']:>7}  {r['wr']:>4.1f}%  "
              f"{r['pf']:>5.2f}  ${r['total_pnl']:>8,.0f}")

    # Save
    csv_path = os.path.join(OUTPUT_DIR, "sweep_results.csv")
    df_results.to_csv(csv_path, index=False)
    viable_path = os.path.join(OUTPUT_DIR, "sweep_viable.csv")
    viable.to_csv(viable_path, index=False)
    print(f"\nResults saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
