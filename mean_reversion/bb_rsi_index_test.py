"""
BB+RSI on Index ETFs (SPY, QQQ) vs Mega-Cap Basket
====================================================
Tests whether BB+RSI mean reversion works on broad index ETFs,
and models options-based P&L to see if leveraged exposure helps.

Also tests I:SPX and I:NDX (Polygon index tickers) for direct index bars.

Usage: python3 bb_rsi_index_test.py
"""

from __future__ import annotations

import os
import sys
from datetime import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

# Import the backtest engine
from mean_reversion_intraday import (
    fetch_bars, fetch_daily_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    BB_PERIOD, BB_STD, RSI_PERIOD, RSI_ENTRY, STOP_PCT, MAX_HOLD_DAYS,
    POSITION_SIZE, Trade,
)

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "polygon_cache")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"

# ─── Test groups ─────────────────────────────────────────────────────────
MEGA_CAPS = ["AMZN", "NVDA", "AAPL", "META", "MSFT", "GOOGL"]
INDEX_ETFS = ["SPY", "QQQ"]
# Polygon uses I: prefix for indices (may not have intraday)
INDICES = ["I:SPX", "I:NDX"]

# ─── Sweep best params from prior work ───────────────────────────────────
# Best combo: RSI<25, BB(2.25), stop=2% → PF 1.42
# Best balanced: RSI<40, BB(2.0), stop=3% → PF 1.31
PARAM_SETS = {
    "default":   {"rsi_entry": 30, "bb_std": 2.0,  "stop_pct": 0.02},
    "tight":     {"rsi_entry": 25, "bb_std": 2.25, "stop_pct": 0.02},
    "loose":     {"rsi_entry": 40, "bb_std": 2.0,  "stop_pct": 0.03},
    "mid":       {"rsi_entry": 35, "bb_std": 1.75, "stop_pct": 0.025},
}

# ─── Options modeling ────────────────────────────────────────────────────
# Model: for each stock trade, simulate buying an ATM call option instead
# Assumptions:
#   - Delta at entry: 0.50 (ATM)
#   - Theta: -$0.05/day for ~$3.00 premium (1.7%/day)
#   - Gamma effect: ignored (small for short holds)
#   - IV crush: ignored (not earnings-based)
#   - Spread cost: $0.05 each way = $0.10 roundtrip
#   - Premium: $3.00/contract (SPY ATM ~$3-5 for 0-2 DTE)
#   - Max position: $500 / premium per contract

OPTION_DELTA = 0.50
OPTION_PREMIUM = 3.00  # dollars per share (multiply by 100 for contract)
OPTION_SPREAD_COST = 0.10  # roundtrip per share
OPTION_THETA_DAILY = 0.05  # dollars lost per day per share
MAX_OPTION_SPEND = 500  # max spend per trade in dollars


def model_option_trade(trade: Trade, option_delta=OPTION_DELTA,
                       premium=OPTION_PREMIUM) -> float:
    """Model P&L if the trade were done via options instead of stock.

    Returns estimated option P&L in dollars.
    """
    # Underlying move
    underlying_move = trade.exit_price - trade.entry_price

    # Option price move (delta-based approximation)
    option_price_move = option_delta * underlying_move

    # Theta decay (approximate trading days held)
    if trade.entry_time is not None and trade.exit_time is not None:
        entry_date = trade.entry_time.date() if trade.entry_time.tzinfo is None else trade.entry_time
        exit_date = trade.exit_time.date() if trade.exit_time.tzinfo is None else trade.exit_time
        if hasattr(entry_date, 'date'):
            entry_date = entry_date.date()
        if hasattr(exit_date, 'date'):
            exit_date = exit_date.date()
        days_held = max(1, np.busday_count(entry_date, exit_date))
    else:
        days_held = 1

    theta_cost = OPTION_THETA_DAILY * days_held

    # Net option price change per share
    net_option_move = option_price_move - theta_cost - OPTION_SPREAD_COST

    # Number of contracts (each = 100 shares)
    contracts = int(MAX_OPTION_SPEND / (premium * 100))
    if contracts < 1:
        contracts = 1

    # P&L
    pnl = net_option_move * 100 * contracts

    # Can't lose more than premium paid
    max_loss = -premium * 100 * contracts
    pnl = max(pnl, max_loss)

    return pnl


def run_test_group(label: str, tickers: list, timeframes: list,
                   param_label: str, params: dict, use_daily: bool = False):
    """Run BB+RSI on a group of tickers and return results."""
    results = {}

    for tf in timeframes:
        tf_label = f"{tf}m" if tf < 60 else f"{tf//60}h"
        if use_daily:
            tf_label = "daily"

        all_trades = []
        for ticker in tickers:
            try:
                if use_daily:
                    df = fetch_daily_bars(ticker, DATE_START, DATE_END)
                else:
                    df = fetch_bars(ticker, tf, DATE_START, DATE_END)
            except Exception as e:
                print(f"    {ticker}: fetch failed ({e})")
                continue

            if df.empty:
                print(f"    {ticker}: no data")
                continue

            if not use_daily:
                df = filter_rth(df)

            if len(df) < BB_PERIOD + 20:
                print(f"    {ticker}: too few bars ({len(df)})")
                continue

            trades = run_bb_rsi_longs(
                df, ticker, tf if not use_daily else 1440,
                bb_period=BB_PERIOD,
                bb_std=params["bb_std"],
                rsi_period=RSI_PERIOD,
                rsi_entry=params["rsi_entry"],
                stop_pct=params["stop_pct"],
                is_daily=use_daily,
                max_hold_days=MAX_HOLD_DAYS,
            )
            all_trades.extend(trades)

        if all_trades:
            pnls = [t.pnl_dollars for t in all_trades]
            stats = compute_stats(pnls)

            # Also compute options-modeled P&L
            if any(t in tickers for t in ["SPY", "QQQ"]):
                opt_pnls = [model_option_trade(t) for t in all_trades]
                opt_stats = compute_stats(opt_pnls)
            else:
                opt_pnls = None
                opt_stats = None

            results[tf_label] = {
                "stats": stats,
                "trades": all_trades,
                "opt_stats": opt_stats,
                "opt_pnls": opt_pnls,
            }
        else:
            results[tf_label] = {"stats": {"trades": 0}, "trades": []}

    return results


def print_comparison(label: str, results: dict):
    """Print formatted results table."""
    print(f"\n{'='*95}")
    print(f"  {label}")
    print(f"{'='*95}")
    print(f"  {'TF':<8} {'Trades':>7} {'WR':>6} {'PF':>6} {'P&L':>10} "
          f"{'MaxDD':>8} {'P&L/DD':>7} {'$/trade':>9}")
    print(f"  {'-'*75}")

    for tf_label, data in results.items():
        s = data["stats"]
        if s.get("trades", 0) == 0:
            print(f"  {tf_label:<8} {'0':>7} {'—':>6} {'—':>6} {'—':>10} "
                  f"{'—':>8} {'—':>7} {'—':>9}")
            continue
        print(f"  {tf_label:<8} {s['trades']:>7} {s['wr']:>5.1f}% {s['pf']:>6.2f} "
              f"${s['total_pnl']:>9,.0f} ${s['max_dd']:>7,.0f} "
              f"{s['pnl_dd']:>7.1f} ${s['per_trade']:>8,.1f}")

        # Show options model if available
        os_ = data.get("opt_stats")
        if os_ and os_.get("trades", 0) > 0:
            print(f"  {'→ opts':<8} {os_['trades']:>7} {os_['wr']:>5.1f}% {os_['pf']:>6.2f} "
                  f"${os_['total_pnl']:>9,.0f} ${os_['max_dd']:>7,.0f} "
                  f"{os_['pnl_dd']:>7.1f} ${os_['per_trade']:>8,.1f}")


def main():
    print("BB+RSI Index ETF Test + Options Modeling")
    print("=" * 50)
    print(f"Period: {DATE_START} to {DATE_END}")
    print(f"Position size (stock): ${POSITION_SIZE:,}")
    print(f"Options model: ATM call, ${OPTION_PREMIUM}/share premium, "
          f"${MAX_OPTION_SPEND} max spend/trade")
    print()

    timeframes_intraday = [15, 60]  # 15m and 1h (best from prior sweep)

    # ─── Test 1: Mega-caps baseline (known good) ──────────────────────
    print("\n" + "─" * 60)
    print("Test 1: Mega-Cap Basket (baseline) — default params")
    print("─" * 60)

    mega_results = run_test_group(
        "Mega-Caps", MEGA_CAPS, timeframes_intraday,
        "default", PARAM_SETS["default"]
    )
    print_comparison("MEGA-CAPS (AMZN, NVDA, AAPL, META, MSFT, GOOGL) — default params", mega_results)

    # ─── Test 2: SPY ──────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("Test 2: SPY (S&P 500 ETF)")
    print("─" * 60)

    for plabel, params in PARAM_SETS.items():
        spy_results = run_test_group(
            f"SPY-{plabel}", ["SPY"], timeframes_intraday,
            plabel, params
        )
        print_comparison(f"SPY — {plabel} (RSI<{params['rsi_entry']}, "
                        f"BB={params['bb_std']}, stop={params['stop_pct']})",
                        spy_results)

    # Also test SPY daily
    spy_daily = run_test_group(
        "SPY-daily", ["SPY"], [1440],
        "default", PARAM_SETS["default"], use_daily=True
    )
    print_comparison("SPY — daily bars, default params", spy_daily)

    # ─── Test 3: QQQ ──────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("Test 3: QQQ (Nasdaq 100 ETF)")
    print("─" * 60)

    for plabel, params in PARAM_SETS.items():
        qqq_results = run_test_group(
            f"QQQ-{plabel}", ["QQQ"], timeframes_intraday,
            plabel, params
        )
        print_comparison(f"QQQ — {plabel} (RSI<{params['rsi_entry']}, "
                        f"BB={params['bb_std']}, stop={params['stop_pct']})",
                        qqq_results)

    # Also test QQQ daily
    qqq_daily = run_test_group(
        "QQQ-daily", ["QQQ"], [1440],
        "default", PARAM_SETS["default"], use_daily=True
    )
    print_comparison("QQQ — daily bars, default params", qqq_daily)

    # ─── Test 4: SPY + QQQ combined ──────────────────────────────────
    print("\n" + "─" * 60)
    print("Test 4: SPY + QQQ combined")
    print("─" * 60)

    combined_results = run_test_group(
        "SPY+QQQ", ["SPY", "QQQ"], timeframes_intraday,
        "default", PARAM_SETS["default"]
    )
    print_comparison("SPY + QQQ combined — default params", combined_results)

    # ─── Test 5: Mega-caps + SPY + QQQ ───────────────────────────────
    print("\n" + "─" * 60)
    print("Test 5: Mega-Caps + SPY + QQQ")
    print("─" * 60)

    all_tickers = MEGA_CAPS + ["SPY", "QQQ"]
    all_results = run_test_group(
        "All", all_tickers, timeframes_intraday,
        "default", PARAM_SETS["default"]
    )
    print_comparison("MEGA-CAPS + SPY + QQQ — default params", all_results)

    # ─── Test 6: Try raw indices (may fail) ──────────────────────────
    print("\n" + "─" * 60)
    print("Test 6: Raw indices (I:SPX, I:NDX — may not have data)")
    print("─" * 60)

    for idx_ticker in INDICES:
        idx_results = run_test_group(
            idx_ticker, [idx_ticker], timeframes_intraday,
            "default", PARAM_SETS["default"]
        )
        print_comparison(f"{idx_ticker} — default params", idx_results)

    # ─── Options Analysis Summary ────────────────────────────────────
    print("\n" + "=" * 95)
    print("  OPTIONS vs STOCK ANALYSIS")
    print("=" * 95)
    print(f"""
  Options modeling assumptions:
    - ATM call (delta ≈ 0.50)
    - Premium: ${OPTION_PREMIUM:.2f}/share (${OPTION_PREMIUM*100:.0f}/contract)
    - Max spend: ${MAX_OPTION_SPEND}/trade → {int(MAX_OPTION_SPEND/(OPTION_PREMIUM*100))} contract(s)
    - Theta decay: ${OPTION_THETA_DAILY:.2f}/share/day
    - Spread cost: ${OPTION_SPREAD_COST:.2f} roundtrip/share
    - Capital at risk per trade: ${MAX_OPTION_SPEND} (options) vs ${POSITION_SIZE:,} (stock)

  Key insight: Options give leveraged exposure at 1/20th the capital,
  but theta decay + spreads eat into edge on multi-day holds.
  For mean reversion (avg hold 1-5 bars), this is borderline:
    - Winners that revert quickly → options amplify (less theta)
    - Losers that stop out → options limit loss to premium
    - Timeout trades → theta destroys remaining value
    """)


if __name__ == "__main__":
    main()
