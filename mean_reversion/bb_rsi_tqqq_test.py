"""
BB+RSI on TQQQ (3x Leveraged Nasdaq) — Options-Only Focus
===========================================================
Tests BB+RSI mean reversion on TQQQ and models options P&L
for a $2.5K account trading only options.

Key question: Does 3x leverage + options give enough edge
to grow a small account?

Usage: python3 bb_rsi_tqqq_test.py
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

from mean_reversion_intraday import (
    fetch_bars, fetch_daily_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    BB_PERIOD, RSI_PERIOD, MAX_HOLD_DAYS, POSITION_SIZE, Trade,
)

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "polygon_cache")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"

# ─── Tickers to test ─────────────────────────────────────────────────────
LEVERAGED_ETFS = ["TQQQ", "SOXL", "UPRO"]  # 3x Nasdaq, 3x Semis, 3x S&P
REGULAR_ETFS = ["QQQ", "SPY"]               # For comparison

# ─── Parameter grid (focused on what worked) ─────────────────────────────
PARAM_SETS = {
    "default":   {"rsi_entry": 30, "bb_std": 2.0,  "stop_pct": 0.02},
    "tight":     {"rsi_entry": 25, "bb_std": 2.25, "stop_pct": 0.02},
    "loose":     {"rsi_entry": 40, "bb_std": 2.0,  "stop_pct": 0.03},
    "wide_stop": {"rsi_entry": 30, "bb_std": 2.0,  "stop_pct": 0.05},
    "very_wide": {"rsi_entry": 35, "bb_std": 2.0,  "stop_pct": 0.07},
    "loose_wide":{"rsi_entry": 40, "bb_std": 1.75, "stop_pct": 0.05},
}

# ─── Options modeling ────────────────────────────────────────────────────
# TQQQ options: cheaper premium (lower price), wider spreads, less liquid
# ATM 0-2 DTE on TQQQ ~$1.50-3.00 premium, delta ~0.50
# SPY/QQQ ATM 0-2 DTE ~$3.00-5.00 premium, delta ~0.50

ACCOUNT_SIZE = 2500

OPTION_CONFIGS = {
    "TQQQ": {"premium": 2.00, "delta": 0.50, "spread": 0.15, "theta_day": 0.08},
    "SOXL": {"premium": 2.50, "delta": 0.50, "spread": 0.20, "theta_day": 0.10},
    "UPRO": {"premium": 1.50, "delta": 0.50, "spread": 0.12, "theta_day": 0.06},
    "QQQ":  {"premium": 3.00, "delta": 0.50, "spread": 0.10, "theta_day": 0.05},
    "SPY":  {"premium": 3.00, "delta": 0.50, "spread": 0.08, "theta_day": 0.05},
}

# Risk per trade as % of account
RISK_PCTS = [0.10, 0.20]  # 10% and 20% of account per trade


def model_option_pnl(trade: Trade, ticker: str, risk_pct: float) -> float:
    """Model options P&L for a single trade."""
    cfg = OPTION_CONFIGS.get(ticker, OPTION_CONFIGS["QQQ"])
    premium = cfg["premium"]
    delta = cfg["delta"]
    spread = cfg["spread"]
    theta = cfg["theta_day"]

    # Position sizing: risk X% of account
    max_spend = ACCOUNT_SIZE * risk_pct
    contracts = max(1, int(max_spend / (premium * 100)))
    capital_risked = contracts * premium * 100

    # Underlying % move
    pct_move = (trade.exit_price - trade.entry_price) / trade.entry_price

    # Option price move (delta-based)
    # For TQQQ: underlying move is already 3x leveraged
    underlying_dollar_move = trade.entry_price * pct_move
    option_price_move = delta * underlying_dollar_move

    # Days held
    if trade.entry_time is not None and trade.exit_time is not None:
        ed = trade.entry_time
        xd = trade.exit_time
        if hasattr(ed, 'date'):
            ed = ed.date() if ed.tzinfo is None else ed.tz_convert("US/Eastern").date()
        if hasattr(xd, 'date'):
            xd = xd.date() if xd.tzinfo is None else xd.tz_convert("US/Eastern").date()
        days_held = max(1, int(np.busday_count(ed, xd)))
    else:
        days_held = 1

    # Net option move per share
    theta_cost = theta * days_held
    net_move = option_price_move - theta_cost - spread

    # P&L
    pnl = net_move * 100 * contracts
    # Can't lose more than premium
    max_loss = -capital_risked
    pnl = max(pnl, max_loss)

    return pnl


def run_and_report(ticker: str, timeframes: list, use_daily: bool = False):
    """Run BB+RSI on a ticker across params and timeframes, report stock + options."""
    print(f"\n{'='*100}")
    print(f"  {ticker}")
    print(f"{'='*100}")

    for tf in timeframes:
        tf_label = "daily" if use_daily else (f"{tf}m" if tf < 60 else f"{tf//60}h")

        try:
            if use_daily:
                df = fetch_daily_bars(ticker, DATE_START, DATE_END)
            else:
                df = fetch_bars(ticker, tf, DATE_START, DATE_END)
        except Exception as e:
            print(f"  {tf_label}: fetch failed ({e})")
            continue

        if df.empty:
            print(f"  {tf_label}: no data from Polygon")
            continue

        if not use_daily:
            df = filter_rth(df)

        if len(df) < BB_PERIOD + 20:
            print(f"  {tf_label}: only {len(df)} bars, skipping")
            continue

        print(f"\n  {tf_label} — {len(df)} bars")
        print(f"  {'Params':<14} {'Trades':>6} {'WR':>6} {'PF':>6} {'Stock P&L':>10} "
              f"{'Opt10% P&L':>11} {'Opt10% DD':>10} {'Opt10% PF':>9} "
              f"{'Opt20% P&L':>11} {'Opt20% DD':>10} {'Opt20% PF':>9}")
        print(f"  {'-'*115}")

        for plabel, params in PARAM_SETS.items():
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

            if not trades:
                print(f"  {plabel:<14} {'0':>6}")
                continue

            pnls = [t.pnl_dollars for t in trades]
            s = compute_stats(pnls)

            # Options at 10% and 20% risk
            opt_results = {}
            for rp in RISK_PCTS:
                opt_pnls = [model_option_pnl(t, ticker, rp) for t in trades]
                opt_results[rp] = compute_stats(opt_pnls)

            o10 = opt_results[0.10]
            o20 = opt_results[0.20]

            print(f"  {plabel:<14} {s['trades']:>6} {s['wr']:>5.1f}% {s['pf']:>6.2f} "
                  f"${s['total_pnl']:>9,.0f} "
                  f"${o10['total_pnl']:>10,.0f} ${o10['max_dd']:>9,.0f} {o10['pf']:>9.2f} "
                  f"${o20['total_pnl']:>10,.0f} ${o20['max_dd']:>9,.0f} {o20['pf']:>9.2f}")


def account_simulation(ticker: str, tf: int, params: dict, risk_pct: float,
                       use_daily: bool = False):
    """Simulate $2.5K account growth trade-by-trade with compounding."""
    tf_label = "daily" if use_daily else (f"{tf}m" if tf < 60 else f"{tf//60}h")

    if use_daily:
        df = fetch_daily_bars(ticker, DATE_START, DATE_END)
    else:
        df = fetch_bars(ticker, tf, DATE_START, DATE_END)

    if df.empty:
        return

    if not use_daily:
        df = filter_rth(df)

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

    if not trades:
        print(f"  No trades for {ticker} {tf_label}")
        return

    cfg = OPTION_CONFIGS.get(ticker, OPTION_CONFIGS["QQQ"])
    premium = cfg["premium"]
    delta = cfg["delta"]
    spread = cfg["spread"]
    theta = cfg["theta_day"]

    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    equity_curve = [balance]
    wins = 0
    losses = 0

    for trade in trades:
        # Size based on current balance
        max_spend = balance * risk_pct
        contracts = max(1, int(max_spend / (premium * 100)))
        capital_risked = contracts * premium * 100

        if capital_risked > balance:
            contracts = max(1, int(balance / (premium * 100)))
            capital_risked = contracts * premium * 100

        if balance < premium * 100:
            # Can't afford a single contract
            break

        # Calculate P&L
        pct_move = (trade.exit_price - trade.entry_price) / trade.entry_price
        underlying_dollar_move = trade.entry_price * pct_move
        option_price_move = delta * underlying_dollar_move

        if trade.entry_time is not None and trade.exit_time is not None:
            ed = trade.entry_time
            xd = trade.exit_time
            if hasattr(ed, 'date'):
                ed = ed.date() if ed.tzinfo is None else ed.tz_convert("US/Eastern").date()
            if hasattr(xd, 'date'):
                xd = xd.date() if xd.tzinfo is None else xd.tz_convert("US/Eastern").date()
            days_held = max(1, int(np.busday_count(ed, xd)))
        else:
            days_held = 1

        theta_cost = theta * days_held
        net_move = option_price_move - theta_cost - spread
        pnl = net_move * 100 * contracts
        pnl = max(pnl, -capital_risked)

        balance += pnl
        if pnl > 0:
            wins += 1
        else:
            losses += 1

        if balance > peak:
            peak = balance
        dd_pct = (peak - balance) / peak * 100 if peak > 0 else 0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        equity_curve.append(balance)

        if balance <= 0:
            break

    total_trades = wins + losses
    print(f"\n  Account Simulation: {ticker} {tf_label} | {risk_pct*100:.0f}% risk/trade")
    print(f"  Params: RSI<{params['rsi_entry']}, BB={params['bb_std']}, stop={params['stop_pct']}")
    print(f"  Start: ${ACCOUNT_SIZE:,.0f} → End: ${balance:,.0f} "
          f"({'+'if balance>ACCOUNT_SIZE else ''}{(balance/ACCOUNT_SIZE-1)*100:.1f}%)")
    print(f"  Trades: {total_trades} ({wins}W / {losses}L) "
          f"WR: {100*wins/total_trades:.1f}%" if total_trades > 0 else "")
    print(f"  Max DD: {max_dd_pct:.1f}% of peak")
    print(f"  Peak balance: ${max(equity_curve):,.0f}")
    if balance <= 0:
        print(f"  *** ACCOUNT BLOWN at trade {total_trades} ***")


def main():
    print("BB+RSI on Leveraged ETFs — Options-Only Analysis")
    print(f"Account size: ${ACCOUNT_SIZE:,}")
    print(f"Period: {DATE_START} to {DATE_END}")
    print()

    # ─── Fetch and test all tickers ──────────────────────────────────
    all_tickers = LEVERAGED_ETFS + REGULAR_ETFS

    for ticker in all_tickers:
        run_and_report(ticker, [15, 60])

    # Also test daily for each
    print("\n\n" + "=" * 100)
    print("  DAILY TIMEFRAME")
    print("=" * 100)
    for ticker in all_tickers:
        run_and_report(ticker, [1440], use_daily=True)

    # ─── Account growth simulations ──────────────────────────────────
    print("\n\n" + "=" * 100)
    print("  $2,500 ACCOUNT GROWTH SIMULATIONS (compounding)")
    print("=" * 100)

    # Test best combos from prior results
    sim_configs = [
        ("TQQQ", 15, PARAM_SETS["default"], 0.10),
        ("TQQQ", 15, PARAM_SETS["default"], 0.20),
        ("TQQQ", 15, PARAM_SETS["loose"], 0.10),
        ("TQQQ", 15, PARAM_SETS["loose"], 0.20),
        ("TQQQ", 15, PARAM_SETS["wide_stop"], 0.10),
        ("TQQQ", 15, PARAM_SETS["wide_stop"], 0.20),
        ("TQQQ", 60, PARAM_SETS["default"], 0.10),
        ("TQQQ", 60, PARAM_SETS["default"], 0.20),
        ("TQQQ", 60, PARAM_SETS["loose"], 0.10),
        ("TQQQ", 60, PARAM_SETS["loose"], 0.20),
        ("TQQQ", 60, PARAM_SETS["wide_stop"], 0.20),
        ("QQQ", 15, PARAM_SETS["default"], 0.10),
        ("QQQ", 15, PARAM_SETS["default"], 0.20),
        ("QQQ", 15, PARAM_SETS["loose"], 0.20),
        ("QQQ", 60, PARAM_SETS["loose"], 0.20),
        ("SPY", 60, PARAM_SETS["loose"], 0.20),
        ("SOXL", 15, PARAM_SETS["default"], 0.20),
        ("SOXL", 15, PARAM_SETS["loose"], 0.20),
        ("SOXL", 15, PARAM_SETS["wide_stop"], 0.20),
        ("UPRO", 15, PARAM_SETS["default"], 0.20),
        ("UPRO", 15, PARAM_SETS["loose"], 0.20),
    ]

    for ticker, tf, params, risk_pct in sim_configs:
        account_simulation(ticker, tf, params, risk_pct)

    # ─── Summary ─────────────────────────────────────────────────────
    print("\n\n" + "=" * 100)
    print("  KEY TAKEAWAYS")
    print("=" * 100)
    print("""
  TQQQ vs QQQ for options:
    - TQQQ underlying moves 3x → option delta captures 3x the move
    - BUT TQQQ options have wider spreads + higher theta (more volatile)
    - Net effect: TQQQ options amplify BOTH wins and losses
    - With $2.5K, TQQQ options give more bang per contract

  Risk sizing for $2.5K:
    - 10% risk ($250/trade) = 1 contract, very conservative
    - 20% risk ($500/trade) = 1-2 contracts, aggressive but survivable
    - 30%+ = blow up on any bad streak

  For the compounding sims above, check:
    - Does any config grow to $10K+ without >50% DD?
    - If max DD > 40%, the strategy is too risky for live
    """)


if __name__ == "__main__":
    main()
