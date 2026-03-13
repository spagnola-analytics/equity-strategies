"""
BB+RSI Options on Slow-Moving Liquid Equities
===============================================
Thesis: If theta/spread kills leveraged ETF options,
slower underlyings with tight option markets might preserve edge better.

Tests: mega-caps, low-vol blue chips, and utility/staple stocks
through the same $2.5K compounding sim with options.

Usage: python3 bb_rsi_slow_liquid_test.py
"""

from __future__ import annotations

import os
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

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

# ─── Ticker groups by volatility profile ─────────────────────────────
GROUPS = {
    "mega_cap_tech": {
        "tickers": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA"],
        "desc": "Mega-cap tech (known good, moderate vol)",
        # Typical ATM weekly option: $2-4 premium, tight spreads
        "premium": 2.50, "delta": 0.50, "spread": 0.05, "theta_day": 0.04,
    },
    "low_vol_megacap": {
        "tickers": ["JNJ", "PG", "KO", "PEP", "WMT", "MCD"],
        "desc": "Low-vol consumer/healthcare (slow movers)",
        "premium": 1.50, "delta": 0.50, "spread": 0.05, "theta_day": 0.03,
    },
    "financials": {
        "tickers": ["JPM", "BAC", "WFC", "GS", "MS", "C"],
        "desc": "Financials (moderate vol, liquid options)",
        "premium": 2.00, "delta": 0.50, "spread": 0.05, "theta_day": 0.04,
    },
    "utilities_reits": {
        "tickers": ["XLU", "VZ", "T", "SO", "DUK", "NEE"],
        "desc": "Utilities/telecom (very slow, mean-reverts well?)",
        "premium": 1.00, "delta": 0.50, "spread": 0.05, "theta_day": 0.02,
    },
    "energy": {
        "tickers": ["XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
        "desc": "Energy (cyclical, moderate vol)",
        "premium": 1.50, "delta": 0.50, "spread": 0.05, "theta_day": 0.03,
    },
    "industrial_stable": {
        "tickers": ["UNP", "CAT", "HON", "MMM", "GE", "DE"],
        "desc": "Industrials (stable, liquid)",
        "premium": 2.00, "delta": 0.50, "spread": 0.05, "theta_day": 0.04,
    },
    "spy_qqq": {
        "tickers": ["SPY", "QQQ"],
        "desc": "Index ETFs (baseline comparison)",
        "premium": 3.00, "delta": 0.50, "spread": 0.08, "theta_day": 0.05,
    },
}

PARAM_SETS = {
    "default":   {"rsi_entry": 30, "bb_std": 2.0,  "stop_pct": 0.02},
    "loose":     {"rsi_entry": 40, "bb_std": 2.0,  "stop_pct": 0.03},
    "wide_stop": {"rsi_entry": 30, "bb_std": 2.0,  "stop_pct": 0.05},
}


def model_option_pnl(trade: Trade, premium: float, delta: float,
                     spread: float, theta: float, risk_pct: float) -> float:
    """Model options P&L for a single trade."""
    max_spend = ACCOUNT_SIZE * risk_pct
    contracts = max(1, int(max_spend / (premium * 100)))
    capital_risked = contracts * premium * 100

    underlying_move = trade.exit_price - trade.entry_price
    option_price_move = delta * underlying_move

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
    return pnl


def compound_sim(trades: list[Trade], premium: float, delta: float,
                 spread: float, theta: float, risk_pct: float) -> dict:
    """Run $2.5K compounding simulation."""
    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    wins = 0
    losses = 0
    equity = [balance]

    for trade in trades:
        max_spend = balance * risk_pct
        contracts = max(1, int(max_spend / (premium * 100)))
        capital_risked = contracts * premium * 100

        if balance < premium * 100:
            break

        underlying_move = trade.exit_price - trade.entry_price
        option_price_move = delta * underlying_move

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
        equity.append(balance)

        if balance <= 0:
            break

    total = wins + losses
    return {
        "end_balance": balance,
        "return_pct": (balance / ACCOUNT_SIZE - 1) * 100,
        "trades": total,
        "wins": wins,
        "wr": 100 * wins / total if total > 0 else 0,
        "max_dd_pct": max_dd_pct,
        "peak": peak,
    }


def main():
    print("BB+RSI Options on Slow-Moving Liquid Equities")
    print(f"Account: ${ACCOUNT_SIZE:,} | Period: {DATE_START} to {DATE_END}")
    print("=" * 120)

    # ─── Phase 1: Raw signal quality per group ───────────────────────
    print("\n\nPHASE 1: Signal Quality (stock-level P&L, no options)")
    print("=" * 120)

    all_group_trades = {}  # {(group, tf, params): trades}

    for gname, gcfg in GROUPS.items():
        print(f"\n{'─'*80}")
        print(f"  {gname}: {gcfg['desc']}")
        print(f"  Tickers: {', '.join(gcfg['tickers'])}")
        print(f"{'─'*80}")

        for tf in [15, 60]:
            tf_label = f"{tf}m" if tf < 60 else f"{tf // 60}h"

            for plabel, params in PARAM_SETS.items():
                all_trades = []
                ticker_counts = {}

                for ticker in gcfg["tickers"]:
                    try:
                        df = fetch_bars(ticker, tf, DATE_START, DATE_END)
                    except Exception as e:
                        continue
                    if df.empty:
                        continue
                    df = filter_rth(df)
                    if len(df) < BB_PERIOD + 20:
                        continue

                    trades = run_bb_rsi_longs(
                        df, ticker, tf,
                        bb_period=BB_PERIOD,
                        bb_std=params["bb_std"],
                        rsi_period=RSI_PERIOD,
                        rsi_entry=params["rsi_entry"],
                        stop_pct=params["stop_pct"],
                        is_daily=False,
                        max_hold_days=MAX_HOLD_DAYS,
                    )
                    all_trades.extend(trades)
                    ticker_counts[ticker] = len(trades)

                all_group_trades[(gname, tf_label, plabel)] = all_trades

                if not all_trades:
                    continue

                pnls = [t.pnl_dollars for t in all_trades]
                s = compute_stats(pnls)

                if s["trades"] >= 5:
                    print(f"  {tf_label:>3} {plabel:<10} | "
                          f"{s['trades']:>5} trades  WR {s['wr']:>5.1f}%  "
                          f"PF {s['pf']:>5.2f}  P&L ${s['total_pnl']:>8,.0f}  "
                          f"DD ${s['max_dd']:>6,.0f}  "
                          f"$/t ${s['per_trade']:>6,.1f}")

    # ─── Phase 2: Options compounding sims ───────────────────────────
    print("\n\n" + "=" * 120)
    print("PHASE 2: $2,500 ACCOUNT COMPOUNDING SIMULATIONS (options)")
    print("=" * 120)
    print(f"\n  {'Group':<20} {'TF':>3} {'Params':<10} {'Risk':>5} "
          f"{'Trades':>6} {'WR':>6} {'End $':>10} {'Return':>8} "
          f"{'MaxDD%':>7} {'Peak $':>10}")
    print(f"  {'-'*105}")

    sim_results = []

    for gname, gcfg in GROUPS.items():
        premium = gcfg["premium"]
        delta = gcfg["delta"]
        spread = gcfg["spread"]
        theta = gcfg["theta_day"]

        for tf_label in ["15m", "1h"]:
            for plabel, params in PARAM_SETS.items():
                trades = all_group_trades.get((gname, tf_label, plabel), [])
                if len(trades) < 5:
                    continue

                for risk_pct in [0.10, 0.20]:
                    sim = compound_sim(trades, premium, delta, spread,
                                       theta, risk_pct)

                    if sim["trades"] < 5:
                        continue

                    sim_results.append({
                        "group": gname,
                        "tf": tf_label,
                        "params": plabel,
                        "risk_pct": risk_pct,
                        **sim,
                    })

                    flag = ""
                    if sim["end_balance"] > ACCOUNT_SIZE * 5 and sim["max_dd_pct"] < 50:
                        flag = " <<<< VIABLE"
                    elif sim["end_balance"] > ACCOUNT_SIZE * 2 and sim["max_dd_pct"] < 40:
                        flag = " <<< GOOD"
                    elif sim["end_balance"] < ACCOUNT_SIZE * 0.5:
                        flag = " [blown]"

                    print(f"  {gname:<20} {tf_label:>3} {plabel:<10} "
                          f"{risk_pct*100:>4.0f}% "
                          f"{sim['trades']:>6} {sim['wr']:>5.1f}% "
                          f"${sim['end_balance']:>9,.0f} "
                          f"{sim['return_pct']:>+7.0f}% "
                          f"{sim['max_dd_pct']:>6.1f}% "
                          f"${sim['peak']:>9,.0f}{flag}")

    # ─── Phase 3: Best combos ranked ─────────────────────────────────
    print("\n\n" + "=" * 120)
    print("PHASE 3: TOP 20 COMBOS RANKED BY RETURN/DD RATIO")
    print("=" * 120)

    if sim_results:
        df = pd.DataFrame(sim_results)
        # Only show configs that at least broke even
        viable = df[df["end_balance"] > ACCOUNT_SIZE].copy()
        if not viable.empty:
            viable["return_dd"] = viable["return_pct"] / viable["max_dd_pct"].clip(lower=1)
            viable = viable.sort_values("return_dd", ascending=False)

            print(f"\n  {'#':>3} {'Group':<20} {'TF':>3} {'Params':<10} {'Risk':>5} "
                  f"{'End $':>10} {'Return':>8} {'MaxDD%':>7} {'Ret/DD':>7}")
            print(f"  {'-'*90}")

            for i, (_, r) in enumerate(viable.head(20).iterrows(), 1):
                print(f"  {i:>3} {r['group']:<20} {r['tf']:>3} {r['params']:<10} "
                      f"{r['risk_pct']*100:>4.0f}% "
                      f"${r['end_balance']:>9,.0f} {r['return_pct']:>+7.0f}% "
                      f"{r['max_dd_pct']:>6.1f}% {r['return_dd']:>7.1f}")

        # Show the blowups too
        blown = df[df["end_balance"] < ACCOUNT_SIZE * 0.5]
        if not blown.empty:
            print(f"\n  {len(blown)} configs blew up (lost >50% of account)")
            blown_groups = blown.groupby("group").size().sort_values(ascending=False)
            for g, count in blown_groups.items():
                print(f"    {g}: {count} configs failed")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
