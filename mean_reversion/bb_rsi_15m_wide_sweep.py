"""
BB+RSI 15m with Wider/Longer BB Parameters
=============================================
Thesis: 15m gives 4x more trades than 1h but edge is thinner.
Wider BB bands and/or longer BB period should filter noise touches
and only trigger on real oversold dips.

Usage: python3 bb_rsi_15m_wide_sweep.py
"""

from __future__ import annotations

import os
import itertools
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

from mean_reversion_intraday import (
    fetch_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    RSI_PERIOD, MAX_HOLD_DAYS, Trade,
)

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

TICKERS = ["SPY", "QQQ"]
TF = 15

# Option params (SPY/QQQ)
PREMIUM = 3.00
DELTA = 0.50
SPREAD = 0.08
THETA_DAY = 0.05

# ─── Sweep: wider bands, longer periods ──────────────────────────────
BB_PERIODS = [20, 30, 40, 50, 60]
BB_STDS = [2.0, 2.25, 2.5, 2.75, 3.0]
RSI_ENTRIES = [25, 30, 35]
STOP_PCTS = [0.03, 0.05]


def get_days_held(trade: Trade) -> int:
    if trade.entry_time is not None and trade.exit_time is not None:
        ed = trade.entry_time
        xd = trade.exit_time
        if hasattr(ed, 'date'):
            ed = ed.date() if ed.tzinfo is None else ed.tz_convert("US/Eastern").date()
        if hasattr(xd, 'date'):
            xd = xd.date() if xd.tzinfo is None else xd.tz_convert("US/Eastern").date()
        return max(1, int(np.busday_count(ed, xd)))
    return 1


def compound_sim(trades: list[Trade], risk_pct: float = 0.10) -> dict:
    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    wins = 0
    losses = 0
    equity = [balance]

    for trade in trades:
        max_spend = balance * risk_pct
        contracts = max(1, int(max_spend / (PREMIUM * 100)))
        capital_risked = contracts * PREMIUM * 100

        if balance < PREMIUM * 100:
            break

        underlying_move = trade.exit_price - trade.entry_price
        option_price_move = DELTA * underlying_move
        days_held = get_days_held(trade)
        theta_cost = THETA_DAY * days_held
        net_move = option_price_move - theta_cost - SPREAD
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


def fixed_option_stats(trades: list[Trade]) -> dict:
    """1 contract per trade, no compounding."""
    pnls = []
    for trade in trades:
        underlying_move = trade.exit_price - trade.entry_price
        option_price_move = DELTA * underlying_move
        days_held = get_days_held(trade)
        theta_cost = THETA_DAY * days_held
        net_move = option_price_move - theta_cost - SPREAD
        pnl = net_move * 100
        pnl = max(pnl, -PREMIUM * 100)
        pnls.append(pnl)
    return compute_stats(pnls) if pnls else {"trades": 0}


def main():
    print("BB+RSI 15m — Wider/Longer BB Parameter Sweep")
    print(f"Tickers: {', '.join(TICKERS)} | Period: {DATE_START} to {DATE_END}")
    print(f"Account: ${ACCOUNT_SIZE:,} | Options: ATM ${PREMIUM}/share")
    print()

    # Prefetch data
    print("Loading data...")
    data = {}
    for ticker in TICKERS:
        df = fetch_bars(ticker, TF, DATE_START, DATE_END)
        if df.empty:
            print(f"  {ticker}: no data!")
            continue
        df = filter_rth(df)
        print(f"  {ticker}: {len(df)} bars")
        data[ticker] = df

    total_combos = len(BB_PERIODS) * len(BB_STDS) * len(RSI_ENTRIES) * len(STOP_PCTS)
    print(f"\nSweeping {total_combos} combos "
          f"({len(BB_PERIODS)} periods x {len(BB_STDS)} stds x "
          f"{len(RSI_ENTRIES)} RSI x {len(STOP_PCTS)} stops)")

    # Also include 1h baseline for comparison
    print("\nAlso running 1h baseline...")
    data_1h = {}
    for ticker in TICKERS:
        df = fetch_bars(ticker, 60, DATE_START, DATE_END)
        if not df.empty:
            df = filter_rth(df)
            data_1h[ticker] = df

    # 1h baseline
    baseline_trades = []
    for ticker in TICKERS:
        df = data_1h.get(ticker)
        if df is None:
            continue
        trades = run_bb_rsi_longs(
            df, ticker, 60,
            bb_period=20, bb_std=2.0, rsi_period=RSI_PERIOD,
            rsi_entry=30, stop_pct=0.05,
            is_daily=False, max_hold_days=MAX_HOLD_DAYS,
        )
        baseline_trades.extend(trades)
    baseline_trades.sort(key=lambda t: t.entry_time)
    bl_fixed = fixed_option_stats(baseline_trades)
    bl_comp = compound_sim(baseline_trades)

    results = []

    for bb_period, bb_std, rsi_entry, stop_pct in itertools.product(
        BB_PERIODS, BB_STDS, RSI_ENTRIES, STOP_PCTS
    ):
        all_trades = []
        for ticker in TICKERS:
            df = data.get(ticker)
            if df is None or len(df) < bb_period + 20:
                continue
            trades = run_bb_rsi_longs(
                df, ticker, TF,
                bb_period=bb_period,
                bb_std=bb_std,
                rsi_period=RSI_PERIOD,
                rsi_entry=rsi_entry,
                stop_pct=stop_pct,
                is_daily=False,
                max_hold_days=MAX_HOLD_DAYS,
            )
            all_trades.extend(trades)

        if not all_trades:
            continue

        all_trades.sort(key=lambda t: t.entry_time)
        fixed = fixed_option_stats(all_trades)
        comp = compound_sim(all_trades)

        if fixed.get("trades", 0) >= 10:
            results.append({
                "bb_period": bb_period,
                "bb_std": bb_std,
                "rsi_entry": rsi_entry,
                "stop_pct": stop_pct,
                "trades": fixed["trades"],
                "wr": fixed["wr"],
                "pf": fixed["pf"],
                "total_pnl": fixed["total_pnl"],
                "max_dd": fixed["max_dd"],
                "per_trade": fixed["per_trade"],
                "avg_win": fixed["avg_win"],
                "avg_loss": fixed["avg_loss"],
                "comp_end": comp["end_balance"],
                "comp_dd": comp["max_dd_pct"],
                "comp_return": comp["return_pct"],
            })

    df_results = pd.DataFrame(results)

    # ─── Print 1h baseline ───────────────────────────────────────────
    print("\n" + "=" * 130)
    print("  1h BASELINE (BB=20/2.0, RSI<30, stop=5%)")
    print("=" * 130)
    print(f"  Trades: {bl_fixed['trades']}  WR: {bl_fixed['wr']:.1f}%  "
          f"PF: {bl_fixed['pf']:.2f}  $/trade: ${bl_fixed['per_trade']:,.0f}  "
          f"Avg Win: ${bl_fixed['avg_win']:,.0f}  Avg Loss: ${bl_fixed['avg_loss']:,.0f}  "
          f"DD: ${bl_fixed['max_dd']:,.0f}")
    print(f"  Compounding: ${ACCOUNT_SIZE:,} → ${bl_comp['end_balance']:,.0f} "
          f"({bl_comp['return_pct']:+,.0f}%)  Max DD: {bl_comp['max_dd_pct']:.1f}%")

    # ─── Top 30 by PF (minimum 50 trades) ────────────────────────────
    viable = df_results[df_results["trades"] >= 50].copy()
    viable["score"] = viable["pf"] * np.log1p(viable["trades"])

    print("\n" + "=" * 130)
    print("  15m TOP 30 BY PF (min 50 trades) — sorted by PF")
    print("=" * 130)
    print(f"  {'BB':>5} {'Std':>5} {'RSI':>4} {'Stop':>5} "
          f"{'Trades':>6} {'WR':>6} {'PF':>6} {'$/trade':>8} "
          f"{'AvgWin':>7} {'AvgLoss':>8} {'FixDD':>7} "
          f"{'Comp$':>12} {'CompDD':>6}")
    print(f"  {'-'*110}")

    for _, r in viable.sort_values("pf", ascending=False).head(30).iterrows():
        flag = ""
        if r["pf"] >= bl_fixed["pf"] and r["trades"] >= bl_fixed["trades"]:
            flag = " ** BEATS 1h"
        elif r["pf"] >= bl_fixed["pf"]:
            flag = " * PF match"
        print(f"  {r['bb_period']:>5} {r['bb_std']:>5.2f} {r['rsi_entry']:>4} "
              f"{r['stop_pct']:>5.2f} "
              f"{r['trades']:>6} {r['wr']:>5.1f}% {r['pf']:>6.2f} "
              f"${r['per_trade']:>7,.0f} ${r['avg_win']:>6,.0f} "
              f"${r['avg_loss']:>7,.0f} ${r['max_dd']:>6,.0f} "
              f"${r['comp_end']:>11,.0f} {r['comp_dd']:>5.1f}%{flag}")

    # ─── Top 30 by score (PF * log(trades)) ──────────────────────────
    print("\n" + "=" * 130)
    print("  15m TOP 30 BY PF × log(TRADES) — balanced ranking")
    print("=" * 130)
    print(f"  {'BB':>5} {'Std':>5} {'RSI':>4} {'Stop':>5} "
          f"{'Trades':>6} {'WR':>6} {'PF':>6} {'$/trade':>8} "
          f"{'AvgWin':>7} {'AvgLoss':>8} {'FixDD':>7} "
          f"{'Comp$':>12} {'CompDD':>6}")
    print(f"  {'-'*110}")

    for _, r in viable.sort_values("score", ascending=False).head(30).iterrows():
        flag = ""
        if r["pf"] >= bl_fixed["pf"] and r["trades"] >= bl_fixed["trades"]:
            flag = " ** BEATS 1h"
        elif r["pf"] >= bl_fixed["pf"]:
            flag = " * PF match"
        print(f"  {r['bb_period']:>5} {r['bb_std']:>5.2f} {r['rsi_entry']:>4} "
              f"{r['stop_pct']:>5.2f} "
              f"{r['trades']:>6} {r['wr']:>5.1f}% {r['pf']:>6.2f} "
              f"${r['per_trade']:>7,.0f} ${r['avg_win']:>6,.0f} "
              f"${r['avg_loss']:>7,.0f} ${r['max_dd']:>6,.0f} "
              f"${r['comp_end']:>11,.0f} {r['comp_dd']:>5.1f}%{flag}")

    # ─── Head-to-head: best 15m vs 1h ────────────────────────────────
    print("\n" + "=" * 130)
    print("  HEAD-TO-HEAD: Best 15m configs vs 1h baseline")
    print("=" * 130)

    # Find configs that beat 1h on PF while having more trades
    beats = viable[
        (viable["pf"] >= bl_fixed["pf"]) &
        (viable["trades"] > bl_fixed["trades"])
    ].sort_values("trades", ascending=False)

    if beats.empty:
        # Find closest
        close = viable[viable["pf"] >= bl_fixed["pf"] * 0.9].sort_values("pf", ascending=False)
        print(f"\n  No 15m config beats 1h PF ({bl_fixed['pf']:.2f}) with more trades.")
        print(f"  Closest configs (PF >= {bl_fixed['pf']*0.9:.2f}):")
        for _, r in close.head(10).iterrows():
            print(f"    BB({r['bb_period']},{r['bb_std']:.2f}) RSI<{r['rsi_entry']} "
                  f"stop={r['stop_pct']} → {r['trades']} trades, "
                  f"PF {r['pf']:.2f}, $/t ${r['per_trade']:,.0f}")
    else:
        print(f"\n  {len(beats)} configs beat 1h on BOTH PF and trade count:")
        for _, r in beats.head(10).iterrows():
            print(f"    BB({r['bb_period']},{r['bb_std']:.2f}) RSI<{r['rsi_entry']} "
                  f"stop={r['stop_pct']} → {r['trades']} trades, "
                  f"PF {r['pf']:.2f}, $/t ${r['per_trade']:,.0f}, "
                  f"comp ${r['comp_end']:,.0f}")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
