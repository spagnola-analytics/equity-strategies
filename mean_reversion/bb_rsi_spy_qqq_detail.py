"""
BB+RSI SPY+QQQ Options — Detailed Trade Log + Equity Curve
============================================================
The best config from sweep: SPY+QQQ, 1h, wide_stop (5%), 10% risk/trade.
Prints every trade, per-trade option P&L, and saves equity curve.

Usage: python3 bb_rsi_spy_qqq_detail.py
"""

from __future__ import annotations

import os
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

from mean_reversion_intraday import (
    fetch_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    BB_PERIOD, RSI_PERIOD, MAX_HOLD_DAYS, Trade,
)

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "outputs", "spy_qqq_detail")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

# Best config from sweep
TICKERS = ["SPY", "QQQ"]
TF = 60  # 1h
PARAMS = {"rsi_entry": 30, "bb_std": 2.0, "stop_pct": 0.05}  # wide_stop
RISK_PCT = 0.10

# SPY/QQQ option assumptions
PREMIUM = 3.00
DELTA = 0.50
SPREAD = 0.08
THETA_DAY = 0.05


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


def option_pnl_for_trade(trade: Trade, balance: float) -> tuple[float, int, float]:
    """Returns (pnl, contracts, capital_risked)."""
    max_spend = balance * RISK_PCT
    contracts = max(1, int(max_spend / (PREMIUM * 100)))
    capital_risked = contracts * PREMIUM * 100

    if balance < PREMIUM * 100:
        return 0.0, 0, 0.0

    underlying_move = trade.exit_price - trade.entry_price
    option_price_move = DELTA * underlying_move
    days_held = get_days_held(trade)
    theta_cost = THETA_DAY * days_held
    net_move = option_price_move - theta_cost - SPREAD

    pnl = net_move * 100 * contracts
    pnl = max(pnl, -capital_risked)
    return pnl, contracts, capital_risked


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("BB+RSI SPY+QQQ Options — Detailed Analysis")
    print(f"Config: 1h, RSI<{PARAMS['rsi_entry']}, BB={PARAMS['bb_std']}, "
          f"stop={PARAMS['stop_pct']}, {RISK_PCT*100:.0f}% risk/trade")
    print(f"Account: ${ACCOUNT_SIZE:,} | Period: {DATE_START} to {DATE_END}")
    print(f"Options: ATM call, ${PREMIUM}/share premium, "
          f"delta={DELTA}, spread=${SPREAD}, theta=${THETA_DAY}/day")
    print("=" * 110)

    # Fetch and run
    all_trades = []
    for ticker in TICKERS:
        df = fetch_bars(ticker, TF, DATE_START, DATE_END)
        if df.empty:
            print(f"  {ticker}: no data")
            continue
        df = filter_rth(df)
        trades = run_bb_rsi_longs(
            df, ticker, TF,
            bb_period=BB_PERIOD,
            bb_std=PARAMS["bb_std"],
            rsi_period=RSI_PERIOD,
            rsi_entry=PARAMS["rsi_entry"],
            stop_pct=PARAMS["stop_pct"],
            is_daily=False,
            max_hold_days=MAX_HOLD_DAYS,
        )
        all_trades.extend(trades)
        print(f"  {ticker}: {len(trades)} trades")

    # Sort by entry time
    all_trades.sort(key=lambda t: t.entry_time)
    print(f"\nTotal: {len(all_trades)} trades")

    # ─── Fixed-size P&L (no compounding, 1 contract per trade) ────────
    print("\n" + "=" * 110)
    print("FIXED SIZE: 1 contract per trade (no compounding)")
    print("=" * 110)

    fixed_pnls = []
    print(f"\n  {'#':>3} {'Ticker':<5} {'Entry Date':<12} {'Exit Date':<12} "
          f"{'Entry':>8} {'Exit':>8} {'Move%':>6} {'Exit':>7} "
          f"{'Days':>4} {'OptP&L':>8} {'Cumul':>9}")
    print(f"  {'-'*100}")

    cumul = 0
    for i, trade in enumerate(all_trades, 1):
        underlying_move = trade.exit_price - trade.entry_price
        option_price_move = DELTA * underlying_move
        days_held = get_days_held(trade)
        theta_cost = THETA_DAY * days_held
        net_move = option_price_move - theta_cost - SPREAD
        pnl = net_move * 100  # 1 contract = 100 shares
        pnl = max(pnl, -PREMIUM * 100)
        fixed_pnls.append(pnl)
        cumul += pnl

        pct_move = (trade.exit_price - trade.entry_price) / trade.entry_price * 100
        entry_date = trade.entry_time.strftime("%Y-%m-%d") if trade.entry_time else "?"
        exit_date = trade.exit_time.strftime("%Y-%m-%d") if trade.exit_time else "?"

        print(f"  {i:>3} {trade.ticker:<5} {entry_date:<12} {exit_date:<12} "
              f"${trade.entry_price:>7.2f} ${trade.exit_price:>7.2f} "
              f"{pct_move:>+5.2f}% {trade.exit_reason:>7} "
              f"{days_held:>4}d ${pnl:>+7.0f} ${cumul:>8,.0f}")

    fixed_stats = compute_stats(fixed_pnls)
    print(f"\n  Fixed-size summary (1 contract/trade, ${PREMIUM*100:.0f} risk each):")
    print(f"    Trades:   {fixed_stats['trades']}")
    print(f"    Win Rate: {fixed_stats['wr']:.1f}%")
    print(f"    PF:       {fixed_stats['pf']:.2f}")
    print(f"    Total:    ${fixed_stats['total_pnl']:,.0f}")
    print(f"    Avg Win:  ${fixed_stats['avg_win']:,.0f}")
    print(f"    Avg Loss: ${fixed_stats['avg_loss']:,.0f}")
    print(f"    Max DD:   ${fixed_stats['max_dd']:,.0f}")
    print(f"    $/trade:  ${fixed_stats['per_trade']:,.0f}")

    # ─── Compounding sim ─────────────────────────────────────────────
    print("\n" + "=" * 110)
    print(f"COMPOUNDING: {RISK_PCT*100:.0f}% of account per trade")
    print("=" * 110)

    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    equity = [balance]
    equity_dates = [all_trades[0].entry_time if all_trades else None]
    wins = 0
    losses = 0

    print(f"\n  {'#':>3} {'Ticker':<5} {'Date':<12} {'Contracts':>9} "
          f"{'Risked':>8} {'OptP&L':>8} {'Balance':>10} {'DD%':>6}")
    print(f"  {'-'*75}")

    for i, trade in enumerate(all_trades, 1):
        pnl, contracts, capital_risked = option_pnl_for_trade(trade, balance)
        if contracts == 0:
            print(f"  {i:>3} *** Can't afford a contract, stopping ***")
            break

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
        equity_dates.append(trade.exit_time)

        entry_date = trade.entry_time.strftime("%Y-%m-%d") if trade.entry_time else "?"
        print(f"  {i:>3} {trade.ticker:<5} {entry_date:<12} {contracts:>9} "
              f"${capital_risked:>7,.0f} ${pnl:>+7,.0f} "
              f"${balance:>9,.0f} {dd_pct:>5.1f}%")

    total = wins + losses
    print(f"\n  Compounding summary:")
    print(f"    Start:    ${ACCOUNT_SIZE:,}")
    print(f"    End:      ${balance:,.0f}")
    print(f"    Return:   {(balance/ACCOUNT_SIZE - 1)*100:,.1f}%")
    print(f"    Trades:   {total} ({wins}W / {losses}L)")
    print(f"    WR:       {100*wins/total:.1f}%" if total > 0 else "")
    print(f"    Max DD:   {max_dd_pct:.1f}%")
    print(f"    Peak:     ${peak:,.0f}")

    # ─── Equity Curve Plot ───────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Fixed-size equity curve
    fixed_equity = np.cumsum([0] + fixed_pnls)
    axes[0].plot(range(len(fixed_equity)), fixed_equity, 'b-', linewidth=1.5)
    axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_title(f"BB+RSI SPY+QQQ 1h Options — Fixed Size (1 contract/trade)\n"
                      f"RSI<{PARAMS['rsi_entry']}, BB={PARAMS['bb_std']}, "
                      f"stop={PARAMS['stop_pct']} | {fixed_stats['trades']} trades, "
                      f"WR {fixed_stats['wr']:.0f}%, PF {fixed_stats['pf']:.2f}")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("Cumulative P&L ($)")
    axes[0].grid(True, alpha=0.3)

    # Add drawdown shading
    fixed_peak = np.maximum.accumulate(fixed_equity)
    axes[0].fill_between(range(len(fixed_equity)),
                          fixed_equity, fixed_peak,
                          alpha=0.15, color='red', label='Drawdown')
    axes[0].legend()

    # Compounding equity curve
    axes[1].plot(range(len(equity)), equity, 'g-', linewidth=1.5)
    axes[1].axhline(y=ACCOUNT_SIZE, color='gray', linestyle='--', alpha=0.5,
                     label=f'Start ${ACCOUNT_SIZE:,}')
    axes[1].set_title(f"Compounding ({RISK_PCT*100:.0f}% risk/trade) — "
                      f"${ACCOUNT_SIZE:,} → ${balance:,.0f} | "
                      f"Max DD {max_dd_pct:.1f}%")
    axes[1].set_xlabel("Trade #")
    axes[1].set_ylabel("Account Balance ($)")
    axes[1].grid(True, alpha=0.3)

    comp_peak = np.maximum.accumulate(equity)
    axes[1].fill_between(range(len(equity)),
                          equity, comp_peak,
                          alpha=0.15, color='red', label='Drawdown')
    axes[1].legend()

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "spy_qqq_1h_equity.png")
    plt.savefig(chart_path, dpi=150)
    print(f"\n  Equity curve saved: {chart_path}")

    # ─── P&L Distribution ────────────────────────────────────────────
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

    axes2[0].hist(fixed_pnls, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes2[0].axvline(x=0, color='red', linestyle='--')
    axes2[0].axvline(x=np.mean(fixed_pnls), color='green', linestyle='--',
                      label=f'Mean: ${np.mean(fixed_pnls):,.0f}')
    axes2[0].set_title("Option P&L Distribution (fixed 1 contract)")
    axes2[0].set_xlabel("P&L per trade ($)")
    axes2[0].set_ylabel("Count")
    axes2[0].legend()

    # Win/loss by exit reason
    reasons = {}
    for t, pnl in zip(all_trades, fixed_pnls):
        r = t.exit_reason
        if r not in reasons:
            reasons[r] = {"pnls": [], "count": 0}
        reasons[r]["pnls"].append(pnl)
        reasons[r]["count"] += 1

    reason_labels = list(reasons.keys())
    reason_avg = [np.mean(reasons[r]["pnls"]) for r in reason_labels]
    reason_counts = [reasons[r]["count"] for r in reason_labels]
    colors = ['green' if avg > 0 else 'red' for avg in reason_avg]

    bars = axes2[1].bar(reason_labels, reason_avg, color=colors, edgecolor='black', alpha=0.7)
    for bar, count in zip(bars, reason_counts):
        axes2[1].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                       f'n={count}', ha='center', va='bottom', fontsize=10)
    axes2[1].axhline(y=0, color='black', linewidth=0.5)
    axes2[1].set_title("Avg Option P&L by Exit Reason")
    axes2[1].set_ylabel("Avg P&L ($)")

    plt.tight_layout()
    dist_path = os.path.join(OUTPUT_DIR, "spy_qqq_1h_distribution.png")
    plt.savefig(dist_path, dpi=150)
    print(f"  Distribution chart saved: {dist_path}")


if __name__ == "__main__":
    main()
