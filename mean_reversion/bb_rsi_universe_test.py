"""
BB+RSI Universe Test — What tickers/instruments actually work?
===============================================================
Tests both configs (1h default + 15m wide) on a broad universe:
- Index ETFs: SPY, QQQ, IWM, DIA
- Mega-cap tech: NVDA, AAPL, MSFT, AMZN, META, GOOGL
- MES proxy: ES (S&P futures via Polygon, ticker "ES" may not work)

Also checks overnight hold frequency to answer the prop firm question.

Usage: python3 bb_rsi_universe_test.py
"""

from __future__ import annotations

import os
from collections import Counter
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

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

# Option assumptions per ticker group
OPTION_PARAMS = {
    # Index ETFs: tightest spreads
    "SPY":   {"premium": 3.00, "delta": 0.50, "spread": 0.08, "theta": 0.05},
    "QQQ":   {"premium": 3.00, "delta": 0.50, "spread": 0.08, "theta": 0.05},
    "IWM":   {"premium": 1.50, "delta": 0.50, "spread": 0.08, "theta": 0.04},
    "DIA":   {"premium": 2.00, "delta": 0.50, "spread": 0.08, "theta": 0.04},
    # Mega-caps: tight spreads, slightly higher theta
    "NVDA":  {"premium": 3.00, "delta": 0.50, "spread": 0.06, "theta": 0.05},
    "AAPL":  {"premium": 2.00, "delta": 0.50, "spread": 0.05, "theta": 0.04},
    "MSFT":  {"premium": 2.50, "delta": 0.50, "spread": 0.05, "theta": 0.04},
    "AMZN":  {"premium": 2.50, "delta": 0.50, "spread": 0.05, "theta": 0.04},
    "META":  {"premium": 3.00, "delta": 0.50, "spread": 0.06, "theta": 0.05},
    "GOOGL": {"premium": 2.00, "delta": 0.50, "spread": 0.05, "theta": 0.04},
}

CONFIGS = {
    "1h_default": {"tf": 60, "bb_period": 20, "bb_std": 2.0, "rsi_entry": 30, "stop_pct": 0.05},
    "15m_wide":   {"tf": 15, "bb_period": 50, "bb_std": 2.5, "rsi_entry": 35, "stop_pct": 0.03},
}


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


def option_pnl_fixed(trade: Trade, ticker: str) -> float:
    """1 contract fixed size option P&L."""
    p = OPTION_PARAMS.get(ticker, {"premium": 2.50, "delta": 0.50, "spread": 0.08, "theta": 0.05})
    underlying_move = trade.exit_price - trade.entry_price
    option_move = p["delta"] * underlying_move
    days = get_days_held(trade)
    net = option_move - p["theta"] * days - p["spread"]
    pnl = net * 100
    return max(pnl, -p["premium"] * 100)


def compound_sim(trades: list[Trade], ticker: str, risk_pct: float = 0.10) -> dict:
    p = OPTION_PARAMS.get(ticker, {"premium": 2.50, "delta": 0.50, "spread": 0.08, "theta": 0.05})
    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    wins = losses = 0

    for trade in trades:
        contracts = max(1, int(balance * risk_pct / (p["premium"] * 100)))
        if balance < p["premium"] * 100:
            break
        underlying_move = trade.exit_price - trade.entry_price
        option_move = p["delta"] * underlying_move
        days = get_days_held(trade)
        net = option_move - p["theta"] * days - p["spread"]
        pnl = max(net * 100 * contracts, -contracts * p["premium"] * 100)
        balance += pnl
        if pnl > 0: wins += 1
        else: losses += 1
        if balance > peak: peak = balance
        dd = (peak - balance) / peak * 100 if peak > 0 else 0
        if dd > max_dd_pct: max_dd_pct = dd
        if balance <= 0: break

    total = wins + losses
    return {
        "end": balance, "return_pct": (balance / ACCOUNT_SIZE - 1) * 100,
        "trades": total, "wr": 100 * wins / total if total else 0,
        "max_dd": max_dd_pct, "peak": peak,
    }


def analyze_overnight(trades: list[Trade]) -> dict:
    """How many trades require overnight holds?"""
    same_day = 0
    overnight = 0
    multi_day = 0

    for t in trades:
        days = get_days_held(t)
        if days <= 1:
            # Check if entry and exit on same calendar day
            if t.entry_time and t.exit_time:
                ed = t.entry_time
                xd = t.exit_time
                if hasattr(ed, 'date'):
                    ed = ed.date() if ed.tzinfo is None else ed.tz_convert("US/Eastern").date()
                if hasattr(xd, 'date'):
                    xd = xd.date() if xd.tzinfo is None else xd.tz_convert("US/Eastern").date()
                if ed == xd:
                    same_day += 1
                else:
                    overnight += 1
            else:
                same_day += 1
        else:
            multi_day += 1

    total = same_day + overnight + multi_day
    return {
        "same_day": same_day,
        "overnight": overnight,
        "multi_day": multi_day,
        "pct_same_day": 100 * same_day / total if total else 0,
        "pct_needs_overnight": 100 * (overnight + multi_day) / total if total else 0,
    }


def main():
    print("BB+RSI Universe Test")
    print(f"Period: {DATE_START} to {DATE_END} | Account: ${ACCOUNT_SIZE:,}")
    print("=" * 140)

    all_tickers = list(OPTION_PARAMS.keys())

    # ─── Run all combos ──────────────────────────────────────────────
    results = []

    for config_name, cfg in CONFIGS.items():
        tf = cfg["tf"]
        tf_label = f"{tf}m" if tf < 60 else f"{tf//60}h"

        print(f"\n{'─'*80}")
        print(f"  Config: {config_name} ({tf_label}, BB({cfg['bb_period']},{cfg['bb_std']}), "
              f"RSI<{cfg['rsi_entry']}, stop={cfg['stop_pct']})")
        print(f"{'─'*80}")

        for ticker in all_tickers:
            try:
                df = fetch_bars(ticker, tf, DATE_START, DATE_END)
            except Exception as e:
                print(f"  {ticker}: fetch failed ({e})")
                continue
            if df.empty:
                print(f"  {ticker}: no data")
                continue
            df = filter_rth(df)
            if len(df) < cfg["bb_period"] + 20:
                print(f"  {ticker}: too few bars")
                continue

            trades = run_bb_rsi_longs(
                df, ticker, tf,
                bb_period=cfg["bb_period"],
                bb_std=cfg["bb_std"],
                rsi_period=RSI_PERIOD,
                rsi_entry=cfg["rsi_entry"],
                stop_pct=cfg["stop_pct"],
                is_daily=False,
                max_hold_days=MAX_HOLD_DAYS,
            )

            if not trades:
                print(f"  {ticker}: 0 trades")
                continue

            # Stock-level stats
            stock_pnls = [t.pnl_dollars for t in trades]
            ss = compute_stats(stock_pnls)

            # Options stats (fixed 1 contract)
            opt_pnls = [option_pnl_fixed(t, ticker) for t in trades]
            os_ = compute_stats(opt_pnls)

            # Compounding
            comp = compound_sim(trades, ticker)

            # Overnight analysis
            on = analyze_overnight(trades)

            results.append({
                "config": config_name,
                "ticker": ticker,
                "trades": ss["trades"],
                "stock_pf": ss["pf"],
                "stock_wr": ss["wr"],
                "opt_pf": os_["pf"],
                "opt_wr": os_["wr"],
                "opt_per_trade": os_["per_trade"],
                "opt_avg_win": os_["avg_win"],
                "opt_avg_loss": os_["avg_loss"],
                "opt_dd": os_["max_dd"],
                "comp_end": comp["end"],
                "comp_dd": comp["max_dd"],
                "pct_same_day": on["pct_same_day"],
                "pct_overnight": on["pct_needs_overnight"],
                "same_day": on["same_day"],
                "overnight": on["overnight"] + on["multi_day"],
            })

    # ─── Print results table ─────────────────────────────────────────
    df = pd.DataFrame(results)

    for config_name in CONFIGS:
        subset = df[df["config"] == config_name].copy()
        if subset.empty:
            continue

        print(f"\n\n{'='*140}")
        print(f"  {config_name}")
        print(f"{'='*140}")
        print(f"  {'Ticker':<7} {'Trades':>6} {'StockPF':>8} {'OptPF':>6} {'OptWR':>6} "
              f"{'$/trade':>8} {'AvgWin':>7} {'AvgLoss':>8} {'OptDD':>7} "
              f"{'Comp$':>10} {'CompDD':>6} "
              f"{'SameDay':>8} {'O/N':>5} {'%O/N':>5}")
        print(f"  {'-'*125}")

        for _, r in subset.sort_values("opt_pf", ascending=False).iterrows():
            flag = ""
            if r["opt_pf"] >= 2.0 and r["trades"] >= 30:
                flag = " <<<< LIVE"
            elif r["opt_pf"] >= 1.5 and r["trades"] >= 20:
                flag = " <<< OK"
            elif r["opt_pf"] < 1.0:
                flag = " [NO EDGE]"

            print(f"  {r['ticker']:<7} {r['trades']:>6} {r['stock_pf']:>8.2f} "
                  f"{r['opt_pf']:>6.2f} {r['opt_wr']:>5.1f}% "
                  f"${r['opt_per_trade']:>7,.0f} ${r['opt_avg_win']:>6,.0f} "
                  f"${r['opt_avg_loss']:>7,.0f} ${r['opt_dd']:>6,.0f} "
                  f"${r['comp_end']:>9,.0f} {r['comp_dd']:>5.1f}% "
                  f"{r['same_day']:>7.0f} {r['overnight']:>5.0f} "
                  f"{r['pct_overnight']:>4.0f}%{flag}")

    # ─── Combined basket tests ───────────────────────────────────────
    print(f"\n\n{'='*140}")
    print("  COMBINED BASKETS")
    print(f"{'='*140}")

    baskets = {
        "SPY+QQQ": ["SPY", "QQQ"],
        "All indices": ["SPY", "QQQ", "IWM", "DIA"],
        "Mega-caps only": ["NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL"],
        "Indices+Mega": ["SPY", "QQQ", "IWM", "DIA", "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL"],
    }

    for config_name, cfg in CONFIGS.items():
        tf = cfg["tf"]
        print(f"\n  {config_name}:")

        for basket_name, tickers in baskets.items():
            all_trades = []
            for ticker in tickers:
                try:
                    d = fetch_bars(ticker, tf, DATE_START, DATE_END)
                except:
                    continue
                if d.empty:
                    continue
                d = filter_rth(d)
                if len(d) < cfg["bb_period"] + 20:
                    continue
                trades = run_bb_rsi_longs(
                    d, ticker, tf,
                    bb_period=cfg["bb_period"], bb_std=cfg["bb_std"],
                    rsi_period=RSI_PERIOD, rsi_entry=cfg["rsi_entry"],
                    stop_pct=cfg["stop_pct"], is_daily=False,
                    max_hold_days=MAX_HOLD_DAYS,
                )
                all_trades.extend(trades)

            if not all_trades:
                continue

            all_trades.sort(key=lambda t: t.entry_time)

            # Use SPY option params as proxy for basket
            opt_pnls = [option_pnl_fixed(t, t.ticker) for t in all_trades]
            os_ = compute_stats(opt_pnls)
            on = analyze_overnight(all_trades)

            # Compound using per-ticker option params
            balance = float(ACCOUNT_SIZE)
            peak = balance
            max_dd_pct = 0
            for t in all_trades:
                p = OPTION_PARAMS.get(t.ticker, OPTION_PARAMS["SPY"])
                contracts = max(1, int(balance * 0.10 / (p["premium"] * 100)))
                if balance < p["premium"] * 100:
                    break
                um = t.exit_price - t.entry_price
                om = p["delta"] * um
                days = get_days_held(t)
                net = om - p["theta"] * days - p["spread"]
                pnl = max(net * 100 * contracts, -contracts * p["premium"] * 100)
                balance += pnl
                if balance > peak: peak = balance
                dd = (peak - balance) / peak * 100 if peak > 0 else 0
                if dd > max_dd_pct: max_dd_pct = dd
                if balance <= 0: break

            print(f"    {basket_name:<20} {os_['trades']:>5} trades  "
                  f"OptPF {os_['pf']:>5.2f}  WR {os_['wr']:>5.1f}%  "
                  f"$/t ${os_['per_trade']:>6,.0f}  DD ${os_['max_dd']:>6,.0f}  "
                  f"Comp ${balance:>10,.0f} ({max_dd_pct:.0f}% DD)  "
                  f"O/N {on['pct_needs_overnight']:.0f}%")

    # ─── Overnight summary ───────────────────────────────────────────
    print(f"\n\n{'='*140}")
    print("  OVERNIGHT HOLD ANALYSIS (for prop firm compatibility)")
    print(f"{'='*140}")
    print("  If >50% of trades need overnight holds, the strategy can't run on a no-overnight prop firm.\n")

    for config_name in CONFIGS:
        subset = df[df["config"] == config_name]
        print(f"  {config_name}:")
        for _, r in subset.iterrows():
            status = "OK for day-only" if r["pct_overnight"] < 30 else \
                     "NEEDS OVERNIGHT" if r["pct_overnight"] > 50 else "BORDERLINE"
            print(f"    {r['ticker']:<7}: {r['pct_same_day']:.0f}% same-day, "
                  f"{r['pct_overnight']:.0f}% overnight → {status}")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
