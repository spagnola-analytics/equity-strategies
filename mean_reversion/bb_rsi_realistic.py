"""
BB+RSI Realistic Backtest — Fixed Execution Model
===================================================
Fixes from the original mean_reversion_intraday.py:

1. SIGNAL on bar N close, FILL on bar N+1 open (no same-bar entry)
2. Bid/ask slippage on entry AND exit (half-spread penalty each way)
3. Exits also checked on next-bar open after signal bar
4. Options model uses realistic per-trade IV/theta scaling:
   - Theta scales with sqrt(DTE) not linearly
   - IV expansion during dips (higher premiums = more theta)
   - Spread widens during vol spikes
   - Delta is NOT fixed — decays as option moves OTM on losers

Tests: SPY, QQQ, META, IWM on both 1h and 15m configs.
Compares A (original) vs B (realistic) side by side.

Usage: python3 bb_rsi_realistic.py
"""

from __future__ import annotations

import os
from zoneinfo import ZoneInfo
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from dotenv import load_dotenv
load_dotenv()

from mean_reversion_intraday import (
    fetch_bars, filter_rth, compute_stats, compute_rsi, compute_bollinger,
    BB_PERIOD, RSI_PERIOD, MAX_HOLD_DAYS, POSITION_SIZE, COMMISSION_PER_SHARE,
    Trade,
)

# Also import original for A/B comparison
from mean_reversion_intraday import run_bb_rsi_longs as run_original

ET = ZoneInfo("US/Eastern")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

# ─── Underlying slippage (half-spread in %) ──────────────────────────
# SPY: ~$0.01 spread on $500 = 0.002%
# QQQ: ~$0.01 spread on $500 = 0.002%
# META: ~$0.05 spread on $600 = 0.008%
# IWM: ~$0.01 spread on $200 = 0.005%
UNDERLYING_HALF_SPREAD = {
    "SPY": 0.00002, "QQQ": 0.00002, "IWM": 0.00005,
    "DIA": 0.00003, "META": 0.00008, "NVDA": 0.00008,
    "AAPL": 0.00005, "MSFT": 0.00005, "AMZN": 0.00006,
    "GOOGL": 0.00005,
}

# ─── Option params (base case — adjusted per trade below) ───────────
OPTION_BASE = {
    "SPY":  {"premium": 3.00, "spread": 0.08, "theta_1d": 0.05, "iv_base": 0.15},
    "QQQ":  {"premium": 3.00, "spread": 0.08, "theta_1d": 0.05, "iv_base": 0.18},
    "META": {"premium": 3.50, "spread": 0.10, "theta_1d": 0.06, "iv_base": 0.30},
    "IWM":  {"premium": 1.50, "spread": 0.08, "theta_1d": 0.04, "iv_base": 0.20},
    "DIA":  {"premium": 2.00, "spread": 0.08, "theta_1d": 0.04, "iv_base": 0.15},
    "NVDA": {"premium": 4.00, "spread": 0.12, "theta_1d": 0.07, "iv_base": 0.40},
    "AAPL": {"premium": 2.00, "spread": 0.06, "theta_1d": 0.04, "iv_base": 0.22},
    "MSFT": {"premium": 2.50, "spread": 0.06, "theta_1d": 0.04, "iv_base": 0.22},
    "AMZN": {"premium": 2.50, "spread": 0.08, "theta_1d": 0.05, "iv_base": 0.28},
    "GOOGL":{"premium": 2.00, "spread": 0.06, "theta_1d": 0.04, "iv_base": 0.25},
}


# ─── Realistic backtest engine ───────────────────────────────────────

def run_bb_rsi_realistic(
    df: pd.DataFrame,
    ticker: str,
    tf_minutes: int,
    bb_period: int = BB_PERIOD,
    bb_std: float = 2.0,
    rsi_period: int = RSI_PERIOD,
    rsi_entry: int = 30,
    stop_pct: float = 0.05,
    is_daily: bool = False,
    max_hold_days: int = MAX_HOLD_DAYS,
) -> list[Trade]:
    """BB+RSI with realistic execution:
    - Signal on bar N close → entry on bar N+1 open + slippage
    - Exit signal on bar N close → exit on bar N+1 open + slippage
    - Stop checked against bar low (worst case)
    """
    if len(df) < bb_period + 10:
        return []

    close = df["close"]
    open_ = df["open"]
    low = df["low"]
    sma, upper, lower = compute_bollinger(close, bb_period, bb_std)
    rsi = compute_rsi(close, rsi_period)

    half_spread = UNDERLYING_HALF_SPREAD.get(ticker, 0.00005)

    trades = []
    position = False
    entry_price = 0.0
    entry_time = None
    entry_idx = 0
    signal_bar = False  # flag: signal fired on previous bar, fill on this bar

    for i in range(bb_period + rsi_period, len(df)):
        price = close.iloc[i]
        bar_open = open_.iloc[i]
        bar_low = low.iloc[i]
        ts = df["timestamp"].iloc[i]
        r = rsi.iloc[i]
        mid = sma.iloc[i]
        lo = lower.iloc[i]

        if np.isnan(r) or np.isnan(mid) or np.isnan(lo):
            signal_bar = False
            continue

        if not position:
            if signal_bar:
                # Fill at this bar's open + slippage (buying → pay ask)
                fill_price = bar_open * (1 + half_spread)
                position = True
                entry_price = fill_price
                entry_time = ts
                entry_idx = i
                signal_bar = False
                # Don't check exit on same bar as entry
                continue

            # Signal: bar closes at/below lower BB + RSI confirms
            if price <= lo and r < rsi_entry:
                signal_bar = True
            else:
                signal_bar = False

        else:
            exit_reason = None
            exit_price = None

            # Check stop against bar low (worst case: SL hit intrabar)
            pct_from_low = (bar_low - entry_price) / entry_price
            if pct_from_low <= -stop_pct:
                exit_reason = "stop"
                # Stop fill at the stop level + slippage
                stop_level = entry_price * (1 - stop_pct)
                exit_price = stop_level * (1 - half_spread)  # selling → hit bid

            # Check mean reversion on close (signal), fill next bar
            # But if stop already hit on this bar, stop takes priority
            if exit_reason is None:
                if price >= mid:
                    # Exit signal — but fill on next bar open
                    # Look ahead to next bar for fill
                    if i + 1 < len(df):
                        next_open = open_.iloc[i + 1]
                        exit_price = next_open * (1 - half_spread)  # selling → hit bid
                        exit_reason = "mean"
                    # If last bar, just exit at close - slippage
                    else:
                        exit_price = price * (1 - half_spread)
                        exit_reason = "mean"

            # Timeout
            if exit_reason is None:
                if is_daily:
                    if (ts - entry_time).days >= 20:
                        exit_reason = "timeout"
                else:
                    entry_date = entry_time.date() if entry_time.tzinfo is None else entry_time.astimezone(ET).date()
                    bar_date = ts.date() if ts.tzinfo is None else ts.astimezone(ET).date()
                    if bar_date > entry_date:
                        bdays = np.busday_count(entry_date, bar_date)
                        if bdays >= max_hold_days:
                            exit_reason = "timeout"
                            # Timeout fill at this bar's open + slippage
                            # (we decide to exit at start of day)
                            exit_price = bar_open * (1 - half_spread)

            if exit_reason and exit_price is not None:
                shares = POSITION_SIZE / entry_price
                pnl = shares * (exit_price - entry_price)
                commission = shares * COMMISSION_PER_SHARE * 2
                pnl -= commission

                trades.append(Trade(
                    entry_time=entry_time,
                    exit_time=ts,
                    ticker=ticker,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    pnl_dollars=pnl,
                    pnl_pct=(exit_price / entry_price - 1) * 100,
                    exit_reason=exit_reason,
                    holding_bars=i - entry_idx,
                ))
                position = False
                signal_bar = False

    return trades


# ─── Realistic options model ─────────────────────────────────────────

def realistic_option_pnl(trade: Trade, ticker: str) -> float:
    """Model option P&L with realistic adjustments:
    - Theta accelerates as DTE shrinks (sqrt scaling)
    - IV expands during dips → higher entry premium + more theta
    - Spread widens during vol → higher friction
    - Delta decays on losing trades (option goes OTM)
    """
    cfg = OPTION_BASE.get(ticker, OPTION_BASE["SPY"])

    # Underlying move
    underlying_pct = (trade.exit_price - trade.entry_price) / trade.entry_price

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

    # ── IV adjustment: BB touch means high vol → IV is elevated ──
    # Entry during a dip means IV is ~20-40% higher than base
    iv_mult = 1.25  # conservative IV expansion during BB touch
    effective_premium = cfg["premium"] * iv_mult
    effective_theta_1d = cfg["theta_1d"] * iv_mult

    # ── Theta: accelerates with sqrt(DTE) ──
    # For 0-2 DTE options, theta is front-loaded
    # Model: total theta = theta_1d * sqrt(days_held) * days_held
    # This makes multi-day holds proportionally worse
    total_theta = effective_theta_1d * days_held * (1 + 0.15 * (days_held - 1))

    # ── Delta adjustment ──
    # ATM entry: delta ≈ 0.50
    # If underlying drops (loser), option goes OTM, delta shrinks
    # If underlying rises (winner), delta stays ~0.50 (still near ATM)
    if underlying_pct < 0:
        # Losing trade: delta decays. For a 2% drop, delta might go from 0.50 to ~0.35
        delta = max(0.20, 0.50 + underlying_pct * 5)  # rough approximation
    else:
        # Winning trade: delta stays near 0.50, slight increase toward ITM
        delta = min(0.65, 0.50 + underlying_pct * 2)

    # ── Option price move ──
    underlying_dollar_move = trade.entry_price * underlying_pct
    option_move = delta * underlying_dollar_move

    # ── Spread: widens during vol (entry) and normalizes on exit ──
    entry_spread = cfg["spread"] * iv_mult  # wider spread during dip
    exit_spread = cfg["spread"]  # normal spread on exit
    total_spread = (entry_spread + exit_spread) / 2  # average

    # ── Net P&L per share ──
    net_move = option_move - total_theta - total_spread

    # ── Position sizing: 1 contract ──
    pnl = net_move * 100
    max_loss = -effective_premium * 100
    pnl = max(pnl, max_loss)

    return pnl


def compound_realistic(trades: list[Trade], ticker: str, risk_pct: float = 0.10) -> dict:
    """Compound sim with realistic option model."""
    cfg = OPTION_BASE.get(ticker, OPTION_BASE["SPY"])
    premium = cfg["premium"] * 1.25  # IV-adjusted premium at entry

    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    wins = losses = 0

    for trade in trades:
        contracts = max(1, int(balance * risk_pct / (premium * 100)))
        if balance < premium * 100:
            break

        base_pnl = realistic_option_pnl(trade, ticker)
        pnl = base_pnl * contracts  # scale by contracts
        max_loss = -contracts * premium * 100
        pnl = max(pnl, max_loss)

        balance += pnl
        if pnl > 0: wins += 1
        else: losses += 1
        if balance > peak: peak = balance
        dd = (peak - balance) / peak * 100 if peak > 0 else 0
        if dd > max_dd_pct: max_dd_pct = dd
        if balance <= 0: break

    total = wins + losses
    return {
        "end": balance,
        "return_pct": (balance / ACCOUNT_SIZE - 1) * 100,
        "trades": total,
        "wr": 100 * wins / total if total else 0,
        "max_dd": max_dd_pct,
    }


# ─── Main ────────────────────────────────────────────────────────────

TICKERS = ["SPY", "QQQ", "META", "IWM"]

CONFIGS = {
    "1h_default": {"tf": 60, "bb_period": 20, "bb_std": 2.0, "rsi_entry": 30, "stop_pct": 0.05},
    "15m_wide":   {"tf": 15, "bb_period": 50, "bb_std": 2.5, "rsi_entry": 35, "stop_pct": 0.03},
}


def main():
    print("BB+RSI Realistic A/B Comparison")
    print(f"Period: {DATE_START} to {DATE_END}")
    print("=" * 150)
    print()
    print("Model A (original): signal bar close = entry price, fixed delta/theta options")
    print("Model B (realistic): signal bar close → next bar open + slippage, realistic option dynamics")
    print()

    for config_name, cfg in CONFIGS.items():
        tf = cfg["tf"]
        tf_label = f"{tf}m" if tf < 60 else f"{tf//60}h"

        print(f"\n{'='*150}")
        print(f"  {config_name} ({tf_label}, BB({cfg['bb_period']},{cfg['bb_std']}), "
              f"RSI<{cfg['rsi_entry']}, stop={cfg['stop_pct']})")
        print(f"{'='*150}")

        # ── Per-ticker results ──
        print(f"\n  {'Ticker':<6} │ {'Model':<9} │ {'Trades':>6} {'WR':>6} {'PF':>6} "
              f"{'$/trade':>8} {'AvgWin':>7} {'AvgLoss':>8} {'MaxDD':>7} "
              f"│ {'OptPF':>6} {'Opt$/t':>7} {'OptDD':>7} {'Comp$':>10} {'CompDD':>6}")
        print(f"  {'-'*145}")

        for ticker in TICKERS:
            try:
                df = fetch_bars(ticker, tf, DATE_START, DATE_END)
            except Exception as e:
                print(f"  {ticker}: fetch error ({e})")
                continue
            if df.empty:
                continue
            df = filter_rth(df)
            if len(df) < cfg["bb_period"] + 20:
                continue

            # Model A: original
            trades_a = run_original(
                df, ticker, tf,
                bb_period=cfg["bb_period"], bb_std=cfg["bb_std"],
                rsi_period=RSI_PERIOD, rsi_entry=cfg["rsi_entry"],
                stop_pct=cfg["stop_pct"], is_daily=False,
                max_hold_days=MAX_HOLD_DAYS,
            )

            # Model B: realistic
            trades_b = run_bb_rsi_realistic(
                df, ticker, tf,
                bb_period=cfg["bb_period"], bb_std=cfg["bb_std"],
                rsi_period=RSI_PERIOD, rsi_entry=cfg["rsi_entry"],
                stop_pct=cfg["stop_pct"], is_daily=False,
                max_hold_days=MAX_HOLD_DAYS,
            )

            for label, trades, is_realistic in [("A orig", trades_a, False),
                                                  ("B real", trades_b, True)]:
                if not trades:
                    print(f"  {ticker:<6} │ {label:<9} │ {'0':>6}")
                    continue

                stock_pnls = [t.pnl_dollars for t in trades]
                ss = compute_stats(stock_pnls)

                # Option P&L
                if is_realistic:
                    opt_pnls = [realistic_option_pnl(t, ticker) for t in trades]
                    comp = compound_realistic(trades, ticker)
                else:
                    # Simple model for A (same as before)
                    p = OPTION_BASE.get(ticker, OPTION_BASE["SPY"])
                    opt_pnls = []
                    for t in trades:
                        um = t.exit_price - t.entry_price
                        om = 0.50 * um
                        if t.entry_time and t.exit_time:
                            ed = t.entry_time
                            xd = t.exit_time
                            if hasattr(ed, 'date'):
                                ed = ed.date() if ed.tzinfo is None else ed.tz_convert("US/Eastern").date()
                            if hasattr(xd, 'date'):
                                xd = xd.date() if xd.tzinfo is None else xd.tz_convert("US/Eastern").date()
                            dh = max(1, int(np.busday_count(ed, xd)))
                        else:
                            dh = 1
                        net = om - p["theta_1d"] * dh - p["spread"]
                        opt_pnls.append(max(net * 100, -p["premium"] * 100))

                    # Simple compound for A
                    bal = float(ACCOUNT_SIZE)
                    pk = bal
                    mdd = 0
                    for t in trades:
                        c = max(1, int(bal * 0.10 / (p["premium"] * 100)))
                        if bal < p["premium"] * 100: break
                        um = t.exit_price - t.entry_price
                        om = 0.50 * um
                        if t.entry_time and t.exit_time:
                            ed2 = t.entry_time
                            xd2 = t.exit_time
                            if hasattr(ed2, 'date'):
                                ed2 = ed2.date() if ed2.tzinfo is None else ed2.tz_convert("US/Eastern").date()
                            if hasattr(xd2, 'date'):
                                xd2 = xd2.date() if xd2.tzinfo is None else xd2.tz_convert("US/Eastern").date()
                            dh2 = max(1, int(np.busday_count(ed2, xd2)))
                        else:
                            dh2 = 1
                        net2 = om - p["theta_1d"] * dh2 - p["spread"]
                        pnl2 = max(net2 * 100 * c, -c * p["premium"] * 100)
                        bal += pnl2
                        if bal > pk: pk = bal
                        d = (pk - bal) / pk * 100 if pk > 0 else 0
                        if d > mdd: mdd = d
                        if bal <= 0: break
                    comp = {"end": bal, "max_dd": mdd, "trades": len(trades)}

                os_ = compute_stats(opt_pnls)

                print(f"  {ticker:<6} │ {label:<9} │ {ss['trades']:>6} {ss['wr']:>5.1f}% "
                      f"{ss['pf']:>6.2f} ${ss['per_trade']:>7,.1f} "
                      f"${ss['avg_win']:>6,.0f} ${ss['avg_loss']:>7,.0f} "
                      f"${ss['max_dd']:>6,.0f} │ "
                      f"{os_['pf']:>6.2f} ${os_['per_trade']:>6,.0f} "
                      f"${os_['max_dd']:>6,.0f} ${comp['end']:>9,.0f} "
                      f"{comp['max_dd']:>5.1f}%")

            print()

        # ── Combined basket: SPY+QQQ ──
        print(f"\n  COMBINED SPY+QQQ:")
        for label_tag, run_fn, opt_fn, comp_fn, is_r in [
            ("A orig", run_original, None, None, False),
            ("B real", run_bb_rsi_realistic, realistic_option_pnl, compound_realistic, True),
        ]:
            basket_trades = []
            for ticker in ["SPY", "QQQ"]:
                d = fetch_bars(ticker, tf, DATE_START, DATE_END)
                if d.empty: continue
                d = filter_rth(d)
                if len(d) < cfg["bb_period"] + 20: continue
                t = run_fn(d, ticker, tf, bb_period=cfg["bb_period"], bb_std=cfg["bb_std"],
                           rsi_period=RSI_PERIOD, rsi_entry=cfg["rsi_entry"],
                           stop_pct=cfg["stop_pct"], is_daily=False, max_hold_days=MAX_HOLD_DAYS)
                basket_trades.extend(t)
            basket_trades.sort(key=lambda t: t.entry_time)

            if not basket_trades:
                continue

            stock_pnls = [t.pnl_dollars for t in basket_trades]
            ss = compute_stats(stock_pnls)

            if is_r:
                opt_pnls = [realistic_option_pnl(t, t.ticker) for t in basket_trades]
                # Compound with per-ticker params
                bal = float(ACCOUNT_SIZE)
                pk = bal; mdd = 0
                for t in basket_trades:
                    c2 = OPTION_BASE.get(t.ticker, OPTION_BASE["SPY"])
                    prem = c2["premium"] * 1.25
                    ct = max(1, int(bal * 0.10 / (prem * 100)))
                    if bal < prem * 100: break
                    base = realistic_option_pnl(t, t.ticker)
                    pnl3 = max(base * ct, -ct * prem * 100)
                    bal += pnl3
                    if bal > pk: pk = bal
                    d3 = (pk - bal) / pk * 100 if pk > 0 else 0
                    if d3 > mdd: mdd = d3
                    if bal <= 0: break
                comp_end = bal; comp_dd = mdd
            else:
                opt_pnls = []
                for t in basket_trades:
                    p2 = OPTION_BASE.get(t.ticker, OPTION_BASE["SPY"])
                    um = t.exit_price - t.entry_price
                    om = 0.50 * um
                    if t.entry_time and t.exit_time:
                        ed3 = t.entry_time
                        xd3 = t.exit_time
                        if hasattr(ed3, 'date'):
                            ed3 = ed3.date() if ed3.tzinfo is None else ed3.tz_convert("US/Eastern").date()
                        if hasattr(xd3, 'date'):
                            xd3 = xd3.date() if xd3.tzinfo is None else xd3.tz_convert("US/Eastern").date()
                        dh3 = max(1, int(np.busday_count(ed3, xd3)))
                    else:
                        dh3 = 1
                    net3 = om - p2["theta_1d"] * dh3 - p2["spread"]
                    opt_pnls.append(max(net3 * 100, -p2["premium"] * 100))
                # Simple compound
                bal = float(ACCOUNT_SIZE); pk = bal; mdd = 0
                for t in basket_trades:
                    p2 = OPTION_BASE.get(t.ticker, OPTION_BASE["SPY"])
                    ct = max(1, int(bal * 0.10 / (p2["premium"] * 100)))
                    if bal < p2["premium"] * 100: break
                    um = t.exit_price - t.entry_price
                    om = 0.50 * um
                    if t.entry_time and t.exit_time:
                        ed4 = t.entry_time; xd4 = t.exit_time
                        if hasattr(ed4, 'date'): ed4 = ed4.date() if ed4.tzinfo is None else ed4.tz_convert("US/Eastern").date()
                        if hasattr(xd4, 'date'): xd4 = xd4.date() if xd4.tzinfo is None else xd4.tz_convert("US/Eastern").date()
                        dh4 = max(1, int(np.busday_count(ed4, xd4)))
                    else: dh4 = 1
                    net4 = om - p2["theta_1d"] * dh4 - p2["spread"]
                    pnl4 = max(net4 * 100 * ct, -ct * p2["premium"] * 100)
                    bal += pnl4
                    if bal > pk: pk = bal
                    d4 = (pk - bal) / pk * 100 if pk > 0 else 0
                    if d4 > mdd: mdd = d4
                    if bal <= 0: break
                comp_end = bal; comp_dd = mdd

            os_ = compute_stats(opt_pnls)
            print(f"    {label_tag:<9} │ {ss['trades']:>5} trades  "
                  f"StockPF {ss['pf']:>5.2f}  WR {ss['wr']:>5.1f}%  "
                  f"OptPF {os_['pf']:>5.2f}  Opt$/t ${os_['per_trade']:>6,.0f}  "
                  f"OptDD ${os_['max_dd']:>6,.0f}  "
                  f"Comp ${comp_end:>10,.0f} ({comp_dd:.0f}% DD)")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
