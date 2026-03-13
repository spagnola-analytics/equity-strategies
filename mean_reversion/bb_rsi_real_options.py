"""
BB+RSI with REAL Option Prices from Polygon
=============================================
Step 1: Use original backtest engine to get signals + entry/exit dates
Step 2: For each trade, look up the real ATM call option from Polygon
Step 3: Buy at entry-day open, sell at exit-day close — real prices

Usage: python3 bb_rsi_real_options.py
"""

from __future__ import annotations

import os
import time as tm
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from dotenv import load_dotenv
load_dotenv()

from mean_reversion_intraday import (
    fetch_bars, filter_rth, run_bb_rsi_longs, compute_stats,
    BB_PERIOD, RSI_PERIOD, MAX_HOLD_DAYS, Trade,
)

ET = ZoneInfo("US/Eastern")
POLYGON_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "option_cache")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"
ACCOUNT_SIZE = 2500

_last_req = 0
REQ_INTERVAL = 0.25


def _polygon_get(url: str, params: dict) -> dict:
    global _last_req
    elapsed = tm.time() - _last_req
    if elapsed < REQ_INTERVAL:
        tm.sleep(REQ_INTERVAL - elapsed)
    for attempt in range(3):
        try:
            _last_req = tm.time()
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                tm.sleep(2 ** (attempt + 1))
                continue
            return resp.json()
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            if attempt < 2:
                tm.sleep(2 ** (attempt + 1))
            else:
                return {}
    return {}


def option_ticker(underlying: str, exp_date: str, strike: float) -> str:
    dt = datetime.strptime(exp_date, "%Y-%m-%d")
    strike_int = int(strike * 1000)
    return f"O:{underlying}{dt.strftime('%y%m%d')}C{strike_int:08d}"


def get_option_bars(opt_ticker: str, start: str, end: str) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = opt_ticker.replace(":", "_")
    cache_path = os.path.join(CACHE_DIR, f"{safe}_{start}_{end}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    url = f"{BASE_URL}/v2/aggs/ticker/{opt_ticker}/range/1/day/{start}/{end}"
    data = _polygon_get(url, {"apiKey": POLYGON_KEY, "limit": 50, "sort": "asc"})

    rows = []
    for b in data.get("results", []):
        rows.append({
            "date": pd.Timestamp(b["t"], unit="ms").normalize().strftime("%Y-%m-%d"),
            "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"],
            "volume": b.get("v", 0),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def find_atm_strike(price: float, underlying: str) -> float:
    if underlying in ("SPY", "QQQ", "IWM", "DIA"):
        return round(price)
    elif underlying in ("META", "NVDA", "AMZN"):
        return round(price / 5) * 5
    else:
        return round(price / 2.5) * 2.5


def next_bday(date_str: str) -> str:
    d = datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def find_friday_exp(entry_date: str, min_dte: int = 7) -> str:
    """Find Friday expiration at least min_dte days after entry."""
    dt = datetime.strptime(entry_date, "%Y-%m-%d") + timedelta(days=min_dte)
    days_to_fri = (4 - dt.weekday()) % 7
    if days_to_fri == 0 and dt.weekday() != 4:
        days_to_fri = 7
    return (dt + timedelta(days=days_to_fri)).strftime("%Y-%m-%d")


# ── Minute-level option bar cache ────────────────────────────────────────

MINUTE_CACHE_DIR = os.path.join(_REPO_ROOT, "data", "option_minute_cache")


def get_option_minute_bars(opt_ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch 1-minute option bars from Polygon with caching."""
    os.makedirs(MINUTE_CACHE_DIR, exist_ok=True)
    safe = opt_ticker.replace(":", "_")
    cache_path = os.path.join(MINUTE_CACHE_DIR, f"{safe}_{start}_{end}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    url = f"{BASE_URL}/v2/aggs/ticker/{opt_ticker}/range/1/minute/{start}/{end}"
    data = _polygon_get(url, {"apiKey": POLYGON_KEY, "limit": 50000, "sort": "asc"})

    rows = []
    for b in data.get("results", []):
        ts = pd.Timestamp(b["t"], unit="ms", tz="UTC").tz_convert(ET)
        rows.append({
            "time": ts,
            "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"],
            "volume": b.get("v", 0),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def find_fill_price(minute_bars: pd.DataFrame, target_time: pd.Timestamp,
                    max_delay_min: int = 15,
                    min_volume: int = 0) -> tuple[float, pd.Timestamp] | None:
    """Find fill price at or after target_time within max_delay_min.
    Returns (price, actual_fill_time) or None.
    Uses VWAP-like approach: average of open+close on the fill bar.
    """
    if minute_bars.empty:
        return None
    # Find bars at or after target, optionally with minimum volume
    later = minute_bars[minute_bars["time"] >= target_time]
    if min_volume > 0:
        later = later[later["volume"] >= min_volume]
    if later.empty:
        # Fall back to any bar
        later = minute_bars[minute_bars["time"] >= target_time]
        if later.empty:
            return None
    first = later.iloc[0]
    delay = (first["time"] - target_time).total_seconds() / 60
    if delay > max_delay_min:
        return None
    # Use midpoint of open and close for a realistic fill
    price = (first["open"] + first["close"]) / 2
    return price, first["time"]


def price_option_trade_minute(trade: Trade, target_dte: int = 10,
                              buy_delay_min: int = 0,
                              sell_mode: str = "signal") -> dict | None:
    """Look up real option prices at MINUTE level for a backtest trade.

    buy_delay_min: minutes to wait after signal before buying (0 = immediate)
    sell_mode:
      "signal" = sell at exit signal time
      "day_close" = sell at last bar on exit day (let profits run to close)
    """
    ticker = trade.ticker
    if trade.entry_time is None or trade.exit_time is None:
        return None

    entry_ts = trade.entry_time
    exit_ts = trade.exit_time

    # Ensure timezone-aware
    if entry_ts.tzinfo is None:
        entry_ts = entry_ts.tz_localize(ET)
    else:
        entry_ts = entry_ts.astimezone(ET)
    if exit_ts.tzinfo is None:
        exit_ts = exit_ts.tz_localize(ET)
    else:
        exit_ts = exit_ts.astimezone(ET)

    entry_date = entry_ts.strftime("%Y-%m-%d")
    exit_date = exit_ts.strftime("%Y-%m-%d")

    # Delay buy time
    buy_target = entry_ts + timedelta(minutes=buy_delay_min)

    # Find ATM strike and expiration
    atm = find_atm_strike(trade.entry_price, ticker)
    exp = find_friday_exp(entry_date, target_dte)

    # Try ATM and nearby strikes
    for strike_offset in [0, 1, -1, 2, -2, 3, -3]:
        strike = atm + strike_offset
        opt_tick = option_ticker(ticker, exp, strike)

        # Fetch minute bars covering entry through exit
        minute_bars = get_option_minute_bars(opt_tick, entry_date, exit_date)
        if minute_bars.empty:
            continue

        # Ensure time column is tz-aware
        if minute_bars["time"].dt.tz is None:
            minute_bars = minute_bars.copy()
            minute_bars["time"] = minute_bars["time"].dt.tz_localize(ET)

        # Find buy fill
        buy_result = find_fill_price(minute_bars, buy_target, max_delay_min=30)
        if buy_result is None:
            continue
        buy_price, buy_time = buy_result

        if buy_price <= 0.05 or buy_price > 15.0:
            continue

        # Find sell fill
        if sell_mode == "day_close":
            # Sell at last bar of exit day
            exit_day_bars = minute_bars[
                minute_bars["time"].dt.strftime("%Y-%m-%d") == exit_date
            ]
            if exit_day_bars.empty:
                sell_price = minute_bars.iloc[-1]["close"]
                sell_time = minute_bars.iloc[-1]["time"]
            else:
                last = exit_day_bars.iloc[-1]
                sell_price = last["close"]
                sell_time = last["time"]
        else:  # "signal"
            sell_result = find_fill_price(minute_bars, exit_ts, max_delay_min=15)
            if sell_result is None:
                sell_price = minute_bars.iloc[-1]["close"]
                sell_time = minute_bars.iloc[-1]["time"]
            else:
                sell_price, sell_time = sell_result

        if sell_price <= 0:
            sell_price = 0.01

        if buy_time >= sell_time:
            continue

        return {
            "opt_ticker": opt_tick,
            "strike": strike,
            "expiration": exp,
            "buy_time": buy_time,
            "sell_time": sell_time,
            "buy_price": buy_price,
            "sell_price": sell_price,
            "volume_buy": minute_bars[minute_bars["time"] == buy_time].iloc[0]["volume"],
        }

    return None


def price_option_trade(trade: Trade, target_dte: int = 10,
                       buy_at: str = "close", sell_at: str = "close") -> dict | None:
    """Look up real option prices for a backtest trade.

    buy_at/sell_at control fill assumption:
      "close" = same-day close (signal fires at bar close → fill near close)
      "next_open" = next business day open (conservative delay)
    """
    ticker = trade.ticker

    if trade.entry_time is None:
        return None

    entry_dt = trade.entry_time
    if hasattr(entry_dt, 'date'):
        if entry_dt.tzinfo:
            entry_date = entry_dt.astimezone(ET).strftime("%Y-%m-%d")
        else:
            entry_date = entry_dt.strftime("%Y-%m-%d")
    else:
        entry_date = str(entry_dt)[:10]

    exit_dt = trade.exit_time
    if hasattr(exit_dt, 'date'):
        if exit_dt.tzinfo:
            exit_date = exit_dt.astimezone(ET).strftime("%Y-%m-%d")
        else:
            exit_date = exit_dt.strftime("%Y-%m-%d")
    else:
        exit_date = str(exit_dt)[:10]

    # Determine actual buy/sell dates and price columns
    if buy_at == "next_open":
        buy_date = next_bday(entry_date)
        buy_col = "open"
    else:  # "close" — buy on signal day at close
        buy_date = entry_date
        buy_col = "close"

    if sell_at == "next_open":
        sell_target_date = next_bday(exit_date)
        sell_col = "open"
    else:  # "close" — sell on exit day at close
        sell_target_date = exit_date
        sell_col = "close"

    # If sell before buy, push sell to buy date
    if sell_target_date < buy_date:
        sell_target_date = buy_date

    # Find ATM strike and expiration
    atm = find_atm_strike(trade.entry_price, ticker)
    exp = find_friday_exp(buy_date, target_dte)

    # Fetch from signal date to cover both entry modes
    fetch_start = min(entry_date, buy_date)

    # Try ATM and nearby strikes
    for strike_offset in [0, 1, -1, 2, -2, 3, -3]:
        strike = atm + strike_offset
        opt_tick = option_ticker(ticker, exp, strike)

        bars = get_option_bars(opt_tick, fetch_start, exp)
        if bars.empty:
            continue

        # Find buy day
        buy_rows = bars[bars["date"] == buy_date]
        if buy_rows.empty:
            later = bars[bars["date"] >= buy_date]
            if later.empty:
                continue
            buy_rows = later.iloc[[0]]
            buy_date_actual = buy_rows.iloc[0]["date"]
        else:
            buy_date_actual = buy_date

        buy_price = buy_rows.iloc[0][buy_col]
        if buy_price <= 0.05 or buy_price > 15.0:
            continue

        # Find sell day
        sell_rows = bars[bars["date"] == sell_target_date]
        if sell_rows.empty:
            later = bars[bars["date"] >= sell_target_date]
            if later.empty:
                sell_rows = bars.iloc[[-1]]
            else:
                sell_rows = later.iloc[[0]]

        sell_price = sell_rows.iloc[0][sell_col]
        if sell_price <= 0:
            sell_price = 0.01

        # Same-day same-col guard: if buy and sell are same row/col, use close for sell
        if (buy_date_actual == sell_rows.iloc[0]["date"]
                and buy_col == sell_col == "open"):
            sell_price = sell_rows.iloc[0]["close"]

        return {
            "opt_ticker": opt_tick,
            "strike": strike,
            "expiration": exp,
            "buy_date": buy_date_actual,
            "sell_date": sell_rows.iloc[0]["date"],
            "buy_price": buy_price,
            "sell_price": sell_price,
            "volume_buy": buy_rows.iloc[0]["volume"],
        }

    return None  # no option data found


def _compute_scenario_stats(real_trades: list) -> tuple[dict, float, float, dict]:
    """Compute stats, compounding, and exit reasons from a list of priced trades."""
    pnls = [t["pnl_dollars"] for t in real_trades]
    s = compute_stats(pnls)

    balance = float(ACCOUNT_SIZE)
    peak = balance
    max_dd_pct = 0
    for t in real_trades:
        max_spend = min(balance * 0.10, 500)
        contracts = max(1, int(max_spend / (t["buy_price"] * 100)))
        if balance < t["buy_price"] * 100:
            break
        pnl = (t["sell_price"] - t["buy_price"]) * 100 * contracts
        pnl = max(pnl, -contracts * t["buy_price"] * 100)
        balance += pnl
        if balance > peak: peak = balance
        dd = (peak - balance) / peak * 100 if peak > 0 else 0
        if dd > max_dd_pct: max_dd_pct = dd

    reasons = {}
    for t in real_trades:
        r = t["exit_reason"]
        if r not in reasons: reasons[r] = []
        reasons[r].append(t["pnl_dollars"])

    return s, balance, max_dd_pct, reasons


def run_scenario_daily(all_stock_trades: list, buy_at: str, sell_at: str,
                       label: str) -> dict | None:
    """Price trades using DAILY option bars."""
    real_trades = []
    no_data = 0
    for trade in all_stock_trades:
        result = price_option_trade(trade, target_dte=10, buy_at=buy_at, sell_at=sell_at)
        if result is None:
            no_data += 1
            continue

        contracts = max(1, int(500 / (result["buy_price"] * 100)))
        pnl = (result["sell_price"] - result["buy_price"]) * 100 * contracts
        pnl = max(pnl, -contracts * result["buy_price"] * 100)

        real_trades.append({
            "ticker": trade.ticker,
            "signal_date": trade.entry_time,
            "exit_reason": trade.exit_reason,
            "underlying_entry": trade.entry_price,
            "underlying_exit": trade.exit_price,
            "underlying_pct": trade.pnl_pct,
            **result,
            "contracts": contracts,
            "pnl_dollars": pnl,
            "pnl_pct_opt": (result["sell_price"] / result["buy_price"] - 1) * 100,
            "cost": contracts * result["buy_price"] * 100,
        })

    if not real_trades:
        return None
    s, comp_end, comp_dd, reasons = _compute_scenario_stats(real_trades)
    return {"label": label, "trades": real_trades, "stats": s,
            "comp_end": comp_end, "comp_dd": comp_dd,
            "reasons": reasons, "no_data": no_data}


def run_scenario_minute(all_stock_trades: list, label: str,
                        buy_delay_min: int = 0,
                        sell_mode: str = "signal",
                        verbose: bool = False) -> dict | None:
    """Price trades using MINUTE-level option bars — most realistic."""
    real_trades = []
    no_data = 0
    for i, trade in enumerate(all_stock_trades):
        result = price_option_trade_minute(trade, target_dte=10,
                                            buy_delay_min=buy_delay_min,
                                            sell_mode=sell_mode)
        if result is None:
            no_data += 1
            continue

        contracts = max(1, int(500 / (result["buy_price"] * 100)))
        pnl = (result["sell_price"] - result["buy_price"]) * 100 * contracts
        pnl = max(pnl, -contracts * result["buy_price"] * 100)

        real_trades.append({
            "ticker": trade.ticker,
            "signal_date": trade.entry_time,
            "exit_reason": trade.exit_reason,
            "underlying_entry": trade.entry_price,
            "underlying_exit": trade.exit_price,
            "underlying_pct": trade.pnl_pct,
            **result,
            "contracts": contracts,
            "pnl_dollars": pnl,
            "pnl_pct_opt": (result["sell_price"] / result["buy_price"] - 1) * 100,
            "cost": contracts * result["buy_price"] * 100,
        })

        if (i + 1) % 25 == 0:
            print(f"    {i+1}/{len(all_stock_trades)} processed ({no_data} no data)...")

    if not real_trades:
        return None

    if verbose:
        print(f"\n  {'#':>3} {'Tkr':<4} {'Buy Time':<20} {'Sell Time':<20} "
              f"{'K':>5} {'OptBuy':>7} {'OptSell':>7} {'Exit':>7} "
              f"{'Und%':>6} {'Opt%':>7} {'P&L$':>8}")
        print(f"  {'-'*115}")

        for i, t in enumerate(real_trades, 1):
            bt = t["buy_time"].strftime("%m/%d %H:%M") if hasattr(t["buy_time"], 'strftime') else str(t["buy_time"])
            st = t["sell_time"].strftime("%m/%d %H:%M") if hasattr(t["sell_time"], 'strftime') else str(t["sell_time"])
            print(f"  {i:>3} {t['ticker']:<4} {bt:<20} {st:<20} "
                  f"${t['strike']:>4.0f} "
                  f"${t['buy_price']:>6.2f} ${t['sell_price']:>6.2f} "
                  f"{t['exit_reason']:>7} {t['underlying_pct']:>+5.2f}% "
                  f"{t['pnl_pct_opt']:>+6.1f}% ${t['pnl_dollars']:>+7,.0f}")

    s, comp_end, comp_dd, reasons = _compute_scenario_stats(real_trades)
    return {"label": label, "trades": real_trades, "stats": s,
            "comp_end": comp_end, "comp_dd": comp_dd,
            "reasons": reasons, "no_data": no_data}


def main():
    print("BB+RSI with REAL Option Prices from Polygon")
    print(f"Period: {DATE_START} to {DATE_END} | Account: ${ACCOUNT_SIZE:,}")
    print("Testing multiple fill scenarios with ~10 DTE ATM calls")
    print("=" * 140)

    TICKERS = ["SPY", "QQQ"]
    CONFIGS = {
        "1h_default": {"tf": 60, "bb_period": 20, "bb_std": 2.0, "rsi_entry": 30, "stop_pct": 0.05},
        "15m_wide":   {"tf": 15, "bb_period": 50, "bb_std": 2.5, "rsi_entry": 35, "stop_pct": 0.03},
    }

    DAILY_SCENARIOS = [
        ("next_open", "close",     "A: Buy next-day open → Sell exit-day close (daily)"),
        ("close",     "close",     "B: Buy signal-day close → Sell exit-day close (daily)"),
    ]

    for config_name, cfg in CONFIGS.items():
        tf = cfg["tf"]
        tf_label = f"{tf}m" if tf < 60 else f"{tf//60}h"

        print(f"\n\n{'='*140}")
        print(f"  {config_name} ({tf_label}, BB({cfg['bb_period']},{cfg['bb_std']}), "
              f"RSI<{cfg['rsi_entry']}, stop={cfg['stop_pct']})")
        print(f"{'='*140}")

        # Step 1: Get all signals from original engine
        all_stock_trades = []
        for ticker in TICKERS:
            df = fetch_bars(ticker, tf, DATE_START, DATE_END)
            if df.empty:
                continue
            df = filter_rth(df)
            trades = run_bb_rsi_longs(
                df, ticker, tf,
                bb_period=cfg["bb_period"], bb_std=cfg["bb_std"],
                rsi_period=RSI_PERIOD, rsi_entry=cfg["rsi_entry"],
                stop_pct=cfg["stop_pct"], is_daily=False,
                max_hold_days=MAX_HOLD_DAYS,
            )
            all_stock_trades.extend(trades)
            print(f"  {ticker}: {len(trades)} stock signals")

        all_stock_trades.sort(key=lambda t: t.entry_time)
        print(f"  Total signals: {len(all_stock_trades)}")

        # Step 2: Run daily-bar scenarios
        results = []
        for buy_at, sell_at, label in DAILY_SCENARIOS:
            print(f"\n  Running: {label}...")
            res = run_scenario_daily(all_stock_trades, buy_at=buy_at,
                                     sell_at=sell_at, label=label)
            if res:
                results.append(res)

        # Step 3: Run MINUTE-LEVEL scenarios
        MINUTE_SCENARIOS = [
            (0,  "signal",    "C: MINUTE buy@signal, sell@signal"),
            (0,  "day_close", "D: MINUTE buy@signal, sell@day_close"),
            (15, "signal",    "E: MINUTE buy@signal+15m, sell@signal"),
            (15, "day_close", "F: MINUTE buy@signal+15m, sell@day_close"),
        ]

        best_minute = None
        for buy_delay, sell_mode, label in MINUTE_SCENARIOS:
            print(f"\n  Running: {label}...")
            res = run_scenario_minute(all_stock_trades, label=label,
                                       buy_delay_min=buy_delay,
                                       sell_mode=sell_mode,
                                       verbose=(sell_mode == "day_close" and buy_delay == 15))
            if res:
                results.append(res)
                if best_minute is None or res["stats"]["pf"] > best_minute["stats"]["pf"]:
                    best_minute = res

        # Step 4: Comparison table
        print(f"\n\n  {'='*130}")
        print(f"  FILL SCENARIO COMPARISON — {config_name}")
        print(f"  {'='*130}")
        print(f"  {'Scenario':<58} {'N':>4} {'WR':>6} {'PF':>6} {'$/trade':>8} "
              f"{'AvgWin':>7} {'AvgLoss':>8} {'MaxDD$':>8} {'Comp$':>10} {'CompDD':>6}")
        print(f"  {'-'*125}")

        for res in results:
            s = res["stats"]
            marker = ""
            if best_minute and res["label"] == best_minute["label"]:
                marker = "  <<<< BEST MINUTE"
            print(f"  {res['label']:<58} {s['trades']:>4} {s['wr']:>5.1f}% "
                  f"{s['pf']:>6.2f} ${s['per_trade']:>7,.0f} "
                  f"${s['avg_win']:>6,.0f} ${s['avg_loss']:>7,.0f} "
                  f"${s['max_dd']:>7,.0f} ${res['comp_end']:>9,.0f} "
                  f"{res['comp_dd']:>5.1f}%{marker}")

        # Print best minute scenario's exit reason breakdown
        if best_minute:
            print(f"\n  BEST MINUTE: {best_minute['label']}")
            print(f"  BY EXIT REASON:")
            for r, pl in best_minute["reasons"].items():
                a = np.array(pl)
                print(f"    {r:>8}: n={len(a)}, avg ${a.mean():+,.0f}, "
                      f"WR {100*np.sum(a>0)/len(a):.0f}%, total ${a.sum():+,.0f}")
            print(f"  Missing data: {best_minute['no_data']} / {len(all_stock_trades)} trades")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
