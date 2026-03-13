"""
BB+RSI Mean Reversion — Multi-Timeframe Intraday Backtest
==========================================================
Tests the BB(20,2)+RSI(14) longs-only mean reversion strategy
on intraday timeframes (5m, 15m, 1h) and compares to the daily baseline.

For intraday (NO forced EOD close):
  - Entry: price touches lower BB + RSI(14) < 30
  - Exit: price reaches middle band (SMA 20) OR stop hit OR 5-day timeout
  - Stop: -2% from entry (intraday)
  - Max hold: 5 trading days (can hold overnight)
  - Session: 9:30-16:00 ET bars only (but positions carry across days)

Uses Polygon API for intraday bars, 2 years of data.
Tickers: top performers from daily test + broad liquid names.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, time
from typing import Optional
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

ET = ZoneInfo("US/Eastern")

DATE_START = "2024-01-01"
DATE_END = "2026-02-22"

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "outputs", "intraday")
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "polygon_cache")

# Small subset for quick testing (6 liquid mega-caps)
TICKERS = [
    "AMZN", "NVDA", "AAPL", "META", "MSFT", "GOOGL",
]

# Strategy parameters
POSITION_SIZE = 10_000
COMMISSION_PER_SHARE = 0.005

# BB+RSI parameters (same as daily winner, will also sweep)
BB_PERIOD = 20
BB_STD = 2.0
RSI_PERIOD = 14
RSI_ENTRY = 30      # buy when RSI < this AND price <= lower BB
STOP_PCT = 0.02     # 2% stop for intraday (tighter than daily 5%)
MAX_HOLD_DAYS = 5   # max hold in trading days for intraday (no forced EOD)

# RTH session
RTH_START = time(9, 30)
RTH_END = time(16, 0)


# ─── Data ─────────────────────────────────────────────────────────────────────

def _polygon_get(url: str, params: dict, max_retries: int = 3) -> dict:
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=60)
            return resp.json()
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    Retry {attempt+1}/{max_retries} ({wait}s)...")
                import time as tm
                tm.sleep(wait)
            else:
                raise


def fetch_bars(ticker: str, tf_minutes: int, start: str, end: str) -> pd.DataFrame:
    """Fetch intraday bars from Polygon with caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    tf_label = f"{tf_minutes}m" if tf_minutes < 60 else f"{tf_minutes//60}h"
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_{tf_label}_{start}_{end}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    all_rows = []
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    # Chunk size: 5 days for 5m, 7 for 15m/1h
    chunk_days = 5 if tf_minutes <= 5 else 7

    while current < end_dt:
        chunk_end = min(current + timedelta(days=chunk_days), end_dt)
        url = (f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/{tf_minutes}/minute/"
               f"{current.strftime('%Y-%m-%d')}/{chunk_end.strftime('%Y-%m-%d')}")
        data = _polygon_get(url, {
            "apiKey": POLYGON_API_KEY, "adjusted": "true",
            "sort": "asc", "limit": 50000,
        })

        if data.get("results"):
            for b in data["results"]:
                ts = pd.Timestamp(b["t"], unit="ms", tz="US/Eastern")
                all_rows.append({
                    "timestamp": ts,
                    "open": b["o"],
                    "high": b["h"],
                    "low": b["l"],
                    "close": b["c"],
                    "volume": b.get("v", 0),
                })

        current = chunk_end + timedelta(days=1)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df.to_parquet(cache_path, index=False)
    return df


def fetch_daily_bars(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily bars from Polygon with caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_daily_{start}_{end}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    url = (f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}")
    data = _polygon_get(url, {
        "apiKey": POLYGON_API_KEY, "adjusted": "true",
        "sort": "asc", "limit": 50000,
    })

    rows = []
    if data.get("results"):
        for b in data["results"]:
            ts = pd.Timestamp(b["t"], unit="ms").normalize()
            rows.append({
                "timestamp": ts,
                "open": b["o"], "high": b["h"],
                "low": b["l"], "close": b["c"],
                "volume": b.get("v", 0),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
        df.to_parquet(cache_path, index=False)
    return df


def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to RTH session only (9:30-16:00 ET)."""
    if df.empty:
        return df
    ts = df["timestamp"]
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("US/Eastern")
    else:
        ts = ts.dt.tz_convert("US/Eastern")
    t = ts.dt.time
    mask = (t >= RTH_START) & (t < RTH_END)
    return df[mask].reset_index(drop=True)


# ─── Indicators ───────────────────────────────────────────────────────────────

def compute_rsi(prices: pd.Series, period: int) -> pd.Series:
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_bollinger(prices: pd.Series, period: int = 20, num_std: float = 2.0):
    sma = prices.rolling(period).mean()
    std = prices.rolling(period).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return sma, upper, lower


# ─── Strategy ─────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp] = None
    ticker: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    pnl_dollars: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""
    holding_bars: int = 0


def run_bb_rsi_longs(
    df: pd.DataFrame,
    ticker: str,
    tf_minutes: int,
    bb_period: int = BB_PERIOD,
    bb_std: float = BB_STD,
    rsi_period: int = RSI_PERIOD,
    rsi_entry: int = RSI_ENTRY,
    stop_pct: float = STOP_PCT,
    is_daily: bool = False,
    max_hold_days: int = MAX_HOLD_DAYS,
) -> list[Trade]:
    """Run BB+RSI longs-only mean reversion.

    For intraday: exit at SMA, stop, or timeout (multi-day hold allowed).
    For daily: exit at SMA, stop, or timeout (20 days).
    NO forced EOD close — positions carry across sessions.
    """
    if len(df) < bb_period + 10:
        return []

    close = df["close"]
    sma, upper, lower = compute_bollinger(close, bb_period, bb_std)
    rsi = compute_rsi(close, rsi_period)

    trades = []
    position = False
    entry_price = 0.0
    entry_time = None
    entry_idx = 0

    for i in range(bb_period + rsi_period, len(df)):
        price = close.iloc[i]
        ts = df["timestamp"].iloc[i]
        r = rsi.iloc[i]
        mid = sma.iloc[i]
        lo = lower.iloc[i]

        if np.isnan(r) or np.isnan(mid) or np.isnan(lo):
            continue

        if not position:
            # Entry: price at/below lower BB + RSI confirms oversold
            if price <= lo and r < rsi_entry:
                position = True
                entry_price = price
                entry_time = ts
                entry_idx = i

        else:
            exit_reason = None
            exit_price = price

            # Exit at middle band (mean reversion target)
            if price >= mid:
                exit_reason = "mean"

            # Stop loss
            pct_move = (price - entry_price) / entry_price
            if pct_move <= -stop_pct:
                exit_reason = "stop"

            # Timeout: calendar days for daily, trading days for intraday
            if is_daily:
                if (ts - entry_time).days >= 20:
                    exit_reason = "timeout"
            else:
                # Count unique trading days since entry
                entry_date = entry_time.date() if entry_time.tzinfo is None else entry_time.astimezone(ET).date()
                bar_date = ts.date() if ts.tzinfo is None else ts.astimezone(ET).date()
                # Approximate trading days by counting business days
                if bar_date > entry_date:
                    bdays = np.busday_count(entry_date, bar_date)
                    if bdays >= max_hold_days:
                        exit_reason = "timeout"

            if exit_reason:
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

    return trades


# ─── Reporting ────────────────────────────────────────────────────────────────

def compute_stats(pnls: list[float]) -> dict:
    if not pnls:
        return {"trades": 0}
    arr = np.array(pnls)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    equity = np.cumsum(arr)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    max_dd = abs(np.min(dd)) if len(dd) > 0 else 0
    gw = wins.sum() if len(wins) > 0 else 0
    gl = abs(losses.sum()) if len(losses) > 0 else 0
    return {
        "trades": len(pnls),
        "wins": len(wins),
        "wr": 100 * len(wins) / len(pnls),
        "total_pnl": arr.sum(),
        "pf": gw / gl if gl > 0 else 999,
        "max_dd": max_dd,
        "pnl_dd": arr.sum() / max_dd if max_dd > 0 else 999,
        "per_trade": arr.mean(),
        "avg_win": wins.mean() if len(wins) > 0 else 0,
        "avg_loss": losses.mean() if len(losses) > 0 else 0,
    }


def print_tf_results(tf_label: str, all_trades: list[Trade]):
    if not all_trades:
        print(f"\n  {tf_label}: no trades")
        return

    pnls = [t.pnl_dollars for t in all_trades]
    s = compute_stats(pnls)

    print(f"\n{'='*90}")
    print(f"BB+RSI(14) LONGS ONLY — {tf_label}")
    print(f"{'='*90}")
    print(f"  Trades:     {s['trades']}")
    print(f"  Win Rate:   {s['wr']:.1f}%")
    print(f"  Total P&L:  ${s['total_pnl']:,.2f}")
    print(f"  Profit Fac: {s['pf']:.2f}")
    print(f"  Max DD:     ${s['max_dd']:,.2f}")
    print(f"  P&L/DD:     {s['pnl_dd']:.1f}")
    print(f"  $/trade:    ${s['per_trade']:,.2f}")
    print(f"  Avg Win:    ${s['avg_win']:,.2f}")
    print(f"  Avg Loss:   ${s['avg_loss']:,.2f}")
    print(f"  Avg Hold:   {np.mean([t.holding_bars for t in all_trades]):.1f} bars")

    # Exit reasons
    print(f"\n  Exit reasons:")
    for reason in ["mean", "stop", "eod", "timeout"]:
        subset = [t for t in all_trades if t.exit_reason == reason]
        if subset:
            pnl_sub = sum(t.pnl_dollars for t in subset)
            wr_sub = 100 * sum(1 for t in subset if t.pnl_dollars > 0) / len(subset)
            print(f"    {reason}: {len(subset)} ({100*len(subset)/len(all_trades):.1f}%) "
                  f"WR={wr_sub:.0f}% P&L=${pnl_sub:,.0f}")

    # Per ticker
    print(f"\n  {'Ticker':>8}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'$/trade':>8}")
    print(f"  {'-'*50}")
    ticker_groups = {}
    for t in all_trades:
        ticker_groups.setdefault(t.ticker, []).append(t)
    for ticker in sorted(ticker_groups, key=lambda t: -sum(x.pnl_dollars for x in ticker_groups[t])):
        tt = ticker_groups[ticker]
        tw = sum(1 for t in tt if t.pnl_dollars > 0)
        tp = sum(t.pnl_dollars for t in tt)
        print(f"  {ticker:>8}  {len(tt):>7}  {100*tw/len(tt):>5.1f}%  "
              f"${tp:>9,.0f}  ${tp/len(tt):>7,.0f}")

    # Year breakdown
    print(f"\n  {'Year':>6}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'PF':>6}")
    print(f"  {'-'*45}")
    for year in sorted({t.entry_time.year for t in all_trades}):
        yt = [t for t in all_trades if t.entry_time.year == year]
        yw = sum(1 for t in yt if t.pnl_dollars > 0)
        yp = [t.pnl_dollars for t in yt]
        ygw = sum(p for p in yp if p > 0)
        ygl = abs(sum(p for p in yp if p <= 0))
        ypf = ygw / ygl if ygl > 0 else 999
        print(f"  {year:>6}  {len(yt):>7}  {100*yw/len(yt):>5.1f}%  "
              f"${sum(yp):>9,.0f}  {ypf:>5.2f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not POLYGON_API_KEY:
        print("ERROR: POLYGON_API_KEY not set in .env")
        sys.exit(1)

    print(f"BB+RSI Mean Reversion — Multi-TF | {len(TICKERS)} tickers | {DATE_START} → {DATE_END}")
    print(f"Position: ${POSITION_SIZE:,}/trade | Longs only")

    timeframes = [
        (5,   "5m",  False),
        (15,  "15m", False),
        (60,  "1h",  False),
    ]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results = {}  # tf_label -> list[Trade]

    # Fetch and run each timeframe
    for tf_minutes, tf_label, is_daily in timeframes:
        print(f"\n{'#'*80}")
        print(f"  TIMEFRAME: {tf_label}")
        print(f"{'#'*80}")

        tf_trades = []
        for i, ticker in enumerate(TICKERS):
            print(f"  [{i+1}/{len(TICKERS)}] {ticker}...", end=" ", flush=True)

            df = fetch_bars(ticker, tf_minutes, DATE_START, DATE_END)
            if df.empty:
                print("no data")
                continue

            # Filter to RTH
            df = filter_rth(df)
            if df.empty or len(df) < BB_PERIOD + RSI_PERIOD + 20:
                print(f"{len(df)} bars (too few)")
                continue

            print(f"{len(df)} RTH bars", end=" ", flush=True)

            trades = run_bb_rsi_longs(
                df, ticker, tf_minutes,
                stop_pct=STOP_PCT,
                is_daily=False,
            )
            print(f"→ {len(trades)} trades")
            tf_trades.extend(trades)

        all_results[tf_label] = tf_trades

    # Also run daily for comparison (reuse cached data from mean_reversion_backtest)
    print(f"\n{'#'*80}")
    print(f"  TIMEFRAME: daily")
    print(f"{'#'*80}")
    daily_trades = []
    for i, ticker in enumerate(TICKERS):
        print(f"  [{i+1}/{len(TICKERS)}] {ticker}...", end=" ", flush=True)
        df = fetch_daily_bars(ticker, DATE_START, DATE_END)
        if df.empty:
            print("no data")
            continue
        print(f"{len(df)} bars", end=" ", flush=True)
        trades = run_bb_rsi_longs(
            df, ticker, 0,
            stop_pct=0.05,  # 5% for daily (wider)
            is_daily=True,
        )
        print(f"→ {len(trades)} trades")
        daily_trades.extend(trades)
    all_results["daily"] = daily_trades

    # Print results for each TF
    for tf_label in ["5m", "15m", "1h", "daily"]:
        trades = all_results.get(tf_label, [])
        print_tf_results(tf_label, trades)

    # Summary comparison
    print(f"\n{'='*95}")
    print(f"TIMEFRAME COMPARISON — BB(20,2) + RSI(14) < 30 | Longs Only")
    print(f"{'='*95}")
    print(f"{'TF':>6}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'PF':>6}  "
          f"{'MaxDD':>9}  {'P&L/DD':>7}  {'$/trade':>8}  {'AvgHold':>8}")
    print(f"{'-'*80}")

    for tf_label in ["5m", "15m", "1h", "daily"]:
        trades = all_results.get(tf_label, [])
        if not trades:
            print(f"{tf_label:>6}  no trades")
            continue
        pnls = [t.pnl_dollars for t in trades]
        s = compute_stats(pnls)
        avg_hold = np.mean([t.holding_bars for t in trades])
        print(f"{tf_label:>6}  {s['trades']:>7}  {s['wr']:>5.1f}%  "
              f"${s['total_pnl']:>9,.0f}  {s['pf']:>5.2f}  "
              f"${s['max_dd']:>8,.0f}  {s['pnl_dd']:>7.1f}  "
              f"${s['per_trade']:>7,.0f}  {avg_hold:>7.1f}b")

    # Equity curve chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("BB+RSI(14) Longs Only — Multi-Timeframe Comparison", fontsize=14)

    for ax, tf_label in zip(axes.flat, ["5m", "15m", "1h", "daily"]):
        trades = all_results.get(tf_label, [])
        if not trades:
            ax.set_title(f"{tf_label} — no trades")
            continue
        pnls = [t.pnl_dollars for t in trades]
        times = [t.exit_time for t in trades]
        equity = np.cumsum(pnls)
        s = compute_stats(pnls)

        ax.plot(times, equity, linewidth=1.2, color="#089981")
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{tf_label}: {s['trades']}t, WR={s['wr']:.0f}%, "
                     f"PF={s['pf']:.2f}, ${s['total_pnl']:,.0f}")
        ax.set_ylabel("$ P&L")
        ax.grid(True, alpha=0.25)
        ax.tick_params(axis='x', rotation=30, labelsize=7)

    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "multi_tf_equity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Charts saved to {path}")

    # Save trade CSVs
    for tf_label, trades in all_results.items():
        if not trades:
            continue
        rows = [{
            "entry_time": t.entry_time, "exit_time": t.exit_time,
            "ticker": t.ticker, "entry": t.entry_price,
            "exit": t.exit_price, "pnl": t.pnl_dollars,
            "pnl_pct": t.pnl_pct, "exit_reason": t.exit_reason,
            "hold_bars": t.holding_bars,
        } for t in trades]
        pd.DataFrame(rows).to_csv(
            os.path.join(OUTPUT_DIR, f"trades_{tf_label}.csv"), index=False)

    print(f"  All outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
