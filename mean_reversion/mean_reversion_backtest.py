"""
Mean Reversion Strategy Backtest
=================================
Tests multiple mean reversion approaches on daily equity data via Polygon:

A) Pairs Mean Reversion (cointegration-based)
   - Find cointegrated stock pairs
   - Trade z-score of the spread: enter at ±2σ, exit at 0, stop at ±4σ
   - Dollar-neutral: long one, short the other

B) Single-Stock RSI Mean Reversion
   - RSI(2) < 10 → buy, RSI(2) > 90 → sell
   - Exit when RSI crosses 50
   - Hard stop at -3%

C) Bollinger Band Mean Reversion
   - Price touches lower band + RSI(14) < 30 → buy
   - Price touches upper band + RSI(14) > 70 → sell
   - Exit at middle band (SMA 20)
   - Hard stop at -5%

Uses daily bars, 3 years of data (2023-01-01 to 2026-02-22).
Position sizing: $10K per trade.
Commission: $0.005/share.
"""

# =============================================================================
# WARNING: PAIRS RESULTS ARE IN-SAMPLE AND FOR RESEARCH ONLY
# =============================================================================
# The pairs leg in this file is NOT a production-grade walk-forward backtest.
#
# Specifically:
# - Cointegrated pairs are selected using the FULL backtest date range.
# - Hedge ratios are also fit using the FULL backtest date range.
# - Trading is then simulated on that same range.
#
# This is forward-looking calibration (in-sample leakage) for the pairs model.
# It can materially overstate performance and should not be used as evidence of
# deployable live edge without a proper train/test or walk-forward procedure.
#
# Daily RSI and BB+RSI sections are less affected by this specific issue, but
# all strategies here still use simplified bar-close execution assumptions.
# =============================================================================

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from statsmodels.tsa.stattools import coint, adfuller

load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

DATE_START = "2023-01-01"
DATE_END = "2026-02-22"

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "outputs", "daily")
CACHE_DIR = os.path.join(_REPO_ROOT, "data", "polygon_cache")

# Universe: liquid, related pairs + individual names
# Pairs grouped by sector for cointegration testing
PAIR_UNIVERSE = {
    "tech":     ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "AMD", "INTC", "CRM", "ADBE", "ORCL"],
    "finance":  ["JPM", "BAC", "GS", "MS", "WFC", "C"],
    "energy":   ["XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
    "consumer": ["AMZN", "COST", "WMT", "TGT", "HD", "LOW"],
    "health":   ["JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY"],
}

ALL_TICKERS = sorted(set(t for group in PAIR_UNIVERSE.values() for t in group))

# Strategy parameters
POSITION_SIZE = 10_000  # $ per side
COMMISSION_PER_SHARE = 0.005

# Pairs parameters
ZSCORE_ENTRY = 2.0
ZSCORE_EXIT = 0.0      # mean
ZSCORE_STOP = 4.0
LOOKBACK_DAYS = 60      # rolling window for z-score
COINT_PVALUE = 0.05     # cointegration significance threshold

# RSI parameters
RSI_PERIOD_FAST = 2
RSI_ENTRY_LOW = 10
RSI_ENTRY_HIGH = 90
RSI_EXIT = 50
RSI_STOP_PCT = 0.03     # 3%

# Bollinger parameters
BB_PERIOD = 20
BB_STD = 2.0
BB_RSI_PERIOD = 14
BB_RSI_LOW = 30
BB_RSI_HIGH = 70
BB_STOP_PCT = 0.05      # 5%


# ─── Data Fetching ────────────────────────────────────────────────────────────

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


def fetch_daily_bars(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch daily bars from Polygon with caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_daily_{start}_{end}.parquet")
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    url = (f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/day/"
           f"{start}/{end}")
    data = _polygon_get(url, {
        "apiKey": POLYGON_API_KEY, "adjusted": "true",
        "sort": "asc", "limit": 50000,
    })

    rows = []
    if data.get("results"):
        for b in data["results"]:
            ts = pd.Timestamp(b["t"], unit="ms").normalize()
            rows.append({
                "date": ts,
                "open": b["o"],
                "high": b["h"],
                "low": b["l"],
                "close": b["c"],
                "volume": b.get("v", 0),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
        df.to_parquet(cache_path, index=False)
    return df


def load_all_data(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Fetch daily data for all tickers."""
    data = {}
    for i, ticker in enumerate(tickers):
        print(f"  [{i+1}/{len(tickers)}] {ticker}...", end=" ")
        df = fetch_daily_bars(ticker, DATE_START, DATE_END)
        if df.empty:
            print("no data")
            continue
        print(f"{len(df)} bars")
        data[ticker] = df
    return data


def build_close_matrix(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build aligned close price matrix."""
    frames = {}
    for ticker, df in data.items():
        s = df.set_index("date")["close"]
        s.name = ticker
        frames[ticker] = s
    matrix = pd.DataFrame(frames).dropna()
    return matrix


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


# ─── Strategy A: Pairs Mean Reversion ─────────────────────────────────────────

@dataclass
class PairTrade:
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp] = None
    pair: str = ""
    long_ticker: str = ""
    short_ticker: str = ""
    entry_zscore: float = 0.0
    exit_zscore: float = 0.0
    entry_spread: float = 0.0
    exit_spread: float = 0.0
    pnl_dollars: float = 0.0
    exit_reason: str = ""
    holding_days: int = 0


def find_cointegrated_pairs(close_matrix: pd.DataFrame,
                            sector_groups: dict[str, list[str]]) -> list[tuple[str, str, float, float]]:
    """Find cointegrated pairs within each sector group."""
    pairs = []
    for sector, tickers in sector_groups.items():
        available = [t for t in tickers if t in close_matrix.columns]
        if len(available) < 2:
            continue
        for i in range(len(available)):
            for j in range(i + 1, len(available)):
                t1, t2 = available[i], available[j]
                s1 = close_matrix[t1].values
                s2 = close_matrix[t2].values
                try:
                    score, pvalue, _ = coint(s1, s2)
                    if pvalue < COINT_PVALUE:
                        # Compute hedge ratio via OLS
                        hedge = np.polyfit(s2, s1, 1)[0]
                        pairs.append((t1, t2, pvalue, hedge))
                except Exception:
                    continue
    pairs.sort(key=lambda x: x[2])
    return pairs


def run_pairs_strategy(close_matrix: pd.DataFrame,
                       pairs: list[tuple[str, str, float, float]]) -> list[PairTrade]:
    """Run pairs mean reversion on all cointegrated pairs."""
    all_trades = []

    for t1, t2, pval, hedge_ratio in pairs:
        s1 = close_matrix[t1]
        s2 = close_matrix[t2]

        # Compute spread: s1 - hedge * s2
        spread = s1 - hedge_ratio * s2

        # Rolling z-score
        spread_mean = spread.rolling(LOOKBACK_DAYS).mean()
        spread_std = spread.rolling(LOOKBACK_DAYS).std()
        zscore = (spread - spread_mean) / spread_std.replace(0, np.nan)

        dates = close_matrix.index
        position = 0  # +1 = long spread, -1 = short spread
        entry_date = None
        entry_z = 0.0
        entry_spread_val = 0.0
        entry_prices = (0.0, 0.0)

        for k in range(LOOKBACK_DAYS, len(dates)):
            z = zscore.iloc[k]
            if np.isnan(z):
                continue

            date = dates[k]
            p1 = s1.iloc[k]
            p2 = s2.iloc[k]
            spread_val = spread.iloc[k]

            if position == 0:
                # Entry: z-score crosses threshold
                if z <= -ZSCORE_ENTRY:
                    # Spread is cheap → buy spread (long t1, short t2)
                    position = 1
                    entry_date = date
                    entry_z = z
                    entry_spread_val = spread_val
                    entry_prices = (p1, p2)
                elif z >= ZSCORE_ENTRY:
                    # Spread is rich → sell spread (short t1, long t2)
                    position = -1
                    entry_date = date
                    entry_z = z
                    entry_spread_val = spread_val
                    entry_prices = (p1, p2)
            else:
                # Exit conditions
                exit_reason = None

                # Mean reversion: z crosses zero
                if position == 1 and z >= ZSCORE_EXIT:
                    exit_reason = "mean"
                elif position == -1 and z <= ZSCORE_EXIT:
                    exit_reason = "mean"
                # Stop loss: z extends further
                elif position == 1 and z <= -ZSCORE_STOP:
                    exit_reason = "stop"
                elif position == -1 and z >= ZSCORE_STOP:
                    exit_reason = "stop"

                if exit_reason:
                    # Compute P&L
                    # Long spread = long t1, short t2 (hedge ratio shares)
                    shares_t1 = POSITION_SIZE / entry_prices[0]
                    shares_t2 = POSITION_SIZE / entry_prices[1]

                    if position == 1:
                        pnl_t1 = shares_t1 * (p1 - entry_prices[0])
                        pnl_t2 = shares_t2 * (entry_prices[1] - p2)
                    else:
                        pnl_t1 = shares_t1 * (entry_prices[0] - p1)
                        pnl_t2 = shares_t2 * (p2 - entry_prices[1])

                    total_shares = shares_t1 + shares_t2
                    commission = total_shares * COMMISSION_PER_SHARE * 2  # entry + exit
                    pnl = pnl_t1 + pnl_t2 - commission

                    trade = PairTrade(
                        entry_date=entry_date,
                        exit_date=date,
                        pair=f"{t1}/{t2}",
                        long_ticker=t1 if position == 1 else t2,
                        short_ticker=t2 if position == 1 else t1,
                        entry_zscore=entry_z,
                        exit_zscore=z,
                        entry_spread=entry_spread_val,
                        exit_spread=spread_val,
                        pnl_dollars=pnl,
                        exit_reason=exit_reason,
                        holding_days=(date - entry_date).days,
                    )
                    all_trades.append(trade)
                    position = 0

    all_trades.sort(key=lambda t: t.entry_date)
    return all_trades


# ─── Strategy B: RSI(2) Mean Reversion ────────────────────────────────────────

@dataclass
class SingleTrade:
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp] = None
    ticker: str = ""
    direction: str = ""
    entry_price: float = 0.0
    exit_price: float = 0.0
    pnl_dollars: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""
    holding_days: int = 0
    strategy: str = ""


def run_rsi_strategy(data: dict[str, pd.DataFrame],
                     tickers: list[str]) -> list[SingleTrade]:
    """RSI(2) extremes mean reversion on daily bars."""
    all_trades = []

    for ticker in tickers:
        if ticker not in data:
            continue
        df = data[ticker].copy()
        if len(df) < RSI_PERIOD_FAST + 10:
            continue

        close = df["close"]
        rsi = compute_rsi(close, RSI_PERIOD_FAST)

        position = 0  # +1 long, -1 short
        entry_price = 0.0
        entry_date = None
        entry_idx = 0

        for i in range(RSI_PERIOD_FAST + 1, len(df)):
            r = rsi.iloc[i]
            price = close.iloc[i]
            date = df["date"].iloc[i]

            if np.isnan(r):
                continue

            if position == 0:
                if r < RSI_ENTRY_LOW:
                    position = 1
                    entry_price = price
                    entry_date = date
                    entry_idx = i
                elif r > RSI_ENTRY_HIGH:
                    position = -1
                    entry_price = price
                    entry_date = date
                    entry_idx = i
            else:
                exit_reason = None
                exit_price = price

                # Mean reversion exit
                if position == 1 and r > RSI_EXIT:
                    exit_reason = "mean"
                elif position == -1 and r < RSI_EXIT:
                    exit_reason = "mean"

                # Stop loss
                if position == 1:
                    pct_move = (price - entry_price) / entry_price
                    if pct_move <= -RSI_STOP_PCT:
                        exit_reason = "stop"
                elif position == -1:
                    pct_move = (entry_price - price) / entry_price
                    if pct_move <= -RSI_STOP_PCT:
                        exit_reason = "stop"

                # Max hold: 10 days
                if (date - entry_date).days >= 10:
                    exit_reason = "timeout"

                if exit_reason:
                    shares = POSITION_SIZE / entry_price
                    if position == 1:
                        pnl = shares * (exit_price - entry_price)
                    else:
                        pnl = shares * (entry_price - exit_price)
                    commission = shares * COMMISSION_PER_SHARE * 2
                    pnl -= commission

                    all_trades.append(SingleTrade(
                        entry_date=entry_date,
                        exit_date=date,
                        ticker=ticker,
                        direction="long" if position == 1 else "short",
                        entry_price=entry_price,
                        exit_price=exit_price,
                        pnl_dollars=pnl,
                        pnl_pct=(exit_price / entry_price - 1) * (1 if position == 1 else -1) * 100,
                        exit_reason=exit_reason,
                        holding_days=(date - entry_date).days,
                        strategy="RSI(2)",
                    ))
                    position = 0

    all_trades.sort(key=lambda t: t.entry_date)
    return all_trades


# ─── Strategy C: Bollinger Band Mean Reversion ───────────────────────────────

def run_bollinger_strategy(data: dict[str, pd.DataFrame],
                           tickers: list[str]) -> list[SingleTrade]:
    """Bollinger Band + RSI(14) mean reversion on daily bars."""
    all_trades = []

    for ticker in tickers:
        if ticker not in data:
            continue
        df = data[ticker].copy()
        if len(df) < BB_PERIOD + 10:
            continue

        close = df["close"]
        sma, upper, lower = compute_bollinger(close, BB_PERIOD, BB_STD)
        rsi = compute_rsi(close, BB_RSI_PERIOD)

        position = 0
        entry_price = 0.0
        entry_date = None

        for i in range(BB_PERIOD + 1, len(df)):
            price = close.iloc[i]
            date = df["date"].iloc[i]
            r = rsi.iloc[i]
            mid = sma.iloc[i]
            up = upper.iloc[i]
            lo = lower.iloc[i]

            if np.isnan(r) or np.isnan(mid):
                continue

            if position == 0:
                # Buy: price at lower band + RSI confirms oversold
                if price <= lo and r < BB_RSI_LOW:
                    position = 1
                    entry_price = price
                    entry_date = date
                # Sell: price at upper band + RSI confirms overbought
                elif price >= up and r > BB_RSI_HIGH:
                    position = -1
                    entry_price = price
                    entry_date = date
            else:
                exit_reason = None
                exit_price = price

                # Exit at middle band (mean)
                if position == 1 and price >= mid:
                    exit_reason = "mean"
                elif position == -1 and price <= mid:
                    exit_reason = "mean"

                # Stop loss
                if position == 1:
                    pct_move = (price - entry_price) / entry_price
                    if pct_move <= -BB_STOP_PCT:
                        exit_reason = "stop"
                elif position == -1:
                    pct_move = (entry_price - price) / entry_price
                    if pct_move <= -BB_STOP_PCT:
                        exit_reason = "stop"

                # Max hold: 20 days
                if (date - entry_date).days >= 20:
                    exit_reason = "timeout"

                if exit_reason:
                    shares = POSITION_SIZE / entry_price
                    if position == 1:
                        pnl = shares * (exit_price - entry_price)
                    else:
                        pnl = shares * (entry_price - exit_price)
                    commission = shares * COMMISSION_PER_SHARE * 2
                    pnl -= commission

                    all_trades.append(SingleTrade(
                        entry_date=entry_date,
                        exit_date=date,
                        ticker=ticker,
                        direction="long" if position == 1 else "short",
                        entry_price=entry_price,
                        exit_price=exit_price,
                        pnl_dollars=pnl,
                        pnl_pct=(exit_price / entry_price - 1) * (1 if position == 1 else -1) * 100,
                        exit_reason=exit_reason,
                        holding_days=(date - entry_date).days,
                        strategy="BB+RSI(14)",
                    ))
                    position = 0

    all_trades.sort(key=lambda t: t.entry_date)
    return all_trades


# ─── Reporting ────────────────────────────────────────────────────────────────

def compute_stats(pnls: list[float]) -> dict:
    if not pnls:
        return {}
    pnls_arr = np.array(pnls)
    wins = pnls_arr[pnls_arr > 0]
    losses = pnls_arr[pnls_arr <= 0]
    equity = np.cumsum(pnls_arr)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    max_dd = abs(np.min(dd)) if len(dd) > 0 else 0
    gross_win = wins.sum() if len(wins) > 0 else 0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 0

    return {
        "trades": len(pnls),
        "wins": len(wins),
        "losses": len(losses),
        "wr": 100 * len(wins) / len(pnls),
        "total_pnl": pnls_arr.sum(),
        "avg_win": wins.mean() if len(wins) > 0 else 0,
        "avg_loss": losses.mean() if len(losses) > 0 else 0,
        "pf": gross_win / gross_loss if gross_loss > 0 else 999,
        "max_dd": max_dd,
        "pnl_dd": pnls_arr.sum() / max_dd if max_dd > 0 else 999,
        "per_trade": pnls_arr.mean(),
    }


def print_pair_results(trades: list[PairTrade]):
    if not trades:
        print("  No pair trades found.")
        return

    pnls = [t.pnl_dollars for t in trades]
    s = compute_stats(pnls)

    print(f"\n{'='*90}")
    print(f"STRATEGY A: PAIRS MEAN REVERSION")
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
    print(f"  Avg Hold:   {np.mean([t.holding_days for t in trades]):.1f} days")

    # Exit reasons
    print(f"\n  Exit reasons:")
    for reason in ["mean", "stop"]:
        subset = [t for t in trades if t.exit_reason == reason]
        if subset:
            pnl_sub = sum(t.pnl_dollars for t in subset)
            print(f"    {reason}: {len(subset)} ({100*len(subset)/len(trades):.1f}%) "
                  f"P&L=${pnl_sub:,.0f}")

    # Per-pair breakdown
    print(f"\n  {'Pair':>15}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'AvgHold':>7}")
    print(f"  {'-'*55}")
    pair_groups = {}
    for t in trades:
        pair_groups.setdefault(t.pair, []).append(t)
    for pair in sorted(pair_groups, key=lambda p: -sum(t.pnl_dollars for t in pair_groups[p])):
        pt = pair_groups[pair]
        pw = sum(1 for t in pt if t.pnl_dollars > 0)
        pp = sum(t.pnl_dollars for t in pt)
        ah = np.mean([t.holding_days for t in pt])
        print(f"  {pair:>15}  {len(pt):>7}  {100*pw/len(pt):>5.1f}%  "
              f"${pp:>9,.0f}  {ah:>6.1f}d")

    # Year breakdown
    print(f"\n  {'Year':>6}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'PF':>6}")
    print(f"  {'-'*45}")
    for year in sorted({t.entry_date.year for t in trades}):
        yt = [t for t in trades if t.entry_date.year == year]
        yw = sum(1 for t in yt if t.pnl_dollars > 0)
        yp = sum(t.pnl_dollars for t in yt)
        ygw = sum(t.pnl_dollars for t in yt if t.pnl_dollars > 0)
        ygl = abs(sum(t.pnl_dollars for t in yt if t.pnl_dollars <= 0))
        ypf = ygw / ygl if ygl > 0 else 999
        print(f"  {year:>6}  {len(yt):>7}  {100*yw/len(yt):>5.1f}%  "
              f"${yp:>9,.0f}  {ypf:>5.2f}")


def print_single_results(trades: list[SingleTrade], strategy_name: str):
    if not trades:
        print(f"  No {strategy_name} trades found.")
        return

    pnls = [t.pnl_dollars for t in trades]
    s = compute_stats(pnls)

    print(f"\n{'='*90}")
    print(f"STRATEGY: {strategy_name}")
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
    print(f"  Avg Hold:   {np.mean([t.holding_days for t in trades]):.1f} days")

    # Direction
    longs = [t for t in trades if t.direction == "long"]
    shorts = [t for t in trades if t.direction == "short"]
    if longs:
        lw = sum(1 for t in longs if t.pnl_dollars > 0)
        print(f"\n  Long:  {len(longs)} trades, WR={100*lw/len(longs):.1f}%, "
              f"P&L=${sum(t.pnl_dollars for t in longs):,.0f}")
    if shorts:
        sw = sum(1 for t in shorts if t.pnl_dollars > 0)
        print(f"  Short: {len(shorts)} trades, WR={100*sw/len(shorts):.1f}%, "
              f"P&L=${sum(t.pnl_dollars for t in shorts):,.0f}")

    # Exit reasons
    print(f"\n  Exit reasons:")
    for reason in ["mean", "stop", "timeout"]:
        subset = [t for t in trades if t.exit_reason == reason]
        if subset:
            pnl_sub = sum(t.pnl_dollars for t in subset)
            print(f"    {reason}: {len(subset)} ({100*len(subset)/len(trades):.1f}%) "
                  f"P&L=${pnl_sub:,.0f}")

    # Top/bottom tickers
    ticker_groups = {}
    for t in trades:
        ticker_groups.setdefault(t.ticker, []).append(t)
    ranked = sorted(ticker_groups.items(), key=lambda x: -sum(t.pnl_dollars for t in x[1]))
    print(f"\n  {'Ticker':>8}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}")
    print(f"  {'-'*40}")
    for ticker, tt in ranked:
        tw = sum(1 for t in tt if t.pnl_dollars > 0)
        tp = sum(t.pnl_dollars for t in tt)
        print(f"  {ticker:>8}  {len(tt):>7}  {100*tw/len(tt):>5.1f}%  ${tp:>9,.0f}")

    # Year
    print(f"\n  {'Year':>6}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'PF':>6}")
    print(f"  {'-'*45}")
    for year in sorted({t.entry_date.year for t in trades}):
        yt = [t for t in trades if t.entry_date.year == year]
        yw = sum(1 for t in yt if t.pnl_dollars > 0)
        yp = sum(t.pnl_dollars for t in yt)
        ygw = sum(t.pnl_dollars for t in yt if t.pnl_dollars > 0)
        ygl = abs(sum(t.pnl_dollars for t in yt if t.pnl_dollars <= 0))
        ypf = ygw / ygl if ygl > 0 else 999
        print(f"  {year:>6}  {len(yt):>7}  {100*yw/len(yt):>5.1f}%  "
              f"${yp:>9,.0f}  {ypf:>5.2f}")


# ─── Charts ──────────────────────────────────────────────────────────────────

def plot_all_equity_curves(
    pair_trades: list[PairTrade],
    rsi_trades: list[SingleTrade],
    bb_trades: list[SingleTrade],
    out_dir: str,
):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(16, 14))
    fig.suptitle("Mean Reversion Strategy Comparison", fontsize=14, fontweight="bold")

    strategies = [
        ("A: Pairs Mean Reversion", [t.pnl_dollars for t in pair_trades],
         [t.exit_date for t in pair_trades]),
        ("B: RSI(2) Mean Reversion", [t.pnl_dollars for t in rsi_trades],
         [t.exit_date for t in rsi_trades]),
        ("C: BB+RSI(14) Mean Reversion", [t.pnl_dollars for t in bb_trades],
         [t.exit_date for t in bb_trades]),
    ]

    for ax, (name, pnls, dates) in zip(axes, strategies):
        if not pnls:
            ax.set_title(f"{name} — no trades")
            continue
        equity = np.cumsum(pnls)
        peak = np.maximum.accumulate(equity)
        dd = equity - peak

        ax.plot(dates, equity, linewidth=1.5, color="#089981", label="Equity")
        ax.fill_between(dates, dd, 0, alpha=0.3, color="#f23645", label="Drawdown")
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)

        s = compute_stats(pnls)
        ax.set_title(f"{name} — {s['trades']} trades, WR={s['wr']:.1f}%, "
                     f"PF={s['pf']:.2f}, P&L=${s['total_pnl']:,.0f}")
        ax.set_ylabel("$ P&L")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    path = os.path.join(out_dir, "equity_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n  Charts saved to {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not POLYGON_API_KEY:
        print("ERROR: POLYGON_API_KEY not set in .env")
        sys.exit(1)

    print(f"Mean Reversion Backtest | {len(ALL_TICKERS)} tickers | {DATE_START} → {DATE_END}")
    print(f"Position size: ${POSITION_SIZE:,}/trade | Commission: ${COMMISSION_PER_SHARE}/share")

    # 1. Fetch data
    print(f"\n[1/5] Fetching daily bars...")
    data = load_all_data(ALL_TICKERS)
    print(f"  Loaded {len(data)} tickers")

    if len(data) < 4:
        print("ERROR: Not enough data to run strategies.")
        sys.exit(1)

    # Build close matrix for pairs
    close_matrix = build_close_matrix(data)
    print(f"  Close matrix: {close_matrix.shape[0]} days x {close_matrix.shape[1]} tickers")

    # 2. Find cointegrated pairs
    print(f"\n[2/5] Finding cointegrated pairs (p < {COINT_PVALUE})...")
    pairs = find_cointegrated_pairs(close_matrix, PAIR_UNIVERSE)
    print(f"  Found {len(pairs)} cointegrated pairs:")
    for t1, t2, pval, hedge in pairs:
        print(f"    {t1}/{t2}: p={pval:.4f}, hedge={hedge:.3f}")

    # 3. Run strategies
    print(f"\n[3/5] Running Pairs Mean Reversion...")
    pair_trades = run_pairs_strategy(close_matrix, pairs)
    print(f"  {len(pair_trades)} pair trades")

    print(f"\n[4/5] Running RSI(2) Mean Reversion...")
    rsi_trades = run_rsi_strategy(data, ALL_TICKERS)
    print(f"  {len(rsi_trades)} RSI trades")

    print(f"\n[5/5] Running Bollinger Band + RSI(14) Mean Reversion...")
    bb_trades = run_bollinger_strategy(data, ALL_TICKERS)
    print(f"  {len(bb_trades)} BB trades")

    # 4. Report
    print_pair_results(pair_trades)
    print_single_results(rsi_trades, "B: RSI(2) MEAN REVERSION")
    print_single_results(bb_trades, "C: BOLLINGER BAND + RSI(14) MEAN REVERSION")

    # Summary comparison
    print(f"\n{'='*90}")
    print(f"STRATEGY COMPARISON SUMMARY")
    print(f"{'='*90}")
    print(f"{'Strategy':>30}  {'Trades':>7}  {'WR':>6}  {'P&L':>10}  {'PF':>6}  "
          f"{'MaxDD':>9}  {'P&L/DD':>7}  {'$/trade':>8}")
    print(f"{'-'*95}")

    for name, trades_list in [
        ("A: Pairs MR", [t.pnl_dollars for t in pair_trades]),
        ("B: RSI(2)", [t.pnl_dollars for t in rsi_trades]),
        ("C: BB+RSI(14)", [t.pnl_dollars for t in bb_trades]),
    ]:
        if not trades_list:
            print(f"{'':>30}  no trades")
            continue
        s = compute_stats(trades_list)
        print(f"{name:>30}  {s['trades']:>7}  {s['wr']:>5.1f}%  "
              f"${s['total_pnl']:>9,.0f}  {s['pf']:>5.2f}  "
              f"${s['max_dd']:>8,.0f}  {s['pnl_dd']:>7.1f}  "
              f"${s['per_trade']:>7,.0f}")

    # Also test longs-only RSI(2) since shorting in a bull market is hard
    rsi_longs = [t for t in rsi_trades if t.direction == "long"]
    bb_longs = [t for t in bb_trades if t.direction == "long"]
    print(f"\n  Longs-only variants:")
    for name, trades_list in [
        ("B: RSI(2) longs", [t.pnl_dollars for t in rsi_longs]),
        ("C: BB+RSI(14) longs", [t.pnl_dollars for t in bb_longs]),
    ]:
        if not trades_list:
            continue
        s = compute_stats(trades_list)
        print(f"  {name:>28}  {s['trades']:>7}  {s['wr']:>5.1f}%  "
              f"${s['total_pnl']:>9,.0f}  {s['pf']:>5.2f}  "
              f"${s['max_dd']:>8,.0f}  {s['pnl_dd']:>7.1f}  "
              f"${s['per_trade']:>7,.0f}")

    # 5. Charts
    out_dir = OUTPUT_DIR
    plot_all_equity_curves(pair_trades, rsi_trades, bb_trades, out_dir)

    # Save trades
    if pair_trades:
        pd.DataFrame([{
            "entry_date": t.entry_date, "exit_date": t.exit_date,
            "pair": t.pair, "long": t.long_ticker, "short": t.short_ticker,
            "entry_z": t.entry_zscore, "exit_z": t.exit_zscore,
            "pnl": t.pnl_dollars, "exit_reason": t.exit_reason,
            "hold_days": t.holding_days,
        } for t in pair_trades]).to_csv(
            os.path.join(out_dir, "pair_trades.csv"), index=False)

    if rsi_trades:
        pd.DataFrame([{
            "entry_date": t.entry_date, "exit_date": t.exit_date,
            "ticker": t.ticker, "direction": t.direction,
            "entry": t.entry_price, "exit": t.exit_price,
            "pnl": t.pnl_dollars, "pnl_pct": t.pnl_pct,
            "exit_reason": t.exit_reason, "hold_days": t.holding_days,
        } for t in rsi_trades]).to_csv(
            os.path.join(out_dir, "rsi_trades.csv"), index=False)

    if bb_trades:
        pd.DataFrame([{
            "entry_date": t.entry_date, "exit_date": t.exit_date,
            "ticker": t.ticker, "direction": t.direction,
            "entry": t.entry_price, "exit": t.exit_price,
            "pnl": t.pnl_dollars, "pnl_pct": t.pnl_pct,
            "exit_reason": t.exit_reason, "hold_days": t.holding_days,
        } for t in bb_trades]).to_csv(
            os.path.join(out_dir, "bb_trades.csv"), index=False)

    print(f"\n  All outputs saved to {out_dir}/")


if __name__ == "__main__":
    main()
