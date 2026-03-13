"""
Penny Stock Gapper Screener
============================
Finds sub-$1 stocks that gapped 50%+ overnight.

Approach:
1. Download daily OHLCV in batches from yfinance for all US common stocks
2. Filter for: previous close < $1.00, gap >= 50%, price >= $0.01
3. Output a CSV of (date, ticker, prev_close, open, gap%, volume)

Usage: python3 penny_gapper_screener.py [--months 6] [--min-gap 50] [--max-price 1.0] [--min-price 0.01]
"""

from __future__ import annotations

import argparse
import os
import sys
import time as tm
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf


def load_ticker_universe(path: str = "penny_stock_universe.txt") -> list[str]:
    """Load ticker list from file."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def screen_batch(
    tickers: list[str],
    start_date: str,
    end_date: str,
    min_gap_pct: float = 50.0,
    max_price: float = 1.0,
    min_price: float = 0.01,
) -> pd.DataFrame:
    """Download daily data for a batch of tickers and find gappers."""
    if not tickers:
        return pd.DataFrame()

    ticker_str = " ".join(tickers)
    try:
        data = yf.download(
            ticker_str,
            start=start_date,
            end=end_date,
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        print(f"    Download error: {e}")
        return pd.DataFrame()

    if data.empty:
        return pd.DataFrame()

    results = []

    for ticker in tickers:
        try:
            if len(tickers) == 1:
                df = data
            else:
                df = data[ticker]

            if df.empty or len(df) < 2:
                continue

            # Drop NaN rows
            df = df.dropna(subset=["Close", "Open", "Volume"])
            if len(df) < 2:
                continue

            # Previous close
            prev_close = df["Close"].shift(1)

            # Gap percentage
            gap_pct = ((df["Open"] - prev_close) / prev_close) * 100

            # Filter conditions
            mask = (
                (prev_close >= min_price)
                & (prev_close <= max_price)
                & (gap_pct >= min_gap_pct)
                & (df["Open"] >= min_price)
                & (df["Volume"] > 0)
            )

            hits = df[mask].copy()
            if hits.empty:
                continue

            for idx, row in hits.iterrows():
                pc = prev_close.loc[idx]
                gp = gap_pct.loc[idx]
                results.append({
                    "date": idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx),
                    "ticker": ticker,
                    "prev_close": round(pc, 4),
                    "open": round(row["Open"], 4),
                    "high": round(row["High"], 4),
                    "low": round(row["Low"], 4),
                    "close": round(row["Close"], 4),
                    "volume": int(row["Volume"]),
                    "gap_pct": round(gp, 1),
                    "day_range_pct": round(((row["High"] - row["Low"]) / row["Open"]) * 100, 1),
                    "day_return_pct": round(((row["Close"] - row["Open"]) / row["Open"]) * 100, 1),
                })

        except (KeyError, TypeError):
            continue

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Penny Stock Gapper Screener")
    parser.add_argument("--months", type=int, default=6, help="Months of history (default: 6)")
    parser.add_argument("--min-gap", type=float, default=50.0, help="Min overnight gap %% (default: 50)")
    parser.add_argument("--max-price", type=float, default=1.0, help="Max previous close price (default: 1.0)")
    parser.add_argument("--min-price", type=float, default=0.01, help="Min price to exclude micro-pennies (default: 0.01)")
    parser.add_argument("--batch-size", type=int, default=100, help="Tickers per download batch (default: 100)")
    parser.add_argument("--ticker-file", default="penny_stock_universe.txt", help="Ticker list file")
    args = parser.parse_args()

    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=args.months * 30)).strftime("%Y-%m-%d")

    print(f"Penny Stock Gapper Screener")
    print(f"  Period: {start_date} to {end_date} ({args.months} months)")
    print(f"  Filters: gap >= {args.min_gap}%, price ${args.min_price}-${args.max_price}")
    print()

    tickers = load_ticker_universe(args.ticker_file)
    print(f"  Universe: {len(tickers)} tickers")

    # Process in batches
    all_results = []
    total_batches = (len(tickers) + args.batch_size - 1) // args.batch_size

    for i in range(0, len(tickers), args.batch_size):
        batch = tickers[i : i + args.batch_size]
        batch_num = i // args.batch_size + 1
        print(f"  Batch {batch_num}/{total_batches} ({len(batch)} tickers)...", end="", flush=True)

        t0 = tm.time()
        df = screen_batch(batch, start_date, end_date,
                          min_gap_pct=args.min_gap,
                          max_price=args.max_price,
                          min_price=args.min_price)
        t1 = tm.time()

        if not df.empty:
            all_results.append(df)
            print(f" {len(df)} gappers found ({t1 - t0:.1f}s)")
        else:
            print(f" 0 ({t1 - t0:.1f}s)")

        # Rate limit: be polite to yfinance
        tm.sleep(0.5)

    if not all_results:
        print("\nNo gappers found!")
        return

    results = pd.concat(all_results, ignore_index=True)
    results = results.sort_values(["date", "gap_pct"], ascending=[True, False])

    # Summary
    print(f"\n{'=' * 80}")
    print(f"  RESULTS: {len(results)} gapper events across {results['ticker'].nunique()} unique tickers")
    print(f"{'=' * 80}")

    print(f"\n  Gap distribution:")
    for lo, hi, label in [(50, 100, "50-100%"), (100, 200, "100-200%"), (200, 500, "200-500%"), (500, 99999, "500%+")]:
        count = len(results[(results["gap_pct"] >= lo) & (results["gap_pct"] < hi)])
        if count > 0:
            subset = results[(results["gap_pct"] >= lo) & (results["gap_pct"] < hi)]
            avg_day_ret = subset["day_return_pct"].mean()
            print(f"    {label}: {count} events, avg day return: {avg_day_ret:+.1f}%")

    print(f"\n  Top 20 biggest gappers:")
    print(f"  {'Date':<12} {'Ticker':<8} {'PrevCl':>8} {'Open':>8} {'Gap%':>8} {'DayRet%':>8} {'Volume':>12}")
    print("  " + "-" * 70)
    for _, row in results.head(20).iterrows():
        print(f"  {row['date']:<12} {row['ticker']:<8} ${row['prev_close']:>7.4f} ${row['open']:>7.4f} "
              f"{row['gap_pct']:>+7.1f}% {row['day_return_pct']:>+7.1f}% {row['volume']:>12,}")

    # Gappers per day
    daily = results.groupby("date").size()
    print(f"\n  Avg gappers per day: {daily.mean():.1f}")
    print(f"  Max gappers in one day: {daily.max()} ({daily.idxmax()})")

    # Save
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "penny_gappers.csv")
    results.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

    # Day-after performance summary
    print(f"\n  Day-of performance after gap:")
    avg_ret = results["day_return_pct"].mean()
    median_ret = results["day_return_pct"].median()
    pos_pct = (results["day_return_pct"] > 0).mean() * 100
    print(f"    Mean day return: {avg_ret:+.1f}%")
    print(f"    Median day return: {median_ret:+.1f}%")
    print(f"    % positive (gap continues): {pos_pct:.0f}%")


if __name__ == "__main__":
    main()
