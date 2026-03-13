"""
Penny Stock Gapper Screener — Polygon.io
==========================================
Uses Polygon's "Grouped Daily" endpoint to get ALL tickers' OHLCV
in a single API call per day. Then filters for stocks whose previous
close was under --max-price and that gapped --min-gap% overnight.

Polygon returns ~10-16K tickers per day including OTC. One API call
per trading day. Includes OTC market for penny stocks.

Usage: python3 penny_gapper_polygon.py [--months 6] [--min-gap 50]
"""

from __future__ import annotations

import argparse
import os
import time as tm
from datetime import datetime, timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
GROUPED_URL = "https://api.polygon.io/v2/aggs/grouped/locale/us/market/stocks/{date}"


def get_trading_days(start: str, end: str) -> list[str]:
    """Generate weekday dates between start and end."""
    days = []
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    while current <= end_dt:
        if current.weekday() < 5:  # Mon-Fri
            days.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)
    return days


def is_valid_ticker(ticker: str) -> bool:
    """Keep common stocks, skip obviously junk tickers."""
    if not ticker or len(ticker) > 8:
        return False
    # Must start with a letter
    if not ticker[0].isalpha():
        return False
    # No dots, slashes, dollars, spaces (these are warrants/units/preferred)
    if any(c in ticker for c in [".", "/", "$", " "]):
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Penny Gapper Screener (Polygon)")
    parser.add_argument("--months", type=int, default=6, help="Months of history (default: 6)")
    parser.add_argument("--min-gap", type=float, default=50.0, help="Min overnight gap %% (default: 50)")
    parser.add_argument("--max-price", type=float, default=5.0, help="Max previous close (default: 5.0)")
    parser.add_argument("--min-price", type=float, default=0.001, help="Min prev close (default: 0.001)")
    parser.add_argument("--min-volume", type=int, default=0, help="Min day volume (default: 0 = no filter)")
    parser.add_argument("--include-otc", action="store_true", default=True, help="Include OTC tickers (default: yes)")
    args = parser.parse_args()

    if not POLYGON_API_KEY:
        print("ERROR: No Polygon API key found in .env")
        return

    end_date = datetime.now() - timedelta(days=1)  # yesterday (today may not be complete)
    start_date = end_date - timedelta(days=args.months * 30)
    end_str = end_date.strftime("%Y-%m-%d")
    start_str = start_date.strftime("%Y-%m-%d")

    print(f"Penny Stock Gapper Screener (Polygon.io)")
    print(f"  Period: {start_str} to {end_str} ({args.months} months)")
    print(f"  Filters: gap >= {args.min_gap}%, prev close ${args.min_price}-${args.max_price}, min vol: {args.min_volume:,}")
    print()

    trading_days = get_trading_days(start_str, end_str)
    print(f"  Trading days to scan: {len(trading_days)}")

    # We need previous day's close, so we track it
    prev_day_data: dict[str, float] = {}  # ticker -> close price
    all_gappers = []
    days_processed = 0
    days_with_data = 0

    session = requests.Session()

    for i, day in enumerate(trading_days):
        try:
            url = GROUPED_URL.format(date=day)
            r = session.get(url, params={
                "adjusted": "true",
                "include_otc": "true",
                "apiKey": POLYGON_API_KEY,
            }, timeout=30)
            data = r.json()

            if data.get("status") == "NOT_FOUND" or data.get("resultsCount", 0) == 0:
                continue
            if r.status_code == 429:
                print(f"  {day}: Rate limited, waiting 60s...")
                tm.sleep(60)
                continue
            if r.status_code != 200:
                print(f"  {day}: HTTP {r.status_code}")
                continue

            bars = data.get("results", [])
        except Exception as e:
            print(f"  {day}: error: {e}")
            continue

        if not bars:
            continue

        days_with_data += 1
        today_closes: dict[str, float] = {}

        day_gappers = []
        tickers_seen = 0
        for bar in bars:
            ticker = bar.get("T")
            if not is_valid_ticker(ticker):
                continue

            tickers_seen += 1
            o = bar.get("o")
            h = bar.get("h")
            l = bar.get("l")
            c = bar.get("c")
            v = bar.get("v", 0) or 0

            if o is None or c is None:
                continue

            today_closes[ticker] = c

            # Check for gap vs previous day's close
            if ticker in prev_day_data:
                prev_close = prev_day_data[ticker]

                if prev_close <= 0:
                    continue

                # Filter: previous close must be in range
                if prev_close < args.min_price or prev_close > args.max_price:
                    continue

                # Filter: today's open must be above min price
                if o < args.min_price:
                    continue

                # Volume filter (0 = no filter)
                if args.min_volume > 0 and v < args.min_volume:
                    continue

                # Calculate overnight gap: (today's open - prev close) / prev close
                gap_pct = ((o - prev_close) / prev_close) * 100

                if gap_pct >= args.min_gap:
                    day_return = ((c - o) / o) * 100 if o > 0 else 0
                    day_range = ((h - l) / o) * 100 if o > 0 and h is not None and l is not None else 0

                    day_gappers.append({
                        "date": day,
                        "ticker": ticker,
                        "prev_close": round(prev_close, 4),
                        "open": round(o, 4),
                        "high": round(h, 4) if h else o,
                        "low": round(l, 4) if l else o,
                        "close": round(c, 4),
                        "volume": int(v),
                        "gap_pct": round(gap_pct, 1),
                        "day_range_pct": round(day_range, 1),
                        "day_return_pct": round(day_return, 1),
                    })

        all_gappers.extend(day_gappers)
        prev_day_data = today_closes
        days_processed += 1

        if days_processed % 20 == 0 or day_gappers:
            total_so_far = len(all_gappers)
            g_count = len(day_gappers)
            print(f"  {day}: {g_count} gappers | tickers: {tickers_seen:,} (total: {total_so_far}, day {days_processed}/{len(trading_days)})")

        # Small delay to be polite
        if days_processed % 50 == 0:
            tm.sleep(0.3)

    if not all_gappers:
        print("\nNo gappers found!")
        return

    results = pd.DataFrame(all_gappers)
    results = results.sort_values(["date", "gap_pct"], ascending=[True, False])

    # =====================================================================
    # RESULTS
    # =====================================================================
    print(f"\n{'=' * 80}")
    print(f"  RESULTS: {len(results)} gapper events across {results['ticker'].nunique()} unique tickers")
    print(f"  Days with data: {days_with_data}, Days with gappers: {results['date'].nunique()}")
    print(f"{'=' * 80}")

    print(f"\n  Gap distribution:")
    for lo, hi, label in [(50, 100, "50-100%"), (100, 200, "100-200%"), (200, 500, "200-500%"), (500, 1000, "500-1000%"), (1000, 99999, "1000%+")]:
        subset = results[(results["gap_pct"] >= lo) & (results["gap_pct"] < hi)]
        if len(subset) > 0:
            avg_ret = subset["day_return_pct"].mean()
            med_ret = subset["day_return_pct"].median()
            pos_pct = (subset["day_return_pct"] > 0).mean() * 100
            avg_vol = subset["volume"].mean()
            print(f"    {label}: {len(subset)} events | avg ret: {avg_ret:+.1f}% | median: {med_ret:+.1f}% | "
                  f"continues: {pos_pct:.0f}% | avg vol: {avg_vol:,.0f}")

    print(f"\n  Top 30 biggest gappers:")
    print(f"  {'Date':<12} {'Ticker':<7} {'PrevCl':>8} {'Open':>8} {'Close':>8} {'Gap%':>8} {'DayRet%':>8} {'Volume':>14}")
    print("  " + "-" * 80)
    top = results.nlargest(30, "gap_pct")
    for _, row in top.iterrows():
        print(f"  {row['date']:<12} {row['ticker']:<7} ${row['prev_close']:>7.4f} ${row['open']:>7.4f} "
              f"${row['close']:>7.4f} {row['gap_pct']:>+7.1f}% {row['day_return_pct']:>+7.1f}% {row['volume']:>14,}")

    # Gappers per day stats
    daily = results.groupby("date").size()
    print(f"\n  Daily stats:")
    print(f"    Avg gappers/day: {daily.mean():.1f}")
    print(f"    Median gappers/day: {daily.median():.0f}")
    print(f"    Max gappers in one day: {daily.max()} ({daily.idxmax()})")

    # Day-of performance
    print(f"\n  Day-of performance after gap:")
    avg_ret = results["day_return_pct"].mean()
    med_ret = results["day_return_pct"].median()
    pos_pct = (results["day_return_pct"] > 0).mean() * 100
    print(f"    Mean day return: {avg_ret:+.1f}%")
    print(f"    Median day return: {med_ret:+.1f}%")
    print(f"    % gap continues (positive): {pos_pct:.0f}%")

    # Most frequent gappers
    freq = results["ticker"].value_counts().head(15)
    print(f"\n  Most frequent gappers:")
    for ticker, count in freq.items():
        sub = results[results["ticker"] == ticker]
        avg_gap = sub["gap_pct"].mean()
        avg_ret = sub["day_return_pct"].mean()
        print(f"    {ticker}: {count} times, avg gap {avg_gap:.0f}%, avg day ret {avg_ret:+.1f}%")

    # Save
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "penny_gappers_polygon.csv")
    results.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    main()
