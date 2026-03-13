"""
Penny Gapper Intraday Analysis
===============================
Pulls 5-minute intraday data from Polygon for gapper stocks and analyzes:
  1. Initial ramp characteristics (candle count, volume surge, speed)
  2. Pullback patterns (depth, duration, entry points)
  3. Optimal SL placement (candle low, swing low, ATR-based)
  4. Optimal TP targets (1:1, 1:2, 1:3 R:R outcomes)
  5. Time-of-day effects (morning vs afternoon takeoffs)
  6. Volume profile during ramp/pullback/continuation

Usage: python3 penny_gapper_intraday.py [--days 30] [--min-gap 50] [--min-vol 10000]
"""

from __future__ import annotations

import argparse
import os
import time as tm
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"


def get_intraday(ticker: str, date: str, multiplier: int = 5,
                 timespan: str = "minute") -> pd.DataFrame:
    """Pull intraday bars from Polygon for a single ticker on a single day."""
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{date}/{date}"
    r = requests.get(url, params={
        "adjusted": "true",
        "sort": "asc",
        "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    data = r.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        return pd.DataFrame()

    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz="US/Eastern")
        rows.append({
            "timestamp": ts,
            "open": bar["o"],
            "high": bar["h"],
            "low": bar["l"],
            "close": bar["c"],
            "volume": bar.get("v", 0),
            "vwap": bar.get("vw", bar["c"]),
        })
    return pd.DataFrame(rows)


def detect_ramp(df: pd.DataFrame, prev_close: float) -> dict:
    """Detect the initial ramp (consecutive up candles from open).
    Returns ramp characteristics or None if no ramp detected."""
    if df.empty or len(df) < 3:
        return None

    # Only look at regular trading hours (9:30-16:00 ET)
    rth = df[(df["timestamp"].dt.time >= pd.Timestamp("09:30").time()) &
             (df["timestamp"].dt.time <= pd.Timestamp("16:00").time())].copy()
    if rth.empty or len(rth) < 3:
        return None

    rth = rth.reset_index(drop=True)

    # Find initial direction from open
    open_price = rth.iloc[0]["open"]

    # Detect ramp: consecutive candles where close > open (up candles)
    # Allow 1 doji (close ~= open) in the sequence
    ramp_candles = []
    for i in range(len(rth)):
        c = rth.iloc[i]
        is_up = c["close"] > c["open"] or (c["close"] == c["open"] and c["volume"] > 0)
        # Also count if high makes new high even if candle is slightly red
        makes_new_high = i > 0 and c["high"] > rth.iloc[i-1]["high"]

        if is_up or (makes_new_high and len(ramp_candles) > 0):
            ramp_candles.append(i)
        else:
            if len(ramp_candles) >= 2:
                break  # Found enough ramp, pullback starts
            if i == 0:
                # First candle down — might gap up and sell, skip this stock
                continue
            break

    if len(ramp_candles) < 2:
        return None

    ramp_start = ramp_candles[0]
    ramp_end = ramp_candles[-1]
    ramp_bars = rth.iloc[ramp_start:ramp_end + 1]

    ramp_low = ramp_bars["low"].min()
    ramp_high = ramp_bars["high"].max()
    ramp_volume = ramp_bars["volume"].sum()
    ramp_pct = ((ramp_high - ramp_low) / ramp_low) * 100 if ramp_low > 0 else 0
    ramp_duration_min = len(ramp_bars) * 5  # 5-min bars

    # Volume comparison: ramp volume vs avg volume per bar after ramp
    remaining = rth.iloc[ramp_end + 1:]
    avg_vol_after = remaining["volume"].mean() if not remaining.empty else 0
    avg_vol_ramp = ramp_bars["volume"].mean()
    vol_ratio = avg_vol_ramp / avg_vol_after if avg_vol_after > 0 else 999

    return {
        "ramp_candles": len(ramp_bars),
        "ramp_start_idx": ramp_start,
        "ramp_end_idx": ramp_end,
        "ramp_low": ramp_low,
        "ramp_high": ramp_high,
        "ramp_pct": ramp_pct,
        "ramp_volume": ramp_volume,
        "ramp_duration_min": ramp_duration_min,
        "vol_ratio_vs_after": vol_ratio,
        "ramp_start_time": ramp_bars.iloc[0]["timestamp"],
        "ramp_end_time": ramp_bars.iloc[-1]["timestamp"],
        "open_price": open_price,
        "prev_close": prev_close,
    }


def detect_pullback(df: pd.DataFrame, ramp: dict) -> dict:
    """After ramp, detect the first pullback and analyze entry opportunity."""
    if not ramp:
        return None

    rth = df[(df["timestamp"].dt.time >= pd.Timestamp("09:30").time()) &
             (df["timestamp"].dt.time <= pd.Timestamp("16:00").time())].copy()
    rth = rth.reset_index(drop=True)

    ramp_end = ramp["ramp_end_idx"]
    ramp_high = ramp["ramp_high"]
    ramp_low = ramp["ramp_low"]

    if ramp_end + 1 >= len(rth):
        return None

    after_ramp = rth.iloc[ramp_end + 1:]

    # Find pullback: look for the lowest low after the ramp before price makes new high
    pullback_low = ramp_high
    pullback_idx = None
    made_new_high = False

    for i in range(len(after_ramp)):
        bar = after_ramp.iloc[i]
        if bar["low"] < pullback_low:
            pullback_low = bar["low"]
            pullback_idx = after_ramp.index[i]
        if bar["high"] > ramp_high:
            made_new_high = True
            break

    if pullback_idx is None:
        return None

    pullback_depth_pct = ((ramp_high - pullback_low) / (ramp_high - ramp_low)) * 100 if (ramp_high - ramp_low) > 0 else 0
    pullback_depth_abs = ramp_high - pullback_low

    # Entry: buy at pullback_low + small buffer (we enter as pullback reverses)
    # More realistically: enter at close of pullback candle
    pullback_bar = rth.loc[pullback_idx]
    entry_price = pullback_bar["close"]

    # SL options
    sl_candle_low = pullback_bar["low"]  # low of the pullback candle itself
    # Low of candle before pullback
    if pullback_idx > 0:
        sl_prev_candle_low = rth.loc[pullback_idx - 1]["low"]
    else:
        sl_prev_candle_low = pullback_low

    # SL at ramp low (conservative)
    sl_ramp_low = ramp_low

    # Risk for each SL
    risk_candle = entry_price - sl_candle_low if entry_price > sl_candle_low else 0.001
    risk_prev = entry_price - sl_prev_candle_low if entry_price > sl_prev_candle_low else 0.001
    risk_ramp = entry_price - sl_ramp_low if entry_price > sl_ramp_low else 0.001

    # Simulate forward: what happens after entry?
    after_entry = rth[rth.index > pullback_idx]
    if after_entry.empty:
        return None

    max_favorable = 0.0
    max_adverse = 0.0
    exit_1r = None  # 1:1 R:R
    exit_2r = None  # 1:2 R:R
    exit_3r = None  # 1:3 R:R

    for _, bar in after_entry.iterrows():
        fav = bar["high"] - entry_price
        adv = entry_price - bar["low"]
        max_favorable = max(max_favorable, fav)
        max_adverse = max(max_adverse, adv)

        # Check R:R targets (using candle-low SL)
        if exit_1r is None and fav >= risk_candle:
            exit_1r = bar["timestamp"]
        if exit_2r is None and fav >= 2 * risk_candle:
            exit_2r = bar["timestamp"]
        if exit_3r is None and fav >= 3 * risk_candle:
            exit_3r = bar["timestamp"]

        # Check if SL hit first
        if adv >= risk_candle and exit_1r is None:
            break  # stopped out before 1:1

    mfe_r = max_favorable / risk_candle if risk_candle > 0 else 0
    mae_r = max_adverse / risk_candle if risk_candle > 0 else 0

    # Did it continue up after pullback?
    post_entry_high = after_entry["high"].max()
    continuation = made_new_high or post_entry_high > ramp_high

    pullback_candles = pullback_idx - ramp["ramp_end_idx"]

    return {
        "pullback_low": pullback_low,
        "pullback_depth_pct": pullback_depth_pct,
        "pullback_depth_abs": pullback_depth_abs,
        "pullback_candles": pullback_candles,
        "pullback_duration_min": pullback_candles * 5,
        "entry_price": entry_price,
        "entry_time": pullback_bar["timestamp"],
        "sl_candle_low": sl_candle_low,
        "sl_prev_candle_low": sl_prev_candle_low,
        "sl_ramp_low": sl_ramp_low,
        "risk_candle": risk_candle,
        "risk_prev": risk_prev,
        "risk_ramp": risk_ramp,
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "max_favorable": max_favorable,
        "max_adverse": max_adverse,
        "hit_1r": exit_1r is not None,
        "hit_2r": exit_2r is not None,
        "hit_3r": exit_3r is not None,
        "continuation": continuation,
        "post_entry_high": post_entry_high,
    }


def simulate_pullback_trade(df: pd.DataFrame, ramp: dict, pullback: dict,
                            rr_target: float = 2.0,
                            sl_method: str = "candle_low") -> dict:
    """Simulate a pullback entry trade with given SL and R:R target."""
    if not pullback:
        return None

    entry_price = pullback["entry_price"]
    entry_time = pullback["entry_time"]

    if sl_method == "candle_low":
        sl = pullback["sl_candle_low"]
    elif sl_method == "prev_candle_low":
        sl = pullback["sl_prev_candle_low"]
    else:
        sl = pullback["sl_ramp_low"]

    risk = entry_price - sl
    if risk <= 0:
        return None

    tp = entry_price + risk * rr_target

    rth = df[(df["timestamp"].dt.time >= pd.Timestamp("09:30").time()) &
             (df["timestamp"].dt.time <= pd.Timestamp("16:00").time())].copy()
    after_entry = rth[rth["timestamp"] > entry_time]

    if after_entry.empty:
        return None

    result = "open"
    exit_price = None
    exit_time = None

    for _, bar in after_entry.iterrows():
        # Check SL first (conservative: assume SL hit before TP on same bar)
        if bar["low"] <= sl:
            result = "loss"
            exit_price = sl
            exit_time = bar["timestamp"]
            break
        if bar["high"] >= tp:
            result = "win"
            exit_price = tp
            exit_time = bar["timestamp"]
            break

    # EOD exit
    if result == "open" and not after_entry.empty:
        last = after_entry.iloc[-1]
        exit_price = last["close"]
        exit_time = last["timestamp"]
        result = "win" if exit_price > entry_price else "loss"

    pnl_pct = ((exit_price - entry_price) / entry_price) * 100 if entry_price > 0 else 0
    pnl_r = (exit_price - entry_price) / risk if risk > 0 else 0

    return {
        "result": result,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "sl": sl,
        "tp": tp,
        "risk": risk,
        "rr_target": rr_target,
        "sl_method": sl_method,
        "pnl_pct": pnl_pct,
        "pnl_r": pnl_r,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "duration_min": (exit_time - entry_time).total_seconds() / 60 if exit_time and entry_time else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Penny Gapper Intraday Analysis")
    parser.add_argument("--days", type=int, default=30, help="Days of history (default: 30)")
    parser.add_argument("--min-gap", type=float, default=50.0, help="Min gap %% (default: 50)")
    parser.add_argument("--min-vol", type=int, default=10000, help="Min day volume (default: 10000)")
    parser.add_argument("--max-prev-close", type=float, default=5.0, help="Max prev close (default: 5.0)")
    parser.add_argument("--min-prev-close", type=float, default=0.05, help="Min prev close (default: 0.05)")
    parser.add_argument("--timeframe", type=int, default=5, help="Bar size in minutes (default: 5)")
    args = parser.parse_args()

    if not POLYGON_API_KEY:
        print("ERROR: No Polygon API key found")
        return

    # Load gapper data
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_gappers_polygon.csv")
    if not os.path.exists(csv_path):
        print(f"ERROR: Run penny_gapper_polygon.py first to generate {csv_path}")
        return

    gappers = pd.read_csv(csv_path)
    print(f"Loaded {len(gappers)} gapper events")

    # Filter for tradeable gappers
    cutoff_date = (datetime.now() - timedelta(days=args.days)).strftime("%Y-%m-%d")
    filtered = gappers[
        (gappers["date"] >= cutoff_date) &
        (gappers["gap_pct"] >= args.min_gap) &
        (gappers["volume"] >= args.min_vol) &
        (gappers["prev_close"] >= args.min_prev_close) &
        (gappers["prev_close"] <= args.max_prev_close)
    ].copy()
    filtered = filtered.sort_values("gap_pct", ascending=False)

    print(f"Filtered to {len(filtered)} tradeable gappers (last {args.days} days, "
          f"gap >= {args.min_gap}%, vol >= {args.min_vol:,}, "
          f"prev close ${args.min_prev_close}-${args.max_prev_close})")
    print()

    if filtered.empty:
        print("No gappers match filters!")
        return

    # Pull intraday data and analyze each
    all_ramps = []
    all_pullbacks = []
    all_trades = []
    api_calls = 0

    for _, row in filtered.iterrows():
        ticker = row["ticker"]
        date = row["date"]
        prev_close = row["prev_close"]

        try:
            df = get_intraday(ticker, date, multiplier=args.timeframe)
            api_calls += 1
        except Exception as e:
            print(f"  {ticker} {date}: error: {e}")
            continue

        if df.empty:
            continue

        ramp = detect_ramp(df, prev_close)
        if not ramp:
            continue

        ramp["ticker"] = ticker
        ramp["date"] = date
        ramp["gap_pct"] = row["gap_pct"]
        ramp["day_volume"] = row["volume"]
        all_ramps.append(ramp)

        pullback = detect_pullback(df, ramp)
        if pullback:
            pullback["ticker"] = ticker
            pullback["date"] = date
            pullback["gap_pct"] = row["gap_pct"]
            pullback["ramp_candles"] = ramp["ramp_candles"]
            pullback["ramp_pct"] = ramp["ramp_pct"]
            all_pullbacks.append(pullback)

            # Simulate trades with different SL methods and R:R targets
            for sl_method in ["candle_low", "prev_candle_low"]:
                for rr in [1.0, 1.5, 2.0, 3.0]:
                    trade = simulate_pullback_trade(df, ramp, pullback, rr_target=rr, sl_method=sl_method)
                    if trade:
                        trade["ticker"] = ticker
                        trade["date"] = date
                        trade["gap_pct"] = row["gap_pct"]
                        trade["ramp_candles"] = ramp["ramp_candles"]
                        all_trades.append(trade)

        if api_calls % 20 == 0:
            print(f"  Processed {api_calls} tickers... ({len(all_ramps)} ramps, {len(all_pullbacks)} pullbacks)")

        # Rate limit: Polygon paid = 100 req/sec but be polite
        if api_calls % 5 == 0:
            tm.sleep(0.15)

    print(f"\nProcessed {api_calls} tickers total")
    print(f"  Ramps detected: {len(all_ramps)}")
    print(f"  Pullbacks detected: {len(all_pullbacks)}")
    print(f"  Trade simulations: {len(all_trades)}")

    if not all_ramps:
        print("No ramps detected!")
        return

    # =====================================================================
    # RAMP ANALYSIS
    # =====================================================================
    print(f"\n{'=' * 80}")
    print("  RAMP ANALYSIS")
    print(f"{'=' * 80}")

    ramp_df = pd.DataFrame(all_ramps)
    print(f"\n  Ramp candle count distribution:")
    for n in sorted(ramp_df["ramp_candles"].unique()):
        sub = ramp_df[ramp_df["ramp_candles"] == n]
        print(f"    {n} candles: {len(sub)} events ({100*len(sub)/len(ramp_df):.0f}%)"
              f" | avg ramp {sub['ramp_pct'].mean():.0f}%"
              f" | avg gap {sub['gap_pct'].mean():.0f}%")

    print(f"\n  Ramp stats:")
    print(f"    Avg ramp candles: {ramp_df['ramp_candles'].mean():.1f}")
    print(f"    Avg ramp %: {ramp_df['ramp_pct'].mean():.1f}%")
    print(f"    Avg ramp duration: {ramp_df['ramp_duration_min'].mean():.0f} min")
    print(f"    Avg vol ratio (ramp/after): {ramp_df['vol_ratio_vs_after'].mean():.1f}x")

    # Time of day for ramps
    ramp_df["ramp_hour"] = ramp_df["ramp_start_time"].dt.hour
    print(f"\n  Ramp start time distribution (ET):")
    for hour in sorted(ramp_df["ramp_hour"].unique()):
        sub = ramp_df[ramp_df["ramp_hour"] == hour]
        print(f"    {hour}:00: {len(sub)} ramps ({100*len(sub)/len(ramp_df):.0f}%)")

    # =====================================================================
    # PULLBACK ANALYSIS
    # =====================================================================
    if all_pullbacks:
        print(f"\n{'=' * 80}")
        print("  PULLBACK ANALYSIS")
        print(f"{'=' * 80}")

        pb_df = pd.DataFrame(all_pullbacks)
        print(f"\n  Pullback characteristics:")
        print(f"    Avg depth: {pb_df['pullback_depth_pct'].mean():.0f}% of ramp")
        print(f"    Median depth: {pb_df['pullback_depth_pct'].median():.0f}% of ramp")
        print(f"    Avg duration: {pb_df['pullback_duration_min'].mean():.0f} min ({pb_df['pullback_candles'].mean():.1f} candles)")
        print(f"    Continuation rate: {100*pb_df['continuation'].mean():.0f}%")

        print(f"\n  Pullback depth distribution:")
        for lo, hi, label in [(0, 20, "0-20%"), (20, 38, "20-38%"), (38, 50, "38-50%"),
                               (50, 62, "50-62%"), (62, 100, "62-100%"), (100, 999, ">100%")]:
            sub = pb_df[(pb_df["pullback_depth_pct"] >= lo) & (pb_df["pullback_depth_pct"] < hi)]
            if len(sub):
                cont = 100 * sub["continuation"].mean()
                print(f"    {label}: {len(sub)} ({100*len(sub)/len(pb_df):.0f}%)"
                      f" | continuation: {cont:.0f}%"
                      f" | avg MFE: {sub['mfe_r'].mean():.1f}R")

        print(f"\n  MFE/MAE after pullback entry:")
        print(f"    Avg MFE: {pb_df['mfe_r'].mean():.1f}R")
        print(f"    Avg MAE: {pb_df['mae_r'].mean():.1f}R")
        print(f"    Hit 1R: {100*pb_df['hit_1r'].mean():.0f}%")
        print(f"    Hit 2R: {100*pb_df['hit_2r'].mean():.0f}%")
        print(f"    Hit 3R: {100*pb_df['hit_3r'].mean():.0f}%")

        # Ramp candle count vs pullback success
        print(f"\n  Ramp candle count vs pullback outcome:")
        for n in sorted(pb_df["ramp_candles"].unique()):
            sub = pb_df[pb_df["ramp_candles"] == n]
            if len(sub) >= 3:
                print(f"    {n} ramp candles: {len(sub)} pullbacks"
                      f" | cont: {100*sub['continuation'].mean():.0f}%"
                      f" | hit 2R: {100*sub['hit_2r'].mean():.0f}%"
                      f" | avg MFE: {sub['mfe_r'].mean():.1f}R")

    # =====================================================================
    # TRADE SIMULATION RESULTS
    # =====================================================================
    if all_trades:
        print(f"\n{'=' * 80}")
        print("  TRADE SIMULATION RESULTS")
        print(f"{'=' * 80}")

        trade_df = pd.DataFrame(all_trades)

        print(f"\n  Results by SL method × R:R target:")
        print(f"  {'SL Method':<20} {'R:R':>5} {'Trades':>7} {'WR':>6} {'Avg R':>7} {'EV/trade':>10}")
        print("  " + "-" * 60)

        for sl_m in ["candle_low", "prev_candle_low"]:
            for rr in [1.0, 1.5, 2.0, 3.0]:
                sub = trade_df[(trade_df["sl_method"] == sl_m) & (trade_df["rr_target"] == rr)]
                if sub.empty:
                    continue
                wins = (sub["result"] == "win").sum()
                wr = 100 * wins / len(sub)
                avg_r = sub["pnl_r"].mean()
                ev = sub["pnl_pct"].mean()
                print(f"  {sl_m:<20} {rr:>5.1f} {len(sub):>7} {wr:>5.0f}% {avg_r:>+6.2f}R {ev:>+9.1f}%")

        # Time of day effect on trade outcomes
        trade_df["entry_hour"] = pd.to_datetime(trade_df["entry_time"]).dt.hour
        print(f"\n  Time-of-day effect (1:2 R:R, candle_low SL):")
        sub_2r = trade_df[(trade_df["rr_target"] == 2.0) & (trade_df["sl_method"] == "candle_low")]
        if not sub_2r.empty:
            for hour in sorted(sub_2r["entry_hour"].unique()):
                h_sub = sub_2r[sub_2r["entry_hour"] == hour]
                if len(h_sub) >= 2:
                    wr = 100 * (h_sub["result"] == "win").mean()
                    avg_r = h_sub["pnl_r"].mean()
                    print(f"    {hour}:00-{hour}:59 ET: {len(h_sub)} trades, {wr:.0f}% WR, avg {avg_r:+.2f}R")

        # Gap size effect on trade outcomes
        print(f"\n  Gap size effect (1:2 R:R, candle_low SL):")
        if not sub_2r.empty:
            for lo, hi, label in [(50, 100, "50-100%"), (100, 200, "100-200%"),
                                   (200, 500, "200-500%"), (500, 99999, "500%+")]:
                g_sub = sub_2r[(sub_2r["gap_pct"] >= lo) & (sub_2r["gap_pct"] < hi)]
                if len(g_sub) >= 2:
                    wr = 100 * (g_sub["result"] == "win").mean()
                    avg_r = g_sub["pnl_r"].mean()
                    print(f"    {label}: {len(g_sub)} trades, {wr:.0f}% WR, avg {avg_r:+.2f}R")

    # =====================================================================
    # SAVE DATA
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    if all_ramps:
        pd.DataFrame(all_ramps).to_csv(os.path.join(out_dir, "penny_ramps.csv"), index=False)
    if all_pullbacks:
        pd.DataFrame(all_pullbacks).to_csv(os.path.join(out_dir, "penny_pullbacks.csv"), index=False)
    if all_trades:
        pd.DataFrame(all_trades).to_csv(os.path.join(out_dir, "penny_trades.csv"), index=False)

    print(f"\n  Saved to {out_dir}/penny_*.csv")


if __name__ == "__main__":
    main()
