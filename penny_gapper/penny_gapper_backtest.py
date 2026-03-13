"""
Penny Gapper Pullback Backtest — 1m Bars, No Forward Bias
==========================================================
Two entry modes tested:

  MODE A — "Aggressive": Buy at the close of the Nth green 1m candle.
    SL = low of that Nth candle.  TP = entry + RR × risk.

  MODE B — "Pullback": After N green candles, wait for price to pull back
    then re-enter when a candle closes above the prior candle's high.
    SL = lowest low during the pullback.  TP = entry + RR × risk.

Everything happens on 1m bars during RTH (9:30-16:00 ET).
No forward bias — entry decisions use only information available at bar close.

Usage: python3 penny_gapper_backtest.py [--days 60] [--min-gap 50]
"""

from __future__ import annotations

import argparse
import os
import time as tm
from datetime import datetime, timedelta
from dataclasses import dataclass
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

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()


@dataclass
class PennyTrade:
    ticker: str
    date: str
    gap_pct: float
    mode: str          # "aggressive" or "pullback"
    entry_price: float
    stop_loss: float
    take_profit: float
    rr_target: float
    entry_time: Optional[pd.Timestamp] = None
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    result: Optional[str] = None
    pnl_pct: Optional[float] = None
    pnl_r: Optional[float] = None
    risk: float = 0.0
    ramp_candles: int = 0
    ramp_pct: float = 0.0
    pullback_candles: int = 0
    pullback_depth_pct: float = 0.0
    notes: str = ""


def get_bars_1m(ticker: str, date: str) -> pd.DataFrame:
    """Pull 1m bars from Polygon."""
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{date}/{date}"
    r = requests.get(url, params={
        "adjusted": "true", "sort": "asc", "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    data = r.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        return pd.DataFrame()
    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz="US/Eastern")
        rows.append({
            "timestamp": ts, "open": bar["o"], "high": bar["h"],
            "low": bar["l"], "close": bar["c"], "volume": bar.get("v", 0),
        })
    return pd.DataFrame(rows)


def find_setups_1m(bars: pd.DataFrame, min_ramp: int = 3,
                   max_risk_pct: float = 0.30) -> list[dict]:
    """Scan 1m RTH bars for ramp setups. Returns all setups found.

    Ramp = min_ramp consecutive green candles (close > open) where each
    candle's close >= prior candle's close (higher highs on close).

    Two entries per ramp:
      aggressive: enter at close of the min_ramp-th candle, SL at its low
      pullback:   after ramp breaks, wait for reversal candle (close > prior high)
                  SL at lowest low during pullback
    """
    rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
               (bars["timestamp"].dt.time <= RTH_END)].copy()
    if len(rth) < min_ramp + 2:
        return []
    rth = rth.reset_index(drop=True)

    setups = []
    i = 0

    while i < len(rth) - min_ramp:
        # Try to find a ramp starting at i
        ramp_ok = True
        for j in range(min_ramp):
            bar = rth.iloc[i + j]
            is_green = bar["close"] > bar["open"]
            # Each candle must be green
            if not is_green:
                ramp_ok = False
                break
            # Each candle's close must be >= prior (trending up)
            if j > 0 and bar["close"] < rth.iloc[i + j - 1]["close"]:
                ramp_ok = False
                break

        if not ramp_ok:
            i += 1
            continue

        # Ramp found: candles i through i+min_ramp-1
        ramp_end_idx = i + min_ramp - 1
        ramp_bars = rth.iloc[i:ramp_end_idx + 1]
        ramp_low = ramp_bars["low"].min()
        ramp_high = ramp_bars["high"].max()
        ramp_vol = ramp_bars["volume"].sum()
        ramp_pct = ((ramp_high - ramp_low) / ramp_low) * 100 if ramp_low > 0 else 0

        last_ramp_bar = rth.iloc[ramp_end_idx]

        # --- MODE A: Aggressive entry ---
        entry_a = last_ramp_bar["close"]
        sl_a = last_ramp_bar["low"]
        risk_a = entry_a - sl_a

        if risk_a > 0 and (risk_a / entry_a) <= max_risk_pct:
            setups.append({
                "mode": "aggressive",
                "entry_price": entry_a,
                "entry_time": last_ramp_bar["timestamp"],
                "entry_idx": ramp_end_idx,
                "stop_loss": sl_a,
                "risk": risk_a,
                "ramp_candles": min_ramp,
                "ramp_high": ramp_high,
                "ramp_low": ramp_low,
                "ramp_pct": ramp_pct,
                "ramp_volume": ramp_vol,
                "pullback_candles": 0,
                "pullback_depth_pct": 0,
            })

        # --- MODE B: Pullback entry ---
        # Scan forward for pullback then reversal
        pb_low = float("inf")
        pb_count = 0
        prev_high = ramp_high
        found_pullback = False

        for k in range(ramp_end_idx + 1, min(ramp_end_idx + 60, len(rth))):
            bar = rth.iloc[k]
            pb_low = min(pb_low, bar["low"])
            pb_count += 1

            # Pullback must actually pull back (at least 1 red candle or lower low)
            if not found_pullback:
                if bar["close"] < bar["open"] or bar["low"] < last_ramp_bar["low"]:
                    found_pullback = True
                continue

            # Reversal signal: green candle that closes above prior candle's high
            prev_bar = rth.iloc[k - 1]
            if bar["close"] > bar["open"] and bar["close"] > prev_bar["high"]:
                entry_b = bar["close"]
                sl_b = pb_low
                risk_b = entry_b - sl_b

                if risk_b > 0 and (risk_b / entry_b) <= max_risk_pct:
                    pb_depth = ((ramp_high - pb_low) / (ramp_high - ramp_low)) * 100 if (ramp_high - ramp_low) > 0 else 0
                    setups.append({
                        "mode": "pullback",
                        "entry_price": entry_b,
                        "entry_time": bar["timestamp"],
                        "entry_idx": k,
                        "stop_loss": sl_b,
                        "risk": risk_b,
                        "ramp_candles": min_ramp,
                        "ramp_high": ramp_high,
                        "ramp_low": ramp_low,
                        "ramp_pct": ramp_pct,
                        "ramp_volume": ramp_vol,
                        "pullback_candles": pb_count,
                        "pullback_depth_pct": pb_depth,
                    })
                break  # only take the first pullback entry per ramp

            # Abort pullback if it retraces the entire ramp
            if pb_low <= ramp_low:
                break

        # Skip past this ramp to avoid overlapping detections
        i = ramp_end_idx + 1

    return setups


def simulate_trade(bars: pd.DataFrame, setup: dict, rr_target: float) -> Optional[PennyTrade]:
    """Simulate a long trade on 1m bars. Entry at setup price, SL/TP checked bar-by-bar."""
    entry_price = setup["entry_price"]
    entry_time = setup["entry_time"]
    entry_idx = setup["entry_idx"]
    sl = setup["stop_loss"]
    risk = setup["risk"]
    tp = entry_price + risk * rr_target

    rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
               (bars["timestamp"].dt.time <= RTH_END)].copy()
    rth = rth.reset_index(drop=True)

    if entry_idx + 1 >= len(rth):
        return None

    # Simulate from the bar AFTER entry
    result = None
    exit_price = None
    exit_time = None

    for j in range(entry_idx + 1, len(rth)):
        bar = rth.iloc[j]

        # SL hit (check first — conservative for longs)
        if bar["low"] <= sl:
            result = "loss"
            exit_price = sl
            exit_time = bar["timestamp"]
            break

        # TP hit
        if bar["high"] >= tp:
            result = "win"
            exit_price = tp
            exit_time = bar["timestamp"]
            break

    # EOD exit if still open
    if result is None and len(rth) > entry_idx + 1:
        last = rth.iloc[-1]
        exit_price = last["close"]
        exit_time = last["timestamp"]
        result = "win" if exit_price > entry_price else "loss"

    if exit_price is None:
        return None

    pnl_pct = ((exit_price - entry_price) / entry_price) * 100
    pnl_r = (exit_price - entry_price) / risk if risk > 0 else 0

    return PennyTrade(
        ticker="", date="", gap_pct=0,
        mode=setup["mode"],
        entry_price=entry_price, stop_loss=sl, take_profit=tp,
        rr_target=rr_target,
        entry_time=entry_time, exit_time=exit_time,
        exit_price=exit_price,
        result=result, pnl_pct=pnl_pct, pnl_r=pnl_r,
        risk=risk,
        ramp_candles=setup["ramp_candles"],
        ramp_pct=setup["ramp_pct"],
        pullback_candles=setup["pullback_candles"],
        pullback_depth_pct=setup["pullback_depth_pct"],
    )


def main():
    parser = argparse.ArgumentParser(description="Penny Gapper Pullback Backtest")
    parser.add_argument("--days", type=int, default=60, help="Days of history")
    parser.add_argument("--min-gap", type=float, default=50.0, help="Min overnight gap %%")
    parser.add_argument("--min-vol", type=int, default=10000, help="Min day volume")
    parser.add_argument("--max-prev-close", type=float, default=5.0)
    parser.add_argument("--min-prev-close", type=float, default=0.05)
    parser.add_argument("--min-ramp", type=int, default=3, help="Min consecutive green candles")
    parser.add_argument("--max-risk-pct", type=float, default=0.30, help="Max risk as %% of entry price")
    args = parser.parse_args()

    if not POLYGON_API_KEY:
        print("ERROR: No Polygon API key")
        return

    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_gappers_polygon.csv")
    if not os.path.exists(csv_path):
        print(f"ERROR: Run penny_gapper_polygon.py first")
        return

    gappers = pd.read_csv(csv_path)
    cutoff = (datetime.now() - timedelta(days=args.days)).strftime("%Y-%m-%d")
    filtered = gappers[
        (gappers["date"] >= cutoff) &
        (gappers["gap_pct"] >= args.min_gap) &
        (gappers["volume"] >= args.min_vol) &
        (gappers["prev_close"] >= args.min_prev_close) &
        (gappers["prev_close"] <= args.max_prev_close)
    ].sort_values("gap_pct", ascending=False)

    print(f"Penny Gapper Backtest (1m bars, no forward bias)")
    print(f"  {len(filtered)} gappers, last {args.days}d, gap>={args.min_gap}%, vol>={args.min_vol:,}")
    print(f"  Ramp: {args.min_ramp}+ green candles, max risk {args.max_risk_pct:.0%}")
    print()

    # Collect all trades across all R:R targets
    all_trades: list[PennyTrade] = []
    setup_count = 0
    api_calls = 0

    for _, row in filtered.iterrows():
        ticker = row["ticker"]
        date = row["date"]

        try:
            bars = get_bars_1m(ticker, date)
            api_calls += 1
        except Exception:
            continue

        if bars.empty or len(bars) < 20:
            continue

        setups = find_setups_1m(bars, min_ramp=args.min_ramp,
                                max_risk_pct=args.max_risk_pct)
        if not setups:
            continue

        # Take only the first setup per ticker-day (avoid doubling up)
        for mode in ["aggressive", "pullback"]:
            mode_setups = [s for s in setups if s["mode"] == mode]
            if not mode_setups:
                continue
            setup = mode_setups[0]  # first one
            setup_count += 1

            for rr in [1.0, 1.5, 2.0, 3.0]:
                trade = simulate_trade(bars, setup, rr_target=rr)
                if trade:
                    trade.ticker = ticker
                    trade.date = date
                    trade.gap_pct = row["gap_pct"]
                    all_trades.append(trade)

        if api_calls % 30 == 0:
            print(f"  {api_calls} tickers... {setup_count} setups")
        if api_calls % 5 == 0:
            tm.sleep(0.12)

    print(f"\nDone: {api_calls} tickers, {setup_count} setups, {len(all_trades)} trade sims")

    if not all_trades:
        print("No trades!")
        return

    trade_df = pd.DataFrame([{
        "ticker": t.ticker, "date": t.date, "gap_pct": t.gap_pct,
        "mode": t.mode, "rr": t.rr_target,
        "entry": t.entry_price, "sl": t.stop_loss, "tp": t.take_profit,
        "risk": t.risk, "result": t.result, "pnl_r": t.pnl_r, "pnl_pct": t.pnl_pct,
        "ramp_candles": t.ramp_candles, "ramp_pct": t.ramp_pct,
        "pb_candles": t.pullback_candles, "pb_depth": t.pullback_depth_pct,
        "entry_time": t.entry_time, "exit_time": t.exit_time,
    } for t in all_trades])

    trade_df["entry_hour"] = pd.to_datetime(trade_df["entry_time"]).dt.hour

    # =====================================================================
    # MAIN RESULTS TABLE
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  RESULTS BY MODE × R:R")
    print(f"{'=' * 90}")
    print(f"  {'Mode':<12} {'R:R':>4} {'Trades':>7} {'WR':>6} {'Avg R':>7} {'Avg %':>8}  {'Winners':>8} {'Losers':>8}")
    print("  " + "-" * 70)

    for mode in ["aggressive", "pullback"]:
        for rr in [1.0, 1.5, 2.0, 3.0]:
            sub = trade_df[(trade_df["mode"] == mode) & (trade_df["rr"] == rr)]
            if sub.empty:
                continue
            wins = (sub["result"] == "win").sum()
            wr = 100 * wins / len(sub)
            avg_r = sub["pnl_r"].mean()
            avg_pct = sub["pnl_pct"].mean()
            w_count = wins
            l_count = len(sub) - wins
            print(f"  {mode:<12} {rr:>4.1f} {len(sub):>7} {wr:>5.0f}% {avg_r:>+6.2f}R {avg_pct:>+7.1f}%  {w_count:>8} {l_count:>8}")

    # =====================================================================
    # TIME OF DAY (2R target)
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  TIME OF DAY (1:2 R:R)")
    print(f"{'=' * 90}")

    for mode in ["aggressive", "pullback"]:
        sub_2r = trade_df[(trade_df["mode"] == mode) & (trade_df["rr"] == 2.0)]
        if sub_2r.empty:
            continue
        print(f"\n  {mode}:")
        for hour in sorted(sub_2r["entry_hour"].unique()):
            h = sub_2r[sub_2r["entry_hour"] == hour]
            if len(h) >= 2:
                wr = 100 * (h["result"] == "win").mean()
                avg_r = h["pnl_r"].mean()
                print(f"    {hour}:00 ET: {len(h):>3} trades, {wr:>4.0f}% WR, avg {avg_r:>+.2f}R")

    # =====================================================================
    # GAP SIZE (2R target)
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  GAP SIZE EFFECT (1:2 R:R)")
    print(f"{'=' * 90}")

    for mode in ["aggressive", "pullback"]:
        sub_2r = trade_df[(trade_df["mode"] == mode) & (trade_df["rr"] == 2.0)]
        if sub_2r.empty:
            continue
        print(f"\n  {mode}:")
        for lo, hi, label in [(50, 100, "50-100%"), (100, 200, "100-200%"),
                               (200, 500, "200-500%"), (500, 99999, "500%+")]:
            g = sub_2r[(sub_2r["gap_pct"] >= lo) & (sub_2r["gap_pct"] < hi)]
            if len(g) >= 2:
                wr = 100 * (g["result"] == "win").mean()
                avg_r = g["pnl_r"].mean()
                print(f"    {label}: {len(g):>3} trades, {wr:>4.0f}% WR, avg {avg_r:>+.2f}R")

    # =====================================================================
    # MORNING-ONLY FILTER (pre-noon ET)
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  MORNING FILTER: entries before 12:00 ET only (1:2 R:R)")
    print(f"{'=' * 90}")

    for mode in ["aggressive", "pullback"]:
        sub = trade_df[(trade_df["mode"] == mode) & (trade_df["rr"] == 2.0)]
        morning = sub[sub["entry_hour"] < 12]
        afternoon = sub[sub["entry_hour"] >= 12]
        if not morning.empty:
            wr = 100 * (morning["result"] == "win").mean()
            avg_r = morning["pnl_r"].mean()
            print(f"  {mode} MORNING (<12ET): {len(morning)} trades, {wr:.0f}% WR, avg {avg_r:+.2f}R")
        if not afternoon.empty:
            wr = 100 * (afternoon["result"] == "win").mean()
            avg_r = afternoon["pnl_r"].mean()
            print(f"  {mode} AFTERNOON (>=12ET): {len(afternoon)} trades, {wr:.0f}% WR, avg {avg_r:+.2f}R")

    # =====================================================================
    # RISK AS % OF PRICE
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  RISK SIZE EFFECT (1:2 R:R, aggressive)")
    print(f"{'=' * 90}")

    sub = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()
    if not sub.empty:
        sub["risk_pct"] = sub["risk"] / sub["entry"] * 100
        for lo, hi, label in [(0, 3, "<3%"), (3, 7, "3-7%"), (7, 15, "7-15%"), (15, 100, "15%+")]:
            g = sub[(sub["risk_pct"] >= lo) & (sub["risk_pct"] < hi)]
            if len(g) >= 2:
                wr = 100 * (g["result"] == "win").mean()
                avg_r = g["pnl_r"].mean()
                print(f"  Risk {label}: {len(g)} trades, {wr:.0f}% WR, avg {avg_r:+.2f}R")

    # =====================================================================
    # INDIVIDUAL TRADES (2R aggressive, sorted by date)
    # =====================================================================
    agg_2r = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].sort_values("date")
    if not agg_2r.empty:
        print(f"\n{'=' * 90}")
        print(f"  ALL AGGRESSIVE 1:2 TRADES ({len(agg_2r)})")
        print(f"{'=' * 90}")
        print(f"  {'Date':<11} {'Ticker':<7} {'Gap%':>5} {'Entry':>8} {'SL':>8} {'Risk%':>6} {'Result':>6} {'R':>6} {'Time':>5}")
        print("  " + "-" * 70)
        for _, r in agg_2r.iterrows():
            et = pd.Timestamp(r["entry_time"]).strftime("%H:%M") if r["entry_time"] else "?"
            rpct = r["risk"] / r["entry"] * 100 if r["entry"] > 0 else 0
            print(f"  {r['date']:<11} {r['ticker']:<7} {r['gap_pct']:>+4.0f}% "
                  f"${r['entry']:>7.3f} ${r['sl']:>7.3f} {rpct:>5.1f}% "
                  f"{r['result']:>6} {r['pnl_r']:>+5.2f}R {et:>5}")

    # =====================================================================
    # SAVE
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    trade_df.to_csv(os.path.join(out_dir, "penny_bt_all.csv"), index=False)
    print(f"\n  Saved to {out_dir}/penny_bt_all.csv")


if __name__ == "__main__":
    main()
