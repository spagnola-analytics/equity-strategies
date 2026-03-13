"""
Penny Gapper Pattern Deep-Dive
==============================
Loads the backtest results, fetches raw 1m candles for the best/worst trades,
and prints detailed candle-by-candle breakdowns to find SL/entry patterns.
"""
from __future__ import annotations

import os
import time as tm
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()


def get_bars_1m(ticker: str, date: str) -> pd.DataFrame:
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


def print_candle_strip(bars_rth, entry_idx, entry_price, sl, tp, n_before=3, n_after=15):
    """Print a strip of candles around entry with SL/TP markers."""
    start = max(0, entry_idx - n_before)
    end = min(len(bars_rth), entry_idx + n_after + 1)

    print(f"    {'Time':>8}  {'Open':>8} {'High':>8} {'Low':>8} {'Close':>8} {'Vol':>10} {'Bar':>5} {'Notes'}")
    print(f"    {'':>8}  {'':>8} {'':>8} {'':>8} {'':>8} {'':>10} {'':>5} {'SL=' + f'${sl:.4f}  TP=${tp:.4f}  Entry=${entry_price:.4f}'}")
    print("    " + "-" * 90)

    for i in range(start, end):
        bar = bars_rth.iloc[i]
        ts_str = bar["timestamp"].strftime("%H:%M")
        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        is_green = c > o
        bar_char = "+" if is_green else "-"
        body_pct = abs(c - o) / o * 100 if o > 0 else 0

        notes = []
        if i == entry_idx:
            notes.append("<<< ENTRY")
        if i > entry_idx:
            if l <= sl:
                notes.append("SL HIT")
            if h >= tp:
                notes.append("TP HIT")
        if i < entry_idx:
            notes.append(f"ramp" if is_green else "")

        # Wick analysis
        if o > 0:
            upper_wick = (h - max(o, c)) / o * 100
            lower_wick = (min(o, c) - l) / o * 100
            if lower_wick > body_pct and lower_wick > 1.0:
                notes.append(f"long_lower_wick({lower_wick:.1f}%)")
            if upper_wick > body_pct and upper_wick > 1.0:
                notes.append(f"long_upper_wick({upper_wick:.1f}%)")

        notes_str = " ".join(notes)
        marker = ">>>" if i == entry_idx else "   "
        print(f"  {marker} {ts_str:>5}  ${o:>7.4f} ${h:>7.4f} ${l:>7.4f} ${c:>7.4f} {int(v):>10,} {bar_char:>5} {notes_str}")


def analyze_ramp_characteristics(bars_rth, entry_idx, min_ramp=3):
    """Measure detailed ramp characteristics before entry."""
    ramp_start = max(0, entry_idx - min_ramp + 1)  # aggressive mode
    ramp_bars = bars_rth.iloc[ramp_start:entry_idx + 1]

    if len(ramp_bars) < 2:
        return {}

    # Volume progression
    vols = ramp_bars["volume"].values
    vol_increasing = all(vols[i] >= vols[i-1] for i in range(1, len(vols)))
    vol_ratio_last_first = vols[-1] / vols[0] if vols[0] > 0 else 0

    # Body size progression
    bodies = abs(ramp_bars["close"] - ramp_bars["open"]).values
    body_increasing = all(bodies[i] >= bodies[i-1] * 0.5 for i in range(1, len(bodies)))

    # Wick ratios (lower wick / body)
    lower_wicks = (ramp_bars[["open", "close"]].min(axis=1) - ramp_bars["low"]).values
    wick_body_ratios = lower_wicks / np.maximum(bodies, 0.0001)

    # Total ramp move
    ramp_low = ramp_bars["low"].min()
    ramp_high = ramp_bars["high"].max()
    ramp_open = ramp_bars.iloc[0]["open"]
    ramp_close = ramp_bars.iloc[-1]["close"]
    total_move_pct = (ramp_close - ramp_open) / ramp_open * 100 if ramp_open > 0 else 0

    # Consecutive closes check
    closes = ramp_bars["close"].values
    all_higher_closes = all(closes[i] > closes[i-1] for i in range(1, len(closes)))

    # Gap between candles (does next candle open above prior close?)
    candle_gaps = []
    for j in range(1, len(ramp_bars)):
        gap = ramp_bars.iloc[j]["open"] - ramp_bars.iloc[j-1]["close"]
        candle_gaps.append(gap)
    avg_candle_gap = np.mean(candle_gaps) if candle_gaps else 0

    return {
        "vol_increasing": vol_increasing,
        "vol_ratio": vol_ratio_last_first,
        "body_increasing": body_increasing,
        "avg_lower_wick_ratio": np.mean(wick_body_ratios),
        "total_move_pct": total_move_pct,
        "all_higher_closes": all_higher_closes,
        "avg_candle_gap": avg_candle_gap,
        "ramp_low": ramp_low,
        "ramp_high": ramp_high,
        "last_body_pct": bodies[-1] / ramp_open * 100 if ramp_open > 0 else 0,
        "first_body_pct": bodies[0] / ramp_open * 100 if ramp_open > 0 else 0,
    }


def find_entry_idx(bars_rth, entry_time_str):
    """Find the bar index matching entry time."""
    entry_time = pd.Timestamp(entry_time_str)
    # Match by minute
    for i, row in bars_rth.iterrows():
        ts = row["timestamp"]
        if ts.hour == entry_time.hour and ts.minute == entry_time.minute:
            return i
    # Fallback: closest
    for i, row in bars_rth.iterrows():
        if row["timestamp"] >= entry_time:
            return i
    return None


def compute_alternative_sls(bars_rth, entry_idx, entry_price, min_ramp=3):
    """Compute multiple SL placements for comparison."""
    ramp_start = max(0, entry_idx - min_ramp + 1)
    ramp_bars = bars_rth.iloc[ramp_start:entry_idx + 1]
    last_bar = bars_rth.iloc[entry_idx]

    sls = {}

    # 1. Current: last candle low
    sls["candle3_low"] = last_bar["low"]

    # 2. Middle of last candle body
    body_mid = (last_bar["open"] + last_bar["close"]) / 2
    sls["candle3_body_mid"] = min(last_bar["open"], last_bar["close"]) + abs(last_bar["close"] - last_bar["open"]) * 0.5
    # Actually for long: SL below the midpoint of the candle body
    sls["candle3_body_mid"] = (min(last_bar["open"], last_bar["close"]) + max(last_bar["open"], last_bar["close"])) / 2

    # 3. Second candle low (wider SL)
    if entry_idx >= 1:
        sls["candle2_low"] = bars_rth.iloc[entry_idx - 1]["low"]
    else:
        sls["candle2_low"] = last_bar["low"]

    # 4. Ramp low (widest)
    sls["ramp_low"] = ramp_bars["low"].min()

    # 5. Fib 50% retracement (entry to ramp low)
    ramp_low = ramp_bars["low"].min()
    fib_50 = entry_price - 0.50 * (entry_price - ramp_low)
    sls["fib_50"] = fib_50

    # 6. Fib 61.8% retracement
    fib_618 = entry_price - 0.618 * (entry_price - ramp_low)
    sls["fib_618"] = fib_618

    # 7. First candle low
    sls["candle1_low"] = ramp_bars.iloc[0]["low"]

    return sls


def simulate_with_sl(bars_rth, entry_idx, entry_price, sl, rr_target):
    """Quick sim: returns result, exit_price, bars_to_exit."""
    risk = entry_price - sl
    if risk <= 0:
        return None, None, None
    tp = entry_price + risk * rr_target

    for j in range(entry_idx + 1, len(bars_rth)):
        bar = bars_rth.iloc[j]
        if bar["low"] <= sl:
            return "loss", sl, j - entry_idx
        if bar["high"] >= tp:
            return "win", tp, j - entry_idx

    # EOD
    last = bars_rth.iloc[-1]
    result = "win" if last["close"] > entry_price else "loss"
    return result, last["close"], len(bars_rth) - entry_idx - 1


def main():
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    if not os.path.exists(csv_path):
        print("Run penny_gapper_backtest.py first")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} trade simulations")

    # Focus on aggressive 2R trades (the core setup)
    agg = df[(df["mode"] == "aggressive") & (df["rr"] == 2.0)].copy()
    pb = df[(df["mode"] == "pullback") & (df["rr"] == 2.0)].copy()

    print(f"\nAggressive 2R: {len(agg)} trades, {(agg['result']=='win').mean()*100:.0f}% WR")
    print(f"Pullback 2R: {len(pb)} trades, {(pb['result']=='win').mean()*100:.0f}% WR")

    # =====================================================================
    # PART 1: Fetch candle data for sample trades and analyze
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 1: DETAILED CANDLE ANALYSIS — AGGRESSIVE MODE")
    print(f"{'=' * 90}")

    # Pick winners and losers
    winners = agg[agg["result"] == "win"].copy()
    losers = agg[agg["result"] == "loss"].copy()

    print(f"\n  Winners: {len(winners)}, Losers: {len(losers)}")

    # Sample up to 8 winners and 8 losers
    n_sample = min(8, len(winners), len(losers))
    if n_sample == 0:
        print("Not enough trades to analyze")
        return

    sample_w = winners.sample(n=min(8, len(winners)), random_state=42)
    sample_l = losers.sample(n=min(8, len(losers)), random_state=42)

    # Also grab the biggest winners/losers by pnl_r
    if len(winners) >= 3:
        best_wins = winners.nlargest(3, "pnl_r")
        sample_w = pd.concat([best_wins, sample_w]).drop_duplicates(subset=["ticker", "date"])

    # Fetch candles and analyze each
    all_ramp_stats_w = []
    all_ramp_stats_l = []
    all_sl_results = []

    print(f"\n  --- TOP WINNERS ---")
    api_calls = 0
    for idx, (_, trade) in enumerate(sample_w.head(6).iterrows()):
        ticker, date = trade["ticker"], trade["date"]
        print(f"\n  [{idx+1}] {ticker} on {date} — gap {trade['gap_pct']:+.0f}% | "
              f"entry ${trade['entry']:.4f} | SL ${trade['sl']:.4f} | "
              f"risk {trade['risk']/trade['entry']*100:.1f}% | result: {trade['pnl_r']:+.2f}R")

        bars = get_bars_1m(ticker, date)
        api_calls += 1
        if bars.empty:
            print("    (no bars)")
            continue

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if rth.empty:
            continue

        entry_idx = find_entry_idx(rth, trade["entry_time"])
        if entry_idx is None:
            print("    (couldn't match entry time)")
            continue

        risk = trade["entry"] - trade["sl"]
        tp = trade["entry"] + risk * 2.0
        print_candle_strip(rth, entry_idx, trade["entry"], trade["sl"], tp, n_before=3, n_after=12)

        stats = analyze_ramp_characteristics(rth, entry_idx)
        if stats:
            all_ramp_stats_w.append(stats)
            print(f"    Ramp: {stats['total_move_pct']:.1f}% move, vol_incr={stats['vol_increasing']}, "
                  f"vol_ratio={stats['vol_ratio']:.1f}x, avg_wick_ratio={stats['avg_lower_wick_ratio']:.2f}, "
                  f"body_incr={stats['body_increasing']}")

        # Test alternative SLs
        alt_sls = compute_alternative_sls(rth, entry_idx, trade["entry"])
        for sl_name, sl_val in alt_sls.items():
            for rr in [2.0, 3.0]:
                result, ep, bars_to = simulate_with_sl(rth, entry_idx, trade["entry"], sl_val, rr)
                if result:
                    all_sl_results.append({
                        "ticker": ticker, "date": date, "trade_type": "winner_orig",
                        "sl_method": sl_name, "rr": rr,
                        "sl_val": sl_val, "risk_pct": (trade["entry"] - sl_val) / trade["entry"] * 100,
                        "result": result, "bars_to_exit": bars_to,
                    })

        if api_calls % 5 == 0:
            tm.sleep(0.12)

    print(f"\n  --- TOP LOSERS ---")
    for idx, (_, trade) in enumerate(sample_l.head(6).iterrows()):
        ticker, date = trade["ticker"], trade["date"]
        print(f"\n  [{idx+1}] {ticker} on {date} — gap {trade['gap_pct']:+.0f}% | "
              f"entry ${trade['entry']:.4f} | SL ${trade['sl']:.4f} | "
              f"risk {trade['risk']/trade['entry']*100:.1f}% | result: {trade['pnl_r']:+.2f}R")

        bars = get_bars_1m(ticker, date)
        api_calls += 1
        if bars.empty:
            print("    (no bars)")
            continue

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if rth.empty:
            continue

        entry_idx = find_entry_idx(rth, trade["entry_time"])
        if entry_idx is None:
            print("    (couldn't match entry time)")
            continue

        risk = trade["entry"] - trade["sl"]
        tp = trade["entry"] + risk * 2.0
        print_candle_strip(rth, entry_idx, trade["entry"], trade["sl"], tp, n_before=3, n_after=12)

        stats = analyze_ramp_characteristics(rth, entry_idx)
        if stats:
            all_ramp_stats_l.append(stats)
            print(f"    Ramp: {stats['total_move_pct']:.1f}% move, vol_incr={stats['vol_increasing']}, "
                  f"vol_ratio={stats['vol_ratio']:.1f}x, avg_wick_ratio={stats['avg_lower_wick_ratio']:.2f}, "
                  f"body_incr={stats['body_increasing']}")

        # Test alternative SLs
        alt_sls = compute_alternative_sls(rth, entry_idx, trade["entry"])
        for sl_name, sl_val in alt_sls.items():
            for rr in [2.0, 3.0]:
                result, ep, bars_to = simulate_with_sl(rth, entry_idx, trade["entry"], sl_val, rr)
                if result:
                    all_sl_results.append({
                        "ticker": ticker, "date": date, "trade_type": "loser_orig",
                        "sl_method": sl_name, "rr": rr,
                        "sl_val": sl_val, "risk_pct": (trade["entry"] - sl_val) / trade["entry"] * 100,
                        "result": result, "bars_to_exit": bars_to,
                    })

        if api_calls % 5 == 0:
            tm.sleep(0.12)

    # =====================================================================
    # PART 2: PATTERN COMPARISON — WINNERS VS LOSERS
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 2: RAMP CHARACTERISTICS — WINNERS VS LOSERS")
    print(f"{'=' * 90}")

    if all_ramp_stats_w and all_ramp_stats_l:
        wdf = pd.DataFrame(all_ramp_stats_w)
        ldf = pd.DataFrame(all_ramp_stats_l)

        metrics = ["total_move_pct", "vol_increasing", "vol_ratio",
                    "avg_lower_wick_ratio", "body_increasing",
                    "last_body_pct", "first_body_pct"]

        print(f"\n  {'Metric':<25} {'Winners':>12} {'Losers':>12} {'Diff':>10}")
        print("  " + "-" * 60)
        for m in metrics:
            if m in wdf.columns and m in ldf.columns:
                w_val = wdf[m].mean()
                l_val = ldf[m].mean()
                diff = w_val - l_val
                if isinstance(w_val, (bool, np.bool_)):
                    print(f"  {m:<25} {w_val*100:>10.0f}% {l_val*100:>10.0f}% {diff*100:>+9.0f}%")
                else:
                    print(f"  {m:<25} {w_val:>12.2f} {l_val:>12.2f} {diff:>+10.2f}")

    # =====================================================================
    # PART 3: ALTERNATIVE SL COMPARISON
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 3: ALTERNATIVE SL METHODS — ON SAMPLE TRADES")
    print(f"{'=' * 90}")

    if all_sl_results:
        sl_df = pd.DataFrame(all_sl_results)

        for rr in [2.0, 3.0]:
            sub = sl_df[sl_df["rr"] == rr]
            if sub.empty:
                continue
            print(f"\n  R:R = {rr}")
            print(f"  {'SL Method':<20} {'Trades':>7} {'WR':>6} {'Avg Risk%':>10} {'Notes'}")
            print("  " + "-" * 60)

            for sl_name in ["candle3_low", "candle3_body_mid", "candle2_low", "ramp_low",
                            "fib_50", "fib_618", "candle1_low"]:
                g = sub[sub["sl_method"] == sl_name]
                if g.empty:
                    continue
                wr = (g["result"] == "win").mean() * 100
                avg_risk = g["risk_pct"].mean()
                count = len(g)

                # Expected value: WR * rr - (1-WR) * 1
                ev = (wr/100) * rr - (1 - wr/100) * 1.0
                print(f"  {sl_name:<20} {count:>7} {wr:>5.0f}% {avg_risk:>9.1f}%    EV={ev:+.2f}R")

    # =====================================================================
    # PART 4: FULL BACKTEST — ALL AGGRESSIVE TRADES WITH EACH SL METHOD
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 4: FULL SL COMPARISON — ALL AGGRESSIVE TRADES")
    print(f"{'=' * 90}")
    print("  Fetching 1m bars for ALL aggressive trades...")

    full_results = []
    total = len(agg)
    fetched = 0

    for _, trade in agg.iterrows():
        ticker, date = trade["ticker"], trade["date"]

        try:
            bars = get_bars_1m(ticker, date)
            fetched += 1
        except Exception:
            continue

        if bars.empty:
            continue

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if rth.empty or len(rth) < 10:
            continue

        entry_idx = find_entry_idx(rth, trade["entry_time"])
        if entry_idx is None or entry_idx < 2:
            continue

        entry_price = trade["entry"]
        alt_sls = compute_alternative_sls(rth, entry_idx, entry_price)

        for sl_name, sl_val in alt_sls.items():
            if sl_val >= entry_price or sl_val <= 0:
                continue
            for rr in [1.5, 2.0, 3.0]:
                result, ep, bars_to = simulate_with_sl(rth, entry_idx, entry_price, sl_val, rr)
                if result:
                    risk_pct = (entry_price - sl_val) / entry_price * 100
                    pnl_r = rr if result == "win" else -1.0
                    if ep and ep != sl_val and result == "loss":
                        # EOD exit
                        pnl_r = (ep - entry_price) / (entry_price - sl_val)

                    full_results.append({
                        "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
                        "sl_method": sl_name, "rr": rr,
                        "risk_pct": risk_pct,
                        "result": result, "pnl_r": pnl_r,
                        "entry_hour": pd.Timestamp(trade["entry_time"]).hour if trade["entry_time"] else 0,
                    })

        if fetched % 20 == 0:
            print(f"    {fetched}/{total} tickers processed...")
        if fetched % 5 == 0:
            tm.sleep(0.12)

    print(f"\n  Processed {fetched} tickers, {len(full_results)} simulations")

    if full_results:
        fdf = pd.DataFrame(full_results)

        for rr in [1.5, 2.0, 3.0]:
            sub = fdf[fdf["rr"] == rr]
            if sub.empty:
                continue

            print(f"\n  === R:R = {rr} (all aggressive trades) ===")
            print(f"  {'SL Method':<20} {'Trades':>7} {'WR':>6} {'Avg Risk%':>10} {'EV/trade':>10} {'CumR':>8}")
            print("  " + "-" * 65)

            for sl_name in ["candle3_low", "candle3_body_mid", "candle2_low",
                            "candle1_low", "ramp_low", "fib_50", "fib_618"]:
                g = sub[sub["sl_method"] == sl_name]
                if g.empty:
                    continue
                wr = (g["result"] == "win").mean() * 100
                avg_risk = g["risk_pct"].mean()
                avg_r = g["pnl_r"].mean()
                cum_r = g["pnl_r"].sum()
                count = len(g)
                print(f"  {sl_name:<20} {count:>7} {wr:>5.0f}% {avg_risk:>9.1f}%   {avg_r:>+7.2f}R {cum_r:>+7.1f}R")

        # Morning only filter
        print(f"\n  === MORNING ONLY (<11 ET) at 2R ===")
        sub = fdf[(fdf["rr"] == 2.0) & (fdf["entry_hour"] < 11)]
        if not sub.empty:
            print(f"  {'SL Method':<20} {'Trades':>7} {'WR':>6} {'Avg Risk%':>10} {'EV/trade':>10} {'CumR':>8}")
            print("  " + "-" * 65)
            for sl_name in ["candle3_low", "candle3_body_mid", "candle2_low",
                            "candle1_low", "ramp_low", "fib_50", "fib_618"]:
                g = sub[sub["sl_method"] == sl_name]
                if g.empty:
                    continue
                wr = (g["result"] == "win").mean() * 100
                avg_risk = g["risk_pct"].mean()
                avg_r = g["pnl_r"].mean()
                cum_r = g["pnl_r"].sum()
                count = len(g)
                print(f"  {sl_name:<20} {count:>7} {wr:>5.0f}% {avg_risk:>9.1f}%   {avg_r:>+7.2f}R {cum_r:>+7.1f}R")

        # High gap filter
        print(f"\n  === HIGH GAP (>=200%) at 2R ===")
        sub = fdf[(fdf["rr"] == 2.0) & (fdf["gap_pct"] >= 200)]
        if not sub.empty:
            print(f"  {'SL Method':<20} {'Trades':>7} {'WR':>6} {'EV/trade':>10} {'CumR':>8}")
            print("  " + "-" * 55)
            for sl_name in ["candle3_low", "candle3_body_mid", "candle2_low",
                            "candle1_low", "ramp_low", "fib_50", "fib_618"]:
                g = sub[sub["sl_method"] == sl_name]
                if g.empty:
                    continue
                wr = (g["result"] == "win").mean() * 100
                avg_r = g["pnl_r"].mean()
                cum_r = g["pnl_r"].sum()
                count = len(g)
                print(f"  {sl_name:<20} {count:>7} {wr:>5.0f}%    {avg_r:>+7.2f}R {cum_r:>+7.1f}R")

    # Save full results
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    if full_results:
        pd.DataFrame(full_results).to_csv(os.path.join(out_dir, "penny_sl_comparison.csv"), index=False)
        print(f"\n  Saved: {out_dir}/penny_sl_comparison.csv")


if __name__ == "__main__":
    main()
