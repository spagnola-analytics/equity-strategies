"""
Penny Gapper Runner Analysis
=============================
For each aggressive trade with candle1_low SL:
  1. Measure MFE (max favorable excursion) — how far does the trade go in R?
  2. Measure MAE (max adverse excursion) — how close to SL does it get?
  3. Test runner strategies:
     a. Fixed R:R (1R, 2R, 3R, 5R, 10R)
     b. Trailing stop: move SL to BE after +1R, then trail at 50% of max gain
     c. Volume-based exit: exit when volume drops below X% of ramp volume
     d. Higher-high trailing: exit when price fails to make new high for N bars
     e. Linear regression on volume: exit when vol slope turns negative
     f. Hybrid: take 50% at 2R, let 50% run with trailing stop
"""
from __future__ import annotations

import os
import time as tm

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


def find_ramp_and_entry(bars_rth, min_ramp=3):
    """Find first 3-candle ramp, return entry with candle1_low SL."""
    for i in range(len(bars_rth) - min_ramp):
        ramp_ok = True
        for j in range(min_ramp):
            bar = bars_rth.iloc[i + j]
            if bar["close"] <= bar["open"]:
                ramp_ok = False
                break
            if j > 0 and bar["close"] < bars_rth.iloc[i + j - 1]["close"]:
                ramp_ok = False
                break
        if ramp_ok:
            entry_idx = i + min_ramp - 1
            ramp_bars = bars_rth.iloc[i:entry_idx + 1]
            entry_price = bars_rth.iloc[entry_idx]["close"]
            sl = bars_rth.iloc[i]["low"]  # candle1_low
            risk = entry_price - sl
            if risk <= 0 or (risk / entry_price) > 0.30:
                continue
            ramp_vol = ramp_bars["volume"].sum()
            ramp_avg_vol = ramp_bars["volume"].mean()
            # Volume characteristics
            vols = ramp_bars["volume"].values
            vol_increasing = all(vols[k] >= vols[k-1] for k in range(1, len(vols)))
            vol_ratio = vols[-1] / vols[0] if vols[0] > 0 else 0
            return {
                "entry_idx": entry_idx,
                "ramp_start_idx": i,
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "ramp_vol": ramp_vol,
                "ramp_avg_vol": ramp_avg_vol,
                "vol_increasing": vol_increasing,
                "vol_ratio": vol_ratio,
            }
    return None


def measure_excursions(bars_rth, entry_idx, entry_price, sl):
    """Measure MFE/MAE in R-multiples, bar by bar."""
    risk = entry_price - sl
    if risk <= 0:
        return None

    max_price = entry_price
    min_price = entry_price
    mfe_r = 0.0  # best case in R
    mae_r = 0.0  # worst case in R (negative)
    bars_to_mfe = 0
    mfe_pct = 0.0

    price_path = []  # (bar_idx, high_r, low_r, close_r, volume)

    for j in range(entry_idx + 1, len(bars_rth)):
        bar = bars_rth.iloc[j]
        h_r = (bar["high"] - entry_price) / risk
        l_r = (bar["low"] - entry_price) / risk
        c_r = (bar["close"] - entry_price) / risk

        price_path.append({
            "bar": j - entry_idx,
            "high_r": h_r, "low_r": l_r, "close_r": c_r,
            "volume": bar["volume"],
            "timestamp": bar["timestamp"],
        })

        if bar["high"] > max_price:
            max_price = bar["high"]
            mfe_r = h_r
            bars_to_mfe = j - entry_idx
            mfe_pct = (max_price - entry_price) / entry_price * 100

        if bar["low"] < min_price:
            min_price = bar["low"]
            mae_r = l_r

    return {
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "mfe_pct": mfe_pct,
        "bars_to_mfe": bars_to_mfe,
        "price_path": price_path,
    }


def simulate_fixed_rr(price_path, sl_r=-1.0, tp_r=2.0):
    """Simple fixed SL/TP."""
    for p in price_path:
        if p["low_r"] <= sl_r:
            return sl_r
        if p["high_r"] >= tp_r:
            return tp_r
    # EOD
    return price_path[-1]["close_r"] if price_path else 0.0


def simulate_trailing_stop(price_path, sl_r=-1.0, be_trigger_r=1.0, trail_pct=0.50):
    """Move SL to BE after +1R, then trail at trail_pct of max gain."""
    current_sl_r = sl_r
    max_r = 0.0

    for p in price_path:
        # Check SL first
        if p["low_r"] <= current_sl_r:
            return current_sl_r

        # Update max
        if p["high_r"] > max_r:
            max_r = p["high_r"]

        # Move SL to BE once we hit trigger
        if max_r >= be_trigger_r:
            trail_sl = max_r * (1 - trail_pct)
            current_sl_r = max(current_sl_r, trail_sl)

    # EOD exit
    return price_path[-1]["close_r"] if price_path else 0.0


def simulate_partial_trail(price_path, sl_r=-1.0, partial_r=2.0, partial_pct=0.50,
                           trail_pct=0.40):
    """Take partial at partial_r, trail the rest."""
    current_sl_r = sl_r
    max_r = 0.0
    partial_taken = False
    partial_pnl = 0.0

    for p in price_path:
        if p["low_r"] <= current_sl_r:
            if partial_taken:
                return partial_pnl * partial_pct + current_sl_r * (1 - partial_pct)
            return current_sl_r

        if p["high_r"] > max_r:
            max_r = p["high_r"]

        # Take partial
        if not partial_taken and p["high_r"] >= partial_r:
            partial_taken = True
            partial_pnl = partial_r
            # Move SL to BE for runner
            current_sl_r = max(current_sl_r, 0.0)

        # Trail runner after partial
        if partial_taken and max_r > partial_r:
            trail_sl = max_r * (1 - trail_pct)
            current_sl_r = max(current_sl_r, trail_sl)

    # EOD
    eod_r = price_path[-1]["close_r"] if price_path else 0.0
    if partial_taken:
        return partial_pnl * partial_pct + eod_r * (1 - partial_pct)
    return eod_r


def simulate_volume_exit(price_path, ramp_avg_vol, sl_r=-1.0,
                         vol_drop_pct=0.30, min_bars=5, be_trigger_r=0.5):
    """Exit when volume drops below vol_drop_pct of ramp avg vol for min_bars bars.
    Only active after price has moved be_trigger_r in our favor."""
    current_sl_r = sl_r
    max_r = 0.0
    low_vol_count = 0

    for p in price_path:
        if p["low_r"] <= current_sl_r:
            return current_sl_r

        if p["high_r"] > max_r:
            max_r = p["high_r"]

        # Move to BE once profitable
        if max_r >= be_trigger_r:
            current_sl_r = max(current_sl_r, 0.0)

        # Track volume drying up (only check after we've been in the trade)
        if max_r >= be_trigger_r and p["bar"] > 3:
            if p["volume"] < ramp_avg_vol * vol_drop_pct:
                low_vol_count += 1
            else:
                low_vol_count = 0

            if low_vol_count >= min_bars:
                return p["close_r"]

    return price_path[-1]["close_r"] if price_path else 0.0


def simulate_higher_high_trail(price_path, sl_r=-1.0, lookback=5,
                                be_trigger_r=1.0):
    """Exit when price hasn't made a new high in 'lookback' bars."""
    current_sl_r = sl_r
    max_r = 0.0
    bars_since_new_high = 0

    for p in price_path:
        if p["low_r"] <= current_sl_r:
            return current_sl_r

        if p["high_r"] > max_r:
            max_r = p["high_r"]
            bars_since_new_high = 0
        else:
            bars_since_new_high += 1

        # Move to BE once profitable
        if max_r >= be_trigger_r:
            current_sl_r = max(current_sl_r, 0.0)
            # Exit if no new high for lookback bars
            if bars_since_new_high >= lookback:
                return p["close_r"]

    return price_path[-1]["close_r"] if price_path else 0.0


def simulate_vol_regression_trail(price_path, sl_r=-1.0, window=5,
                                   be_trigger_r=1.0):
    """Exit when linear regression slope of volume over last 'window' bars turns negative,
    but only after we're profitable."""
    current_sl_r = sl_r
    max_r = 0.0
    vol_history = []

    for p in price_path:
        if p["low_r"] <= current_sl_r:
            return current_sl_r

        if p["high_r"] > max_r:
            max_r = p["high_r"]

        if max_r >= be_trigger_r:
            current_sl_r = max(current_sl_r, 0.0)

        vol_history.append(p["volume"])

        if max_r >= be_trigger_r and len(vol_history) >= window:
            recent = vol_history[-window:]
            x = np.arange(window)
            slope = np.polyfit(x, recent, 1)[0]
            if slope < 0:
                return p["close_r"]

    return price_path[-1]["close_r"] if price_path else 0.0


def main():
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path)

    # Get aggressive trades
    agg = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()
    print(f"Analyzing {len(agg)} aggressive trades with candle1_low SL...")

    all_results = []
    all_mfe = []
    api_calls = 0

    for _, trade in agg.iterrows():
        ticker, date = trade["ticker"], trade["date"]

        try:
            bars = get_bars_1m(ticker, date)
            api_calls += 1
        except Exception:
            continue

        if bars.empty:
            continue

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            continue

        setup = find_ramp_and_entry(rth)
        if setup is None:
            continue

        exc = measure_excursions(rth, setup["entry_idx"], setup["entry_price"],
                                  setup["stop_loss"])
        if exc is None or not exc["price_path"]:
            continue

        path = exc["price_path"]
        risk = setup["risk"]
        entry = setup["entry_price"]

        all_mfe.append({
            "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
            "mfe_r": exc["mfe_r"], "mae_r": exc["mae_r"],
            "mfe_pct": exc["mfe_pct"], "bars_to_mfe": exc["bars_to_mfe"],
            "risk_pct": risk / entry * 100,
            "vol_increasing": setup["vol_increasing"],
            "vol_ratio": setup["vol_ratio"],
            "entry_hour": pd.Timestamp(trade["entry_time"]).hour if trade["entry_time"] else 0,
        })

        # Run all strategies
        strategies = {}

        # Fixed R:R
        for rr in [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]:
            strategies[f"fixed_{rr}R"] = simulate_fixed_rr(path, tp_r=rr)

        # Trailing stops
        strategies["trail_50pct_1R_trigger"] = simulate_trailing_stop(
            path, be_trigger_r=1.0, trail_pct=0.50)
        strategies["trail_40pct_1R_trigger"] = simulate_trailing_stop(
            path, be_trigger_r=1.0, trail_pct=0.40)
        strategies["trail_60pct_1R_trigger"] = simulate_trailing_stop(
            path, be_trigger_r=1.0, trail_pct=0.60)
        strategies["trail_50pct_2R_trigger"] = simulate_trailing_stop(
            path, be_trigger_r=2.0, trail_pct=0.50)

        # Partial + trail
        strategies["partial_2R_50pct_trail40"] = simulate_partial_trail(
            path, partial_r=2.0, partial_pct=0.50, trail_pct=0.40)
        strategies["partial_2R_50pct_trail50"] = simulate_partial_trail(
            path, partial_r=2.0, partial_pct=0.50, trail_pct=0.50)
        strategies["partial_3R_50pct_trail40"] = simulate_partial_trail(
            path, partial_r=3.0, partial_pct=0.50, trail_pct=0.40)
        strategies["partial_1R_50pct_trail50"] = simulate_partial_trail(
            path, partial_r=1.0, partial_pct=0.50, trail_pct=0.50)

        # Volume-based exits
        strategies["vol_exit_30pct_5bar"] = simulate_volume_exit(
            path, setup["ramp_avg_vol"], vol_drop_pct=0.30, min_bars=5)
        strategies["vol_exit_50pct_3bar"] = simulate_volume_exit(
            path, setup["ramp_avg_vol"], vol_drop_pct=0.50, min_bars=3)

        # Higher-high trailing
        strategies["hh_trail_5bar"] = simulate_higher_high_trail(
            path, lookback=5, be_trigger_r=1.0)
        strategies["hh_trail_10bar"] = simulate_higher_high_trail(
            path, lookback=10, be_trigger_r=1.0)
        strategies["hh_trail_15bar"] = simulate_higher_high_trail(
            path, lookback=15, be_trigger_r=1.0)

        # Volume regression
        strategies["vol_reg_5bar"] = simulate_vol_regression_trail(
            path, window=5, be_trigger_r=1.0)
        strategies["vol_reg_10bar"] = simulate_vol_regression_trail(
            path, window=10, be_trigger_r=1.0)

        for strat_name, pnl_r in strategies.items():
            all_results.append({
                "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
                "strategy": strat_name, "pnl_r": pnl_r,
                "vol_increasing": setup["vol_increasing"],
                "vol_ratio": setup["vol_ratio"],
                "entry_hour": pd.Timestamp(trade["entry_time"]).hour if trade["entry_time"] else 0,
            })

        if api_calls % 20 == 0:
            print(f"  {api_calls}/{len(agg)} processed...")
        if api_calls % 5 == 0:
            tm.sleep(0.12)

    print(f"\nProcessed {api_calls} trades, {len(all_results)} strategy sims")

    mfe_df = pd.DataFrame(all_mfe)
    res_df = pd.DataFrame(all_results)

    # =====================================================================
    # PART 1: MFE/MAE DISTRIBUTION
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 1: MAX FAVORABLE EXCURSION (MFE) — How far do winners run?")
    print(f"{'=' * 90}")

    print(f"\n  MFE Distribution (in R-multiples from candle1_low SL):")
    print(f"  Total trades: {len(mfe_df)}")
    for threshold in [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]:
        count = (mfe_df["mfe_r"] >= threshold).sum()
        pct = count / len(mfe_df) * 100
        avg_mfe_pct = mfe_df[mfe_df["mfe_r"] >= threshold]["mfe_pct"].mean() if count > 0 else 0
        print(f"    MFE >= {threshold:>2}R: {count:>3} trades ({pct:>5.1f}%) — avg {avg_mfe_pct:.0f}% gain at peak")

    print(f"\n  MFE Stats:")
    print(f"    Mean MFE:   {mfe_df['mfe_r'].mean():.1f}R ({mfe_df['mfe_pct'].mean():.0f}%)")
    print(f"    Median MFE: {mfe_df['mfe_r'].median():.1f}R ({mfe_df['mfe_pct'].median():.0f}%)")
    print(f"    P75 MFE:    {mfe_df['mfe_r'].quantile(0.75):.1f}R")
    print(f"    P90 MFE:    {mfe_df['mfe_r'].quantile(0.90):.1f}R")
    print(f"    Max MFE:    {mfe_df['mfe_r'].max():.1f}R ({mfe_df['mfe_pct'].max():.0f}%)")

    print(f"\n  MAE Stats (worst drawdown before recovery):")
    print(f"    Mean MAE:   {mfe_df['mae_r'].mean():.2f}R")
    print(f"    Median MAE: {mfe_df['mae_r'].median():.2f}R")
    print(f"    % that hit SL (MAE <= -1R): {(mfe_df['mae_r'] <= -1.0).mean()*100:.0f}%")

    print(f"\n  Bars to MFE:")
    print(f"    Mean: {mfe_df['bars_to_mfe'].mean():.0f} bars ({mfe_df['bars_to_mfe'].mean():.0f} min)")
    print(f"    Median: {mfe_df['bars_to_mfe'].median():.0f} bars")

    # MFE by characteristics
    print(f"\n  MFE by volume characteristics:")
    for label, mask in [
        ("Vol increasing", mfe_df["vol_increasing"] == True),
        ("Vol NOT increasing", mfe_df["vol_increasing"] == False),
        ("Vol ratio >= 1.5x", mfe_df["vol_ratio"] >= 1.5),
        ("Vol ratio < 1.5x", mfe_df["vol_ratio"] < 1.5),
    ]:
        sub = mfe_df[mask]
        if len(sub) >= 3:
            print(f"    {label}: {len(sub)} trades, mean MFE {sub['mfe_r'].mean():.1f}R, "
                  f"median {sub['mfe_r'].median():.1f}R, "
                  f"% >= 5R: {(sub['mfe_r'] >= 5).mean()*100:.0f}%")

    print(f"\n  MFE by gap size:")
    for lo, hi, label in [(50, 100, "50-100%"), (100, 200, "100-200%"),
                           (200, 500, "200-500%"), (500, 99999, "500%+")]:
        sub = mfe_df[(mfe_df["gap_pct"] >= lo) & (mfe_df["gap_pct"] < hi)]
        if len(sub) >= 3:
            print(f"    {label}: {len(sub)} trades, mean MFE {sub['mfe_r'].mean():.1f}R, "
                  f"median {sub['mfe_r'].median():.1f}R, "
                  f"% >= 5R: {(sub['mfe_r'] >= 5).mean()*100:.0f}%")

    # =====================================================================
    # PART 2: STRATEGY COMPARISON
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 2: STRATEGY COMPARISON — ALL TRADES")
    print(f"{'=' * 90}")

    print(f"\n  {'Strategy':<35} {'Trades':>6} {'WR':>6} {'AvgR':>7} {'MedR':>7} {'CumR':>8} {'Best':>7} {'P90':>7}")
    print("  " + "-" * 85)

    strat_summary = []
    for strat in sorted(res_df["strategy"].unique()):
        sub = res_df[res_df["strategy"] == strat]
        wr = (sub["pnl_r"] > 0).mean() * 100
        avg = sub["pnl_r"].mean()
        med = sub["pnl_r"].median()
        cum = sub["pnl_r"].sum()
        best = sub["pnl_r"].max()
        p90 = sub["pnl_r"].quantile(0.90)
        strat_summary.append({"strat": strat, "wr": wr, "avg": avg, "cum": cum})
        print(f"  {strat:<35} {len(sub):>6} {wr:>5.0f}% {avg:>+6.2f}R {med:>+6.2f}R "
              f"{cum:>+7.1f}R {best:>+6.1f}R {p90:>+6.1f}R")

    # =====================================================================
    # PART 3: VOLUME FILTER OVERLAY
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 3: TOP STRATEGIES + VOLUME FILTER")
    print(f"{'=' * 90}")

    # Find top 5 strategies
    top_strats = sorted(strat_summary, key=lambda x: x["cum"], reverse=True)[:8]
    top_names = [s["strat"] for s in top_strats]

    for vol_filter_label, vol_mask in [
        ("All trades", res_df["ticker"].notna()),  # all
        ("Vol ratio >= 1.5x", res_df["vol_ratio"] >= 1.5),
        ("Vol increasing", res_df["vol_increasing"] == True),
        ("Morning (<11 ET)", res_df["entry_hour"] < 11),
        ("Gap >= 100%", res_df["gap_pct"] >= 100),
        ("Vol incr + Gap >= 100%", (res_df["vol_increasing"] == True) & (res_df["gap_pct"] >= 100)),
    ]:
        filtered = res_df[vol_mask]
        if len(filtered) < 20:
            continue
        n_trades = len(filtered[filtered["strategy"] == top_names[0]])

        print(f"\n  --- {vol_filter_label} ({n_trades} trades) ---")
        print(f"  {'Strategy':<35} {'WR':>6} {'AvgR':>7} {'CumR':>8}")
        print("  " + "-" * 55)

        for strat in top_names:
            sub = filtered[filtered["strategy"] == strat]
            if sub.empty:
                continue
            wr = (sub["pnl_r"] > 0).mean() * 100
            avg = sub["pnl_r"].mean()
            cum = sub["pnl_r"].sum()
            print(f"  {strat:<35} {wr:>5.0f}% {avg:>+6.2f}R {cum:>+7.1f}R")

    # =====================================================================
    # PART 4: DISTRIBUTION OF RETURNS — best strategies
    # =====================================================================
    print(f"\n{'=' * 90}")
    print("  PART 4: RETURN DISTRIBUTION — TOP STRATEGIES")
    print(f"{'=' * 90}")

    for strat in top_names[:4]:
        sub = res_df[res_df["strategy"] == strat]["pnl_r"]
        print(f"\n  {strat}:")
        bins = [(-999, -0.5), (-0.5, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 999)]
        for lo, hi in bins:
            count = ((sub >= lo) & (sub < hi)).sum()
            pct = count / len(sub) * 100
            bar = "#" * int(pct / 2)
            label = f"{lo:+.0f} to {hi:+.0f}R" if hi < 999 else f"{lo:+.0f}R+"
            print(f"    {label:>12}: {count:>3} ({pct:>5.1f}%) {bar}")

    # =====================================================================
    # CHARTS
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # MFE histogram
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes[0, 0]
    ax.hist(mfe_df["mfe_r"], bins=50, color="#26a69a", edgecolor="white", alpha=0.8)
    ax.axvline(x=mfe_df["mfe_r"].median(), color="red", linestyle="--", label=f"Median: {mfe_df['mfe_r'].median():.1f}R")
    ax.axvline(x=mfe_df["mfe_r"].mean(), color="blue", linestyle="--", label=f"Mean: {mfe_df['mfe_r'].mean():.1f}R")
    ax.set_xlabel("MFE (R-multiples)")
    ax.set_ylabel("Count")
    ax.set_title("Max Favorable Excursion Distribution")
    ax.legend()

    ax = axes[0, 1]
    ax.hist(mfe_df["mfe_pct"], bins=50, color="#FF9800", edgecolor="white", alpha=0.8)
    ax.set_xlabel("MFE (%)")
    ax.set_ylabel("Count")
    ax.set_title("Max Favorable Excursion (% from entry)")

    # Strategy comparison bar chart
    ax = axes[1, 0]
    strat_names = [s["strat"].replace("_", "\n") for s in top_strats[:8]]
    strat_cums = [s["cum"] for s in top_strats[:8]]
    colors = ["#26a69a" if c > 0 else "#ef5350" for c in strat_cums]
    ax.barh(range(len(strat_names)), strat_cums, color=colors, edgecolor="white")
    ax.set_yticks(range(len(strat_names)))
    ax.set_yticklabels(strat_names, fontsize=8)
    ax.set_xlabel("Cumulative R")
    ax.set_title("Top Strategies by Cumulative R")
    ax.axvline(x=0, color="black", linewidth=0.5)

    # MFE vs MAE scatter
    ax = axes[1, 1]
    colors_scatter = ["#26a69a" if m > 0 else "#ef5350" for m in mfe_df["mfe_r"] - abs(mfe_df["mae_r"])]
    ax.scatter(mfe_df["mae_r"], mfe_df["mfe_r"], c=colors_scatter, alpha=0.6, s=40)
    ax.set_xlabel("MAE (R-multiples, worst drawdown)")
    ax.set_ylabel("MFE (R-multiples, best gain)")
    ax.set_title("MFE vs MAE — Trade Quality")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.axline((0, 0), slope=-1, color="gray", linestyle="--", alpha=0.3, label="MFE = -MAE")
    ax.legend()

    plt.suptitle("Penny Gapper Runner Analysis — Candle1 SL", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "penny_runner_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved: {out_dir}/penny_runner_analysis.png")

    # Save data
    mfe_df.to_csv(os.path.join(out_dir, "penny_mfe_data.csv"), index=False)
    res_df.to_csv(os.path.join(out_dir, "penny_runner_strategies.csv"), index=False)
    print(f"  Saved: {out_dir}/penny_mfe_data.csv")
    print(f"  Saved: {out_dir}/penny_runner_strategies.csv")


if __name__ == "__main__":
    main()
