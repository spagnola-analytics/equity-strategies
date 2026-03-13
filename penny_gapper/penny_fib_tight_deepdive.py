"""
Penny Gapper — candle1+fib_tight Deep Dive & Runner Overlay Analysis
======================================================================
The #1 strategy from grid testing: 566 trades, +109.9R, 62% WR, -0.7R DD.

This script provides:
  1. Time-of-day performance breakdown (30-min bins)
  2. Scaling analysis (position sizing, compounding, kelly criterion)
  3. Win/loss pattern analysis with trade visualization
  4. Runner overlay tests:
     a) 70/30 split: 70% fib_tight + 30% TSL
     b) Conditional runner: fib_tight base, switch to TSL on high-vol setups
     c) 4th layer holdback: add a runner layer to the fib ratchet
  5. Slippage sensitivity analysis
  6. Per-bin and per-month heatmaps
"""
from __future__ import annotations

import os
import sys
import time as tm_mod

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"
RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()

CACHE_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "bar_cache")
_session = requests.Session()


def get_bars_1m_cached(ticker, date):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{ticker}_{date}.parquet")
    if os.path.exists(cache_file):
        return pd.read_parquet(cache_file)
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{date}/{date}"
    r = _session.get(url, params={
        "adjusted": "true", "sort": "asc", "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    if r.status_code != 200:
        return pd.DataFrame()
    data = r.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        pd.DataFrame().to_parquet(cache_file, index=False)
        return pd.DataFrame()
    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz="US/Eastern")
        rows.append({"timestamp": ts, "open": bar["o"], "high": bar["h"],
                     "low": bar["l"], "close": bar["c"], "volume": bar.get("v", 0)})
    df = pd.DataFrame(rows)
    df.to_parquet(cache_file, index=False)
    return df


def find_ramp_and_entry(bars_rth, min_ramp=3):
    for i in range(len(bars_rth) - min_ramp):
        ramp_ok = True
        for j in range(min_ramp):
            bar = bars_rth.iloc[i + j]
            if bar["close"] <= bar["open"]:
                ramp_ok = False; break
            if j > 0 and bar["close"] < bars_rth.iloc[i + j - 1]["close"]:
                ramp_ok = False; break
        if ramp_ok:
            entry_idx = i + min_ramp - 1
            ramp_bars = bars_rth.iloc[i:entry_idx + 1]
            entry_price = bars_rth.iloc[entry_idx]["close"]
            sl = bars_rth.iloc[i]["low"]
            risk = entry_price - sl
            if risk <= 0 or (risk / entry_price) > 0.30:
                continue
            vols = ramp_bars["volume"].values
            vol_increasing = all(vols[k] >= vols[k - 1] for k in range(1, len(vols)))
            pre_bar = bars_rth.iloc[max(0, i - 1)]
            return {
                "entry_idx": entry_idx, "ramp_start_idx": i,
                "entry_price": entry_price, "stop_loss": sl,
                "risk": risk, "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
                "ramp_total_vol": ramp_bars["volume"].sum(),
                "pre_ramp_vol": pre_bar["volume"],
                "vol_spike": ramp_bars["volume"].sum() / pre_bar["volume"] if pre_bar["volume"] > 0 else 0,
            }
    return None


# =====================================================================
# EXIT STRATEGIES
# =====================================================================
def sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                     fib_levels, allocs, ratchet_mode="next_level"):
    risk = entry - sl
    if risk <= 0:
        return 0.0, []
    highest = entry
    layers = [{"fib": f, "alloc": a, "sl": sl, "active": True, "pnl_r": 0.0, "exit_bar": None}
              for f, a in zip(fib_levels, allocs)]
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["high"] > highest:
            highest = b["high"]
        for layer in layers:
            if not layer["active"]:
                continue
            fib_sl = highest - layer["fib"] * (highest - ramp_low)
            layer["sl"] = max(layer["sl"], fib_sl)
        for i_layer, layer in enumerate(layers):
            if not layer["active"]:
                continue
            if b["low"] <= layer["sl"]:
                layer["active"] = False
                layer["pnl_r"] = (layer["sl"] - entry) / risk
                layer["exit_bar"] = j
                if ratchet_mode == "next_level":
                    for rem in layers[i_layer + 1:]:
                        if rem["active"]:
                            rem["sl"] = max(rem["sl"], layer["sl"])
        if all(not l["active"] for l in layers):
            break
    eod = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk
            layer["exit_bar"] = len(bars_rth) - 1
    total = sum(l["alloc"] * l["pnl_r"] for l in layers)
    return total, layers


def sim_fib_tight(bars_rth, entry_idx, entry, sl, ramp_low):
    return sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                           [0.10, 0.20, 0.38], [0.25, 0.35, 0.40])


def sim_fib_with_runner(bars_rth, entry_idx, entry, sl, ramp_low, runner_trail_mult=2.0):
    """fib_tight on 75% of position + 25% runner layer with trailing stop."""
    risk = entry - sl
    if risk <= 0:
        return 0.0, 0.0

    # Core fib layers (75% of position)
    fib_pnl, layers = sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                                       [0.10, 0.20, 0.38], [0.25, 0.35, 0.40])
    core_pnl = fib_pnl * 0.75

    # Runner layer (25%) — trailing stop at runner_trail_mult × risk
    trail_pct = (risk / entry) * runner_trail_mult
    highest = entry
    current_sl = sl
    runner_pnl = 0.0
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            runner_pnl = (current_sl - entry) / risk
            break
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    else:
        runner_pnl = (bars_rth.iloc[-1]["close"] - entry) / risk

    total = core_pnl + runner_pnl * 0.25
    return total, runner_pnl


def sim_split_70_30(bars_rth, entry_idx, entry, sl, ramp_low, trail_mult=2.0):
    """70% fib_tight + 30% pure TSL."""
    risk = entry - sl
    if risk <= 0:
        return 0.0

    fib_pnl, _ = sim_fib_tight(bars_rth, entry_idx, entry, sl, ramp_low)

    trail_pct = (risk / entry) * trail_mult
    highest = entry
    current_sl = sl
    tsl_pnl = 0.0
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            tsl_pnl = (current_sl - entry) / risk
            break
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    else:
        tsl_pnl = (bars_rth.iloc[-1]["close"] - entry) / risk

    return fib_pnl * 0.70 + tsl_pnl * 0.30


def sim_conditional_runner(bars_rth, entry_idx, entry, sl, ramp_low,
                            use_runner, trail_mult=2.0):
    """fib_tight normally; full TSL when use_runner=True."""
    risk = entry - sl
    if risk <= 0:
        return 0.0

    if not use_runner:
        pnl, _ = sim_fib_tight(bars_rth, entry_idx, entry, sl, ramp_low)
        return pnl

    # Full TSL
    trail_pct = (risk / entry) * trail_mult
    highest = entry
    current_sl = sl
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    return (bars_rth.iloc[-1]["close"] - entry) / risk


def sim_4layer_holdback(bars_rth, entry_idx, entry, sl, ramp_low):
    """3 tight fib layers (60%) + 1 wide runner layer (40%) with 0.50 fib."""
    return sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                           [0.10, 0.20, 0.38, 0.50],
                           [0.15, 0.20, 0.25, 0.40])


# =====================================================================
# MAIN
# =====================================================================
def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_fib_tight")
    os.makedirs(out_dir, exist_ok=True)

    # Load trade universe
    grid_path = os.path.join(os.path.dirname(__file__) or ".",
                             "outputs", "penny_grid_test", "grid_results.parquet")
    grid_df = pd.read_parquet(grid_path)
    # Get the fib_tight trades for metadata
    ft = grid_df[grid_df["combo"] == "candle1+fib_tight"].sort_values("date").reset_index(drop=True)

    print(f"candle1+fib_tight Deep Dive — {len(ft)} trades\n", flush=True)

    # Re-simulate all trades to get detailed layer info + runner overlays
    results = []
    t0 = tm_mod.time()

    for idx, trade in ft.iterrows():
        ticker, date = trade["ticker"], trade["date"]
        gap_pct = trade["gap_pct"]
        vol_incr = trade["vol_increasing"]
        entry_min = trade["entry_minute"]

        bars = get_bars_1m_cached(ticker, date)
        if bars.empty:
            continue

        if "timestamp" in bars.columns and bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize("US/Eastern")

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            continue

        setup = find_ramp_and_entry(rth)
        if setup is None:
            continue

        entry = setup["entry_price"]
        sl = setup["stop_loss"]
        risk = entry - sl
        ramp_low = setup["ramp_low"]
        vol_spike = setup["vol_spike"]
        ei = setup["entry_idx"]

        # Core fib_tight
        fib_pnl, layers = sim_fib_tight(rth, ei, entry, sl, ramp_low)

        # Track MFE for this trade
        mfe = 0.0
        mae = 0.0
        for j in range(ei + 1, len(rth)):
            b = rth.iloc[j]
            high_r = (b["high"] - entry) / risk
            low_r = (b["low"] - entry) / risk
            mfe = max(mfe, high_r)
            mae = min(mae, low_r)
            if b["low"] <= sl:
                break

        # Runner overlays
        split_70_30 = sim_split_70_30(rth, ei, entry, sl, ramp_low, 2.0)
        fib_runner_pnl, runner_layer_pnl = sim_fib_with_runner(rth, ei, entry, sl, ramp_low, 2.0)

        # Conditional: use TSL when vol_spike >= 5 or gap >= 100
        is_runner_cond = vol_spike >= 5 or gap_pct >= 100
        cond_runner = sim_conditional_runner(rth, ei, entry, sl, ramp_low, is_runner_cond, 2.0)

        # Conditional v2: use TSL when vol_spike >= 5 AND entry after 10:00
        is_runner_cond2 = vol_spike >= 5 and entry_min >= 600
        cond_runner2 = sim_conditional_runner(rth, ei, entry, sl, ramp_low, is_runner_cond2, 2.0)

        # 4-layer holdback
        holdback_pnl, holdback_layers = sim_4layer_holdback(rth, ei, entry, sl, ramp_low)

        # Layer details from fib_tight
        layer_pnls = [l["pnl_r"] for l in layers]
        layer_bars = [l["exit_bar"] - ei if l["exit_bar"] is not None else 0 for l in layers]

        results.append({
            "ticker": ticker, "date": date, "gap_pct": gap_pct,
            "entry": entry, "sl": sl, "risk_pct": risk / entry * 100,
            "vol_increasing": vol_incr, "vol_spike": vol_spike,
            "entry_minute": entry_min,
            # Core strategy
            "fib_tight": fib_pnl,
            "mfe_r": mfe, "mae_r": mae,
            # Layer details
            "layer1_pnl": layer_pnls[0] if len(layer_pnls) > 0 else 0,
            "layer2_pnl": layer_pnls[1] if len(layer_pnls) > 1 else 0,
            "layer3_pnl": layer_pnls[2] if len(layer_pnls) > 2 else 0,
            "layer1_bars": layer_bars[0] if len(layer_bars) > 0 else 0,
            "layer2_bars": layer_bars[1] if len(layer_bars) > 1 else 0,
            "layer3_bars": layer_bars[2] if len(layer_bars) > 2 else 0,
            # Runner overlays
            "split_70_30": split_70_30,
            "fib_runner_75_25": fib_runner_pnl,
            "runner_layer_raw": runner_layer_pnl,
            "cond_runner_vol5_gap100": cond_runner,
            "cond_runner_vol5_after10": cond_runner2,
            "holdback_4layer": holdback_pnl,
        })

        if (idx + 1) % 100 == 0:
            print(f"  {idx+1}/{len(ft)} processed ({tm_mod.time()-t0:.0f}s)...", flush=True)

    df = pd.DataFrame(results)
    print(f"\nProcessed {len(df)} trades in {tm_mod.time()-t0:.0f}s\n")

    # =====================================================================
    # 1. HEADLINE COMPARISON — All strategies
    # =====================================================================
    print("=" * 110)
    print("  STRATEGY COMPARISON — fib_tight vs runner overlays")
    print("=" * 110)

    strategies = [
        ("fib_tight", "Base: fib_tight"),
        ("split_70_30", "70% fib + 30% TSL"),
        ("fib_runner_75_25", "75% fib + 25% runner"),
        ("holdback_4layer", "4-layer holdback"),
        ("cond_runner_vol5_gap100", "Conditional: vol>=5 OR gap>=100"),
        ("cond_runner_vol5_after10", "Conditional: vol>=5 AND after 10am"),
    ]

    print(f"\n  {'Strategy':<40} {'N':>4} {'WR':>6} {'AvgR':>7} {'CumR':>8} "
          f"{'MaxDD':>7} {'PF':>6} {'Sharpe':>7}")
    print("  " + "-" * 95)

    strat_results = {}
    for col, label in strategies:
        sub = df[col]
        n = len(sub)
        wr = (sub > 0).mean() * 100
        cum = sub.sum()
        avg = sub.mean()
        eq = sub.cumsum()
        dd = (eq - eq.cummax()).min()
        gross_win = sub[sub > 0].sum()
        gross_loss = abs(sub[sub <= 0].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else 999
        sharpe = avg / sub.std() * np.sqrt(252) if sub.std() > 0 else 0
        strat_results[col] = {"cum": cum, "dd": dd, "wr": wr, "pf": pf}
        print(f"  {label:<40} {n:>4} {wr:>5.0f}% {avg:>+6.3f}R {cum:>+7.1f}R "
              f"{dd:>+6.1f}R {pf:>5.2f} {sharpe:>6.2f}")

    # =====================================================================
    # 2. TIME OF DAY — 30-min bins
    # =====================================================================
    print(f"\n{'='*110}")
    print("  TIME OF DAY PERFORMANCE (fib_tight)")
    print(f"{'='*110}")

    time_bins = [
        ("09:30-10:00", 570, 600), ("10:00-10:30", 600, 630),
        ("10:30-11:00", 630, 660), ("11:00-11:30", 660, 690),
        ("11:30-12:00", 690, 720), ("12:00-13:00", 720, 780),
        ("13:00-14:00", 780, 840), ("14:00-16:00", 840, 960),
    ]
    print(f"\n  {'Time':<14} {'N':>4} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'AvgMFE':>8}")
    print("  " + "-" * 55)
    for label, lo, hi in time_bins:
        sub = df[(df["entry_minute"] >= lo) & (df["entry_minute"] < hi)]
        if len(sub) < 3:
            continue
        wr = (sub["fib_tight"] > 0).mean() * 100
        cum = sub["fib_tight"].sum()
        avg = sub["fib_tight"].mean()
        avg_mfe = sub["mfe_r"].mean()
        print(f"  {label:<14} {len(sub):>4} {wr:>5.0f}% {avg:>+6.3f}R {cum:>+7.1f}R {avg_mfe:>+7.2f}R")

    # =====================================================================
    # 3. GAP BIN PERFORMANCE
    # =====================================================================
    print(f"\n{'='*110}")
    print("  GAP BIN PERFORMANCE (fib_tight)")
    print(f"{'='*110}")

    gap_bins = [(50, 70, "50-70%"), (70, 100, "70-100%"),
                (100, 200, "100-200%"), (200, 10000, "200%+")]
    print(f"\n  {'Bin':<12} {'N':>4} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'AvgMFE':>8} {'Left$':>8}")
    print("  " + "-" * 65)
    for lo, hi, label in gap_bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) < 3:
            continue
        wr = (sub["fib_tight"] > 0).mean() * 100
        cum = sub["fib_tight"].sum()
        avg = sub["fib_tight"].mean()
        avg_mfe = sub["mfe_r"].mean()
        # "Left on table" = avg MFE minus what fib_tight captured
        left = avg_mfe - avg
        print(f"  {label:<12} {len(sub):>4} {wr:>5.0f}% {avg:>+6.3f}R {cum:>+7.1f}R "
              f"{avg_mfe:>+7.2f}R {left:>+7.2f}R")

    # =====================================================================
    # 4. RUNNER OVERLAY — PER BIN
    # =====================================================================
    print(f"\n{'='*110}")
    print("  RUNNER OVERLAY COMPARISON — PER BIN")
    print(f"{'='*110}")

    for lo, hi, label in gap_bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) < 5:
            continue
        print(f"\n  {label} (n={len(sub)}):")
        for col, strat_label in strategies:
            s = sub[col]
            cum = s.sum()
            wr = (s > 0).mean() * 100
            print(f"    {strat_label:<40} WR={wr:>4.0f}%  Cum={cum:>+7.1f}R")

    # =====================================================================
    # 5. SLIPPAGE SENSITIVITY
    # =====================================================================
    print(f"\n{'='*110}")
    print("  SLIPPAGE SENSITIVITY (fib_tight)")
    print(f"{'='*110}")

    print(f"\n  {'Slippage':<15} {'CumR':>8} {'AvgR':>7} {'WR':>6} {'Net/Trade':>10}")
    print("  " + "-" * 50)
    for slip_pct in [0, 0.1, 0.2, 0.5, 1.0, 2.0]:
        # Slippage as % of entry price, deducted from each trade
        slip_r = (slip_pct / 100) / (df["risk_pct"] / 100)  # slip in R terms
        adjusted = df["fib_tight"] - slip_r
        cum = adjusted.sum()
        avg = adjusted.mean()
        wr = (adjusted > 0).mean() * 100
        print(f"  {slip_pct:.1f}%{'':<10} {cum:>+7.1f}R {avg:>+6.3f}R {wr:>5.0f}% "
              f"{'$'+str(round(slip_pct/100*df['entry'].mean()*100, 2)):>10}")

    # =====================================================================
    # 6. SCALING ANALYSIS
    # =====================================================================
    print(f"\n{'='*110}")
    print("  SCALING / KELLY ANALYSIS")
    print(f"{'='*110}")

    pnl = df["fib_tight"]
    avg_win = pnl[pnl > 0].mean()
    avg_loss = abs(pnl[pnl <= 0].mean())
    wr_frac = (pnl > 0).mean()
    wl_ratio = avg_win / avg_loss if avg_loss > 0 else 999
    kelly = wr_frac - (1 - wr_frac) / wl_ratio
    half_kelly = kelly / 2

    print(f"\n  Win Rate: {wr_frac*100:.1f}%")
    print(f"  Avg Win:  {avg_win:+.3f}R")
    print(f"  Avg Loss: {-avg_loss:+.3f}R")
    print(f"  W/L Ratio: {wl_ratio:.2f}")
    print(f"  Kelly %:  {kelly*100:.1f}% of bankroll per trade")
    print(f"  Half Kelly: {half_kelly*100:.1f}% of bankroll per trade")

    # Example: $10K account
    for acct in [5000, 10000, 25000, 50000]:
        risk_per = acct * half_kelly
        avg_profit = risk_per * pnl.mean()
        total_profit = avg_profit * len(pnl)  # over 12 months
        print(f"\n  ${acct:,} account @ half-Kelly ({half_kelly*100:.1f}%):")
        print(f"    Risk/trade: ${risk_per:.0f}")
        print(f"    Avg profit/trade: ${avg_profit:.2f}")
        print(f"    12-month total (566 trades): ${total_profit:,.0f}")
        print(f"    Avg monthly: ${total_profit/12:,.0f}")

    # =====================================================================
    # 7. "LEFT ON TABLE" — How much more could we have made?
    # =====================================================================
    print(f"\n{'='*110}")
    print("  LEFT ON TABLE — MFE vs Actual Capture")
    print(f"{'='*110}")

    print(f"\n  Trades where MFE > 3R (big runners we missed):")
    big_mfe = df[df["mfe_r"] > 3].sort_values("mfe_r", ascending=False)
    print(f"  Count: {len(big_mfe)}/{len(df)} ({len(big_mfe)/len(df)*100:.0f}%)")
    if len(big_mfe) > 0:
        print(f"  Avg MFE: {big_mfe['mfe_r'].mean():+.1f}R")
        print(f"  fib_tight captured: {big_mfe['fib_tight'].mean():+.2f}R "
              f"({big_mfe['fib_tight'].mean()/big_mfe['mfe_r'].mean()*100:.0f}% of MFE)")
        print(f"  75/25 runner captured: {big_mfe['fib_runner_75_25'].mean():+.2f}R "
              f"({big_mfe['fib_runner_75_25'].mean()/big_mfe['mfe_r'].mean()*100:.0f}% of MFE)")
        print(f"  holdback captured: {big_mfe['holdback_4layer'].mean():+.2f}R "
              f"({big_mfe['holdback_4layer'].mean()/big_mfe['mfe_r'].mean()*100:.0f}% of MFE)")

    print(f"\n  Top 15 biggest runners:")
    top_runners = df.nlargest(15, "mfe_r")[["ticker", "date", "gap_pct", "mfe_r",
                                             "fib_tight", "fib_runner_75_25",
                                             "holdback_4layer", "vol_spike"]]
    print(top_runners.to_string(index=False))

    # =====================================================================
    # CHARTS
    # =====================================================================

    # Fig 1: Main equity curves — all strategies overlaid
    fig = plt.figure(figsize=(20, 20))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

    ax = fig.add_subplot(gs[0, :])
    colors = {
        "fib_tight": "#FF6F00", "split_70_30": "#2196F3",
        "fib_runner_75_25": "#4CAF50", "holdback_4layer": "#9C27B0",
        "cond_runner_vol5_gap100": "#ef5350", "cond_runner_vol5_after10": "#00BCD4",
    }
    for col, label in strategies:
        eq = df[col].cumsum()
        ax.plot(range(len(eq)), eq.values, color=colors.get(col, "gray"),
                linewidth=2 if col == "fib_tight" else 1.2,
                label=f"{label} ({eq.iloc[-1]:+.1f}R)",
                alpha=1.0 if col == "fib_tight" else 0.7)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_title("Equity Curves — fib_tight vs Runner Overlays", fontsize=14, fontweight="bold")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative R")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.2)

    # Time of day heatmap
    ax = fig.add_subplot(gs[1, 0])
    tod_data = []
    for label, lo, hi in time_bins:
        sub = df[(df["entry_minute"] >= lo) & (df["entry_minute"] < hi)]
        if len(sub) >= 3:
            tod_data.append({"time": label, "n": len(sub),
                            "wr": (sub["fib_tight"] > 0).mean() * 100,
                            "cum": sub["fib_tight"].sum()})
    if tod_data:
        tod_df = pd.DataFrame(tod_data)
        bars_x = range(len(tod_df))
        bar_colors = ["#26a69a" if c > 0 else "#ef5350" for c in tod_df["cum"]]
        ax.bar(bars_x, tod_df["cum"], color=bar_colors, edgecolor="white")
        ax.set_xticks(list(bars_x))
        ax.set_xticklabels(tod_df["time"], rotation=45, fontsize=8)
        for i, row in tod_df.iterrows():
            ax.text(i, row["cum"] + 0.5 * (1 if row["cum"] >= 0 else -1),
                    f"{row['wr']:.0f}%\nn={row['n']}", ha="center", fontsize=7)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_title("Performance by Time of Day", fontsize=12, fontweight="bold")
        ax.set_ylabel("Cumulative R")
        ax.grid(True, alpha=0.2, axis="y")

    # Gap bin comparison
    ax = fig.add_subplot(gs[1, 1])
    bin_data = []
    for lo, hi, label in gap_bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) >= 3:
            bin_data.append({"bin": label, "n": len(sub),
                            "cum": sub["fib_tight"].sum(),
                            "mfe": sub["mfe_r"].mean()})
    if bin_data:
        bin_df = pd.DataFrame(bin_data)
        x = range(len(bin_df))
        bar_colors = ["#26a69a" if c > 0 else "#ef5350" for c in bin_df["cum"]]
        ax.bar(x, bin_df["cum"], color=bar_colors, edgecolor="white")
        ax.set_xticks(list(x))
        ax.set_xticklabels(bin_df["bin"], fontsize=9)
        for i, row in bin_df.iterrows():
            ax.text(i, row["cum"] + 0.5, f"n={row['n']}\nMFE={row['mfe']:+.1f}R",
                    ha="center", fontsize=7)
        ax.set_title("fib_tight by Gap Size", fontsize=12, fontweight="bold")
        ax.set_ylabel("Cumulative R")
        ax.grid(True, alpha=0.2, axis="y")

    # MFE scatter: fib_tight capture vs total MFE
    ax = fig.add_subplot(gs[2, 0])
    ax.scatter(df["mfe_r"], df["fib_tight"], color="#FF6F00", alpha=0.4, s=20)
    ax.plot([0, df["mfe_r"].max()], [0, df["mfe_r"].max()], "k--", alpha=0.3,
            label="Perfect capture")
    ax.set_xlabel("Max Favorable Excursion (R)")
    ax.set_ylabel("fib_tight PnL (R)")
    ax.set_title("fib_tight Capture vs MFE — How much are we leaving?",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # Monthly PnL heatmap
    ax = fig.add_subplot(gs[2, 1])
    df["month"] = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    monthly = df.groupby("month")["fib_tight"].agg(["sum", "count"]).reset_index()
    bar_colors = ["#26a69a" if s > 0 else "#ef5350" for s in monthly["sum"]]
    ax.bar(range(len(monthly)), monthly["sum"], color=bar_colors, edgecolor="white")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly["month"], rotation=45, fontsize=8)
    for i, row in monthly.iterrows():
        ax.text(i, row["sum"] + 0.3, f"n={int(row['count'])}",
                ha="center", fontsize=7)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_title("Monthly PnL (fib_tight)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Monthly R")
    ax.grid(True, alpha=0.2, axis="y")

    plt.suptitle("candle1+fib_tight — Deep Dive Analysis", fontsize=16, fontweight="bold", y=1.01)
    plt.savefig(os.path.join(out_dir, "fib_tight_deepdive.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Save data
    df.to_parquet(os.path.join(out_dir, "fib_tight_results.parquet"), index=False)
    print(f"\nSaved: {out_dir}/fib_tight_deepdive.png")
    print(f"Saved: {out_dir}/fib_tight_results.parquet")


if __name__ == "__main__":
    main()
