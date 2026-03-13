"""
Penny Gapper TSL / Fib-Scale / Expanding Stop Comparison
=========================================================
Tests multiple trailing stop approaches head-to-head:

1. Fixed R:R baselines (2R, 3R, 5R)
2. Multimodal: 2R on all, 5R on vol-increasing setups
3. Flat % TSL: trail at X% below highest high (same % as initial risk)
4. Expanding % TSL: start at initial risk %, widen to Y% as price runs
5. Fib-scaled layered exit: 50% at tighter trail, 30% at mid, 20% at widest
6. ATR-based TSL: trail at N * recent ATR

All use candle1_low SL for initial stop.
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
            sl = bars_rth.iloc[i]["low"]
            risk = entry_price - sl
            if risk <= 0 or (risk / entry_price) > 0.30:
                continue
            vols = ramp_bars["volume"].values
            vol_increasing = all(vols[k] >= vols[k - 1] for k in range(1, len(vols)))
            return {
                "entry_idx": entry_idx,
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
            }
    return None


# =====================================================================
# EXIT STRATEGIES
# =====================================================================

def sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr):
    """Fixed SL/TP."""
    risk = entry - sl
    tp = entry + risk * rr
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= sl:
            return -1.0
        if b["high"] >= tp:
            return rr
    return (bars_rth.iloc[-1]["close"] - entry) / risk


def sim_multimodal(bars_rth, entry_idx, entry, sl, vol_increasing):
    """2R for all, 5R for vol-increasing."""
    rr = 5.0 if vol_increasing else 2.0
    return sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr)


def sim_flat_pct_tsl(bars_rth, entry_idx, entry, sl, trail_pct):
    """Trail at fixed % below highest high. Initial SL is candle1 low."""
    risk = entry - sl
    highest = entry
    current_sl = sl

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        # Check SL
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        # Update highest and trail
        if b["high"] > highest:
            highest = b["high"]
            new_sl = highest * (1.0 - trail_pct)
            current_sl = max(current_sl, new_sl)

    return (bars_rth.iloc[-1]["close"] - entry) / risk


def sim_expanding_pct_tsl(bars_rth, entry_idx, entry, sl, init_pct, max_pct,
                           expand_per_r=None):
    """
    Start trailing at init_pct below highest. As price runs, the trail %
    widens linearly toward max_pct.

    expand_per_r: if set, % widens by this much for each 1R of gain.
                  Otherwise linear from init_pct at entry to max_pct at +5R.
    """
    risk = entry - sl
    highest = entry
    current_sl = sl

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk

        if b["high"] > highest:
            highest = b["high"]

        # Compute current trail %
        gain_r = (highest - entry) / risk if risk > 0 else 0
        if expand_per_r is not None:
            trail_pct = min(init_pct + gain_r * expand_per_r, max_pct)
        else:
            # Linear: init_pct at 0R, max_pct at 5R
            t = min(gain_r / 5.0, 1.0)
            trail_pct = init_pct + t * (max_pct - init_pct)

        new_sl = highest * (1.0 - trail_pct)
        current_sl = max(current_sl, new_sl)

    return (bars_rth.iloc[-1]["close"] - entry) / risk


def sim_fib_layered(bars_rth, entry_idx, entry, sl,
                     pct_tight, pct_mid, pct_wide,
                     alloc_tight=0.50, alloc_mid=0.30, alloc_wide=0.20):
    """
    Three layers with different trail tightness:
      - Layer 1 (50%): trails at pct_tight below highest
      - Layer 2 (30%): trails at pct_mid below highest
      - Layer 3 (20%): trails at pct_wide below highest

    Each layer exits independently when its trail is hit.
    Fib-inspired: anchored to entry + ramp low, scales with price.
    """
    risk = entry - sl
    highest = entry
    layers = [
        {"alloc": alloc_tight, "trail_pct": pct_tight, "sl": sl, "exited": False, "pnl_r": 0},
        {"alloc": alloc_mid, "trail_pct": pct_mid, "sl": sl, "exited": False, "pnl_r": 0},
        {"alloc": alloc_wide, "trail_pct": pct_wide, "sl": sl, "exited": False, "pnl_r": 0},
    ]

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]

        # Update highest
        if b["high"] > highest:
            highest = b["high"]

        # Check each layer
        for layer in layers:
            if layer["exited"]:
                continue

            # Update this layer's trailing stop
            new_sl = highest * (1.0 - layer["trail_pct"])
            layer["sl"] = max(layer["sl"], new_sl)

            if b["low"] <= layer["sl"]:
                layer["exited"] = True
                layer["pnl_r"] = (layer["sl"] - entry) / risk

        # If all layers exited, done
        if all(l["exited"] for l in layers):
            break

    # EOD: close remaining layers
    eod_price = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if not layer["exited"]:
            layer["pnl_r"] = (eod_price - entry) / risk

    # Weighted PnL
    total = sum(l["alloc"] * l["pnl_r"] for l in layers)
    return total


def sim_fib_scaled_tsl(bars_rth, entry_idx, entry, sl, ramp_low,
                        alloc_tight=0.50, alloc_mid=0.30, alloc_wide=0.20):
    """
    Fib-scaled layered exit where the trail levels are computed from
    fib retracements of (ramp_low, current_high):
      - Tight layer: SL at 23.6% retrace from high to ramp_low
      - Mid layer:   SL at 38.2% retrace
      - Wide layer:  SL at 61.8% retrace

    As price rises, these levels naturally widen in dollar terms.
    """
    risk = entry - sl
    highest = entry
    layers = [
        {"alloc": alloc_tight, "fib": 0.236, "sl": sl, "exited": False, "pnl_r": 0},
        {"alloc": alloc_mid, "fib": 0.382, "sl": sl, "exited": False, "pnl_r": 0},
        {"alloc": alloc_wide, "fib": 0.618, "sl": sl, "exited": False, "pnl_r": 0},
    ]

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]

        if b["high"] > highest:
            highest = b["high"]

        for layer in layers:
            if layer["exited"]:
                continue
            # Fib retrace from highest down to ramp_low
            # SL = highest - fib * (highest - ramp_low)
            fib_sl = highest - layer["fib"] * (highest - ramp_low)
            layer["sl"] = max(layer["sl"], fib_sl)

            if b["low"] <= layer["sl"]:
                layer["exited"] = True
                layer["pnl_r"] = (layer["sl"] - entry) / risk

        if all(l["exited"] for l in layers):
            break

    eod_price = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if not layer["exited"]:
            layer["pnl_r"] = (eod_price - entry) / risk

    return sum(l["alloc"] * l["pnl_r"] for l in layers)


def main():
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path)
    agg = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()

    print(f"Testing exit strategies on {len(agg)} aggressive trades (candle1_low SL)...\n")

    all_results = []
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

        entry = setup["entry_price"]
        sl = setup["stop_loss"]
        risk = setup["risk"]
        risk_pct = setup["risk_pct"]
        ramp_low = setup["ramp_low"]
        vol_incr = setup["vol_increasing"]
        ei = setup["entry_idx"]

        row_base = {
            "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
            "risk_pct": risk_pct * 100, "vol_increasing": vol_incr,
            "entry_hour": pd.Timestamp(trade["entry_time"]).hour if trade["entry_time"] else 0,
        }

        strats = {}

        # --- BASELINES ---
        strats["fixed_2R"] = sim_fixed_rr(rth, ei, entry, sl, 2.0)
        strats["fixed_3R"] = sim_fixed_rr(rth, ei, entry, sl, 3.0)
        strats["fixed_5R"] = sim_fixed_rr(rth, ei, entry, sl, 5.0)
        strats["multimodal_2R_5R"] = sim_multimodal(rth, ei, entry, sl, vol_incr)

        # --- FLAT % TSL ---
        # Trail at same % as initial risk
        strats["tsl_same_pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, risk_pct)
        # Trail at 1.5x initial risk %
        strats["tsl_1.5x_pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, risk_pct * 1.5)
        # Trail at 2x initial risk %
        strats["tsl_2x_pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, risk_pct * 2.0)
        # Fixed % trails
        strats["tsl_flat_8pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, 0.08)
        strats["tsl_flat_10pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, 0.10)
        strats["tsl_flat_12pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, 0.12)
        strats["tsl_flat_15pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, 0.15)
        strats["tsl_flat_20pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, 0.20)

        # --- EXPANDING % TSL ---
        # Start at risk%, expand to 20% at +5R
        strats["exp_risk_to_20pct"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, risk_pct, 0.20)
        # Start at risk%, expand to 25% at +5R
        strats["exp_risk_to_25pct"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, risk_pct, 0.25)
        # Start at 10%, expand to 20%
        strats["exp_10_to_20pct"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, 0.10, 0.20)
        # Start at 10%, expand to 25%
        strats["exp_10_to_25pct"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, 0.10, 0.25)
        # Start at 8%, expand 1%/R
        strats["exp_8pct_+1pct_per_R"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, 0.08, 0.30, expand_per_r=0.01)
        # Start at 10%, expand 2%/R
        strats["exp_10pct_+2pct_per_R"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, 0.10, 0.30, expand_per_r=0.02)
        # Start at 10%, expand 3%/R
        strats["exp_10pct_+3pct_per_R"] = sim_expanding_pct_tsl(
            rth, ei, entry, sl, 0.10, 0.40, expand_per_r=0.03)

        # --- FIB-SCALED LAYERED ---
        # 50/30/20 at tight/mid/wide flat %
        strats["fib_layer_8_12_20"] = sim_fib_layered(
            rth, ei, entry, sl, 0.08, 0.12, 0.20)
        strats["fib_layer_10_15_25"] = sim_fib_layered(
            rth, ei, entry, sl, 0.10, 0.15, 0.25)
        strats["fib_layer_8_15_30"] = sim_fib_layered(
            rth, ei, entry, sl, 0.08, 0.15, 0.30)
        strats["fib_layer_10_20_35"] = sim_fib_layered(
            rth, ei, entry, sl, 0.10, 0.20, 0.35)

        # True fib retracements from ramp_low
        strats["fib_retrace_std"] = sim_fib_scaled_tsl(
            rth, ei, entry, sl, ramp_low, 0.50, 0.30, 0.20)
        strats["fib_retrace_40_35_25"] = sim_fib_scaled_tsl(
            rth, ei, entry, sl, ramp_low, 0.40, 0.35, 0.25)
        # More aggressive: let wide layer ride
        strats["fib_retrace_30_30_40"] = sim_fib_scaled_tsl(
            rth, ei, entry, sl, ramp_low, 0.30, 0.30, 0.40)

        for strat_name, pnl_r in strats.items():
            row = dict(row_base)
            row["strategy"] = strat_name
            row["pnl_r"] = pnl_r
            all_results.append(row)

        if api_calls % 20 == 0:
            print(f"  {api_calls}/{len(agg)} processed...")
        if api_calls % 5 == 0:
            tm.sleep(0.12)

    res_df = pd.DataFrame(all_results)
    n_trades = len(res_df[res_df["strategy"] == "fixed_2R"])
    print(f"\nProcessed {api_calls} tickers, {n_trades} valid trades, {len(res_df)} sims\n")

    # =====================================================================
    # MAIN COMPARISON TABLE
    # =====================================================================
    print(f"{'=' * 100}")
    print("  ALL STRATEGIES HEAD-TO-HEAD")
    print(f"{'=' * 100}")

    # Group by category
    categories = [
        ("BASELINES", ["fixed_2R", "fixed_3R", "fixed_5R", "multimodal_2R_5R"]),
        ("FLAT % TSL", [s for s in res_df["strategy"].unique() if s.startswith("tsl_")]),
        ("EXPANDING % TSL", [s for s in res_df["strategy"].unique() if s.startswith("exp_")]),
        ("FIB LAYERED (flat %)", [s for s in res_df["strategy"].unique()
                                   if s.startswith("fib_layer")]),
        ("FIB RETRACEMENT (scaled)", [s for s in res_df["strategy"].unique()
                                       if s.startswith("fib_retrace")]),
    ]

    all_stats = []
    for cat_name, strat_list in categories:
        print(f"\n  --- {cat_name} ---")
        print(f"  {'Strategy':<30} {'N':>4} {'WR':>6} {'AvgR':>7} {'MedR':>7} "
              f"{'CumR':>8} {'Best':>7} {'Worst':>7} {'P75':>7} {'P90':>7}")
        print("  " + "-" * 95)

        for strat in sorted(strat_list):
            sub = res_df[res_df["strategy"] == strat]["pnl_r"]
            if sub.empty:
                continue
            wr = (sub > 0).mean() * 100
            avg = sub.mean()
            med = sub.median()
            cum = sub.sum()
            best = sub.max()
            worst = sub.min()
            p75 = sub.quantile(0.75)
            p90 = sub.quantile(0.90)
            all_stats.append({"strat": strat, "cat": cat_name, "wr": wr, "avg": avg,
                              "cum": cum, "med": med, "best": best, "p90": p90})
            print(f"  {strat:<30} {len(sub):>4} {wr:>5.0f}% {avg:>+6.2f}R {med:>+6.2f}R "
                  f"{cum:>+7.1f}R {best:>+6.1f}R {worst:>+6.1f}R {p75:>+6.1f}R {p90:>+6.1f}R")

    # =====================================================================
    # TOP 10 OVERALL
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP 10 BY CUMULATIVE R")
    print(f"{'=' * 100}")
    top10 = sorted(all_stats, key=lambda x: x["cum"], reverse=True)[:10]
    print(f"\n  {'#':>2} {'Strategy':<30} {'Cat':<25} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'Best':>7}")
    print("  " + "-" * 90)
    for i, s in enumerate(top10):
        print(f"  {i+1:>2} {s['strat']:<30} {s['cat']:<25} {s['wr']:>5.0f}% "
              f"{s['avg']:>+6.2f}R {s['cum']:>+7.1f}R {s['best']:>+6.1f}R")

    # =====================================================================
    # VOL INCREASING FILTER ON TOP STRATEGIES
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP STRATEGIES — VOLUME INCREASING FILTER")
    print(f"{'=' * 100}")

    top_strat_names = [s["strat"] for s in top10]

    for label, mask in [
        ("All trades", res_df["ticker"].notna()),
        ("Vol increasing only", res_df["vol_increasing"] == True),
        ("Gap >= 100%", res_df["gap_pct"] >= 100),
        ("Vol increasing + Gap >= 100%", (res_df["vol_increasing"] == True) & (res_df["gap_pct"] >= 100)),
    ]:
        filtered = res_df[mask]
        n = len(filtered[filtered["strategy"] == top_strat_names[0]])
        if n < 5:
            continue

        print(f"\n  --- {label} ({n} trades) ---")
        print(f"  {'Strategy':<30} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'Best':>7}")
        print("  " + "-" * 60)

        for strat in top_strat_names:
            sub = filtered[filtered["strategy"] == strat]["pnl_r"]
            if sub.empty:
                continue
            wr = (sub > 0).mean() * 100
            avg = sub.mean()
            cum = sub.sum()
            best = sub.max()
            print(f"  {strat:<30} {wr:>5.0f}% {avg:>+6.2f}R {cum:>+7.1f}R {best:>+6.1f}R")

    # =====================================================================
    # RETURN DISTRIBUTION — TOP 3
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  RETURN DISTRIBUTION — TOP 3 STRATEGIES")
    print(f"{'=' * 100}")

    for strat in top_strat_names[:3]:
        sub = res_df[res_df["strategy"] == strat]["pnl_r"]
        print(f"\n  {strat} (avg {sub.mean():+.2f}R, cum {sub.sum():+.1f}R):")
        bins = [(-999, -0.9, "  Full loss"), (-0.9, -0.01, " Partial loss"),
                (-0.01, 0.5, "  ~Breakeven"), (0.5, 1.5, "   Small win"),
                (1.5, 3, "   Medium win"), (3, 5, "   Big win"),
                (5, 10, "   Runner"), (10, 999, "   Mega runner")]
        for lo, hi, label in bins:
            count = ((sub >= lo) & (sub < hi)).sum()
            pct = count / len(sub) * 100
            bar = "#" * int(pct / 2)
            print(f"    {label:>15} ({lo:+.1f} to {hi:+.1f}R): {count:>3} ({pct:>5.1f}%) {bar}")

    # =====================================================================
    # CHART
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Top strategies bar chart
    ax = axes[0, 0]
    names = [s["strat"] for s in top10]
    cums = [s["cum"] for s in top10]
    colors = ["#26a69a" if c > 0 else "#ef5350" for c in cums]
    bars = ax.barh(range(len(names)), cums, color=colors, edgecolor="white")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Cumulative R")
    ax.set_title("Top 10 Strategies by Cumulative R", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.invert_yaxis()

    # WR vs Avg R scatter for all strategies
    ax = axes[0, 1]
    for s in all_stats:
        color = {"BASELINES": "red", "FLAT % TSL": "blue", "EXPANDING % TSL": "orange",
                 "FIB LAYERED (flat %)": "green",
                 "FIB RETRACEMENT (scaled)": "purple"}.get(s["cat"], "gray")
        ax.scatter(s["wr"], s["avg"], color=color, s=80, alpha=0.7, edgecolors="white",
                   linewidth=0.5)
        if s["strat"] in [top10[0]["strat"], top10[1]["strat"], "fixed_2R"]:
            ax.annotate(s["strat"], (s["wr"], s["avg"]), fontsize=7,
                        textcoords="offset points", xytext=(5, 5))
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Win Rate (%)")
    ax.set_ylabel("Avg R per trade")
    ax.set_title("Win Rate vs Avg R (all strategies)", fontweight="bold")
    # Legend
    for cat, color in [("Baselines", "red"), ("Flat TSL", "blue"),
                        ("Expanding TSL", "orange"), ("Fib Layered", "green"),
                        ("Fib Retrace", "purple")]:
        ax.scatter([], [], color=color, s=60, label=cat)
    ax.legend(fontsize=8)

    # Equity curves for top 3
    ax = axes[1, 0]
    for i, strat in enumerate(top_strat_names[:5]):
        sub = res_df[res_df["strategy"] == strat].sort_values("date")
        eq = sub["pnl_r"].cumsum().values
        colors_eq = ["#26a69a", "#2196F3", "#FF9800", "#ef5350", "#9C27B0"]
        ax.plot(eq, label=f"{strat} ({eq[-1]:+.1f}R)", color=colors_eq[i % 5], linewidth=1.5)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative R")
    ax.set_title("Equity Curves — Top 5", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Distribution comparison
    ax = axes[1, 1]
    for i, strat in enumerate(top_strat_names[:3]):
        sub = res_df[res_df["strategy"] == strat]["pnl_r"]
        ax.hist(sub, bins=30, alpha=0.5, label=strat,
                color=["#26a69a", "#2196F3", "#FF9800"][i])
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("PnL (R)")
    ax.set_ylabel("Count")
    ax.set_title("Return Distribution — Top 3", fontweight="bold")
    ax.legend(fontsize=8)

    plt.suptitle("Penny Gapper Exit Strategy Comparison — Candle1 SL",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "penny_tsl_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    res_df.to_csv(os.path.join(out_dir, "penny_tsl_results.csv"), index=False)
    print(f"\n  Saved: {out_dir}/penny_tsl_comparison.png")
    print(f"  Saved: {out_dir}/penny_tsl_results.csv")


if __name__ == "__main__":
    main()
