"""
Penny Gapper — Clean SL × Exit Grid Test (12mo, 50%+ gappers)
===============================================================
Tests every SL method × every exit strategy in isolation on 566 trades.
Caches 1m bars to parquet so we never re-fetch from Polygon.

SL methods:  candle1, vol_shelf, lvn_ramp, lvn_all, hvn_ramp
Exit methods: fixed_1R, fixed_2R, fixed_3R, fixed_5R, multimodal,
              tsl_1.5x, tsl_2x, tsl_3x, ratchet_fib, fib_tight
"""
from __future__ import annotations

import logging
import os
import sys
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-5s %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
log = logging.getLogger("grid")

_session = requests.Session()

# =====================================================================
# DATA LAYER — bar fetching with disk cache
# =====================================================================
CACHE_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "bar_cache")

def get_bars_1m_cached(ticker: str, date: str) -> pd.DataFrame:
    """Fetch 1m bars, caching to parquet on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{ticker}_{date}.parquet")
    if os.path.exists(cache_file):
        return pd.read_parquet(cache_file)

    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{date}/{date}"
    t0 = tm.time()
    r = _session.get(url, params={
        "adjusted": "true", "sort": "asc", "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    elapsed_ms = (tm.time() - t0) * 1000

    if r.status_code == 429:
        log.warning("RATE LIMITED %s %s — sleeping 5s", ticker, date)
        tm.sleep(5)
        r = _session.get(url, params={
            "adjusted": "true", "sort": "asc", "limit": 50000,
            "apiKey": POLYGON_API_KEY,
        }, timeout=30)

    if r.status_code != 200:
        log.warning("HTTP %d on %s %s (%.0fms)", r.status_code, ticker, date, elapsed_ms)
        return pd.DataFrame()

    data = r.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        # Cache empty result too (avoid re-fetching known empties)
        pd.DataFrame().to_parquet(cache_file, index=False)
        return pd.DataFrame()

    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz="US/Eastern")
        rows.append({
            "timestamp": ts, "open": bar["o"], "high": bar["h"],
            "low": bar["l"], "close": bar["c"], "volume": bar.get("v", 0),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(cache_file, index=False)
    return df


# =====================================================================
# RAMP DETECTION
# =====================================================================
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
                "ramp_start_idx": i,
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
            }
    return None


# =====================================================================
# VOLUME PROFILE + SL METHODS
# =====================================================================
def build_volume_profile(bars, entry_idx, n_bins=50, lookback_bars=None):
    if lookback_bars is not None:
        start_idx = max(0, entry_idx - lookback_bars + 1)
    else:
        start_idx = 0
    context = bars.iloc[start_idx:entry_idx + 1]
    if len(context) < 3:
        return None
    price_low = context["low"].min()
    price_high = context["high"].max()
    if price_high - price_low <= 0:
        return None
    bin_edges = np.linspace(price_low, price_high, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]
    volumes = np.zeros(n_bins)
    for _, bar in context.iterrows():
        blo, bhi, bvol = bar["low"], bar["high"], bar["volume"]
        if bvol <= 0 or bhi <= blo:
            continue
        for b in range(n_bins):
            olo = max(blo, bin_edges[b])
            ohi = min(bhi, bin_edges[b + 1])
            if ohi > olo:
                volumes[b] += bvol * (ohi - olo) / (bhi - blo)
    if volumes.sum() == 0:
        return None
    avg_vol = volumes.mean()
    vpoc_idx = np.argmax(volumes)
    hvn_mask = volumes >= avg_vol * 1.5
    lvn_mask = volumes <= avg_vol * 0.3
    return {
        "bin_edges": bin_edges, "bin_centers": bin_centers, "volumes": volumes,
        "bin_width": bin_width, "vpoc": bin_centers[vpoc_idx], "avg_vol": avg_vol,
        "hvn_prices": bin_centers[hvn_mask].tolist(),
        "lvn_prices": bin_centers[lvn_mask].tolist(),
    }


def compute_shelf_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    if vp is None:
        return None
    volumes = vp["volumes"]
    centers = vp["bin_centers"]
    below_mask = centers < entry_price
    if below_mask.sum() < 3:
        return None
    below_vols = volumes[below_mask]
    below_centers = centers[below_mask]
    for i in range(len(below_vols) - 2, -1, -1):
        if below_vols[i + 1] > 0 and below_vols[i] / below_vols[i + 1] < 0.4:
            sl = below_centers[i]
            risk_pct = (entry_price - sl) / entry_price
            if min_risk_pct <= risk_pct <= max_risk_pct:
                return sl
    return None


def compute_lvn_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    if vp is None:
        return None
    lvns_below = [p for p in vp["lvn_prices"] if p < entry_price]
    if lvns_below:
        sl = max(lvns_below)
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl
    return None


def compute_hvn_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    """SL just below the nearest HVN below entry."""
    if vp is None:
        return None
    hvns_below = [p for p in vp["hvn_prices"] if p < entry_price]
    if hvns_below:
        nearest_hvn = max(hvns_below)
        sl = nearest_hvn - vp["bin_width"]  # just below the HVN
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl
    return None


# =====================================================================
# EXIT STRATEGIES
# =====================================================================
def sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr):
    risk = entry - sl
    if risk <= 0:
        return -1.0
    tp = entry + risk * rr
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= sl:
            return -1.0
        if b["high"] >= tp:
            return rr
    return (bars_rth.iloc[-1]["close"] - entry) / risk


def sim_multimodal(bars_rth, entry_idx, entry, sl, vol_incr):
    rr = 5.0 if vol_incr else 2.0
    return sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr)


def sim_flat_tsl(bars_rth, entry_idx, entry, sl, trail_mult):
    """Trailing stop at trail_mult × risk distance."""
    risk = entry - sl
    if risk <= 0:
        return -1.0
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


def sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                     fib_levels, allocs, ratchet_mode="next_level"):
    risk = entry - sl
    if risk <= 0:
        return 0.0
    highest = entry
    layers = [{"fib": f, "alloc": a, "sl": sl, "active": True, "pnl_r": 0.0}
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
                peeled_sl = layer["sl"]
                if ratchet_mode == "next_level":
                    for rem in layers[i_layer + 1:]:
                        if rem["active"]:
                            rem["sl"] = max(rem["sl"], peeled_sl)
        if all(not l["active"] for l in layers):
            break
    eod = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk
    return sum(l["alloc"] * l["pnl_r"] for l in layers)


def sim_breakeven_trail(bars_rth, entry_idx, entry, sl, be_trigger_r=1.0, trail_mult=2.0):
    """Move SL to breakeven at be_trigger_r, then trail at trail_mult × risk."""
    risk = entry - sl
    if risk <= 0:
        return -1.0
    trail_pct = (risk / entry) * trail_mult
    highest = entry
    current_sl = sl
    triggered_be = False
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        if b["high"] > highest:
            highest = b["high"]
        # Move to breakeven once we hit trigger
        high_r = (highest - entry) / risk
        if not triggered_be and high_r >= be_trigger_r:
            triggered_be = True
            current_sl = max(current_sl, entry)
        if triggered_be:
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    return (bars_rth.iloc[-1]["close"] - entry) / risk


# =====================================================================
# MAIN — Grid test
# =====================================================================
def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_grid_test")
    os.makedirs(out_dir, exist_ok=True)

    # Load trade universe from hybrid results parquet
    pq_path = os.path.join(os.path.dirname(__file__) or ".",
                           "outputs", "penny_hybrid_full", "hybrid_results.parquet")
    trades = pd.read_parquet(pq_path)
    trades = trades[trades["gap_pct"] >= 50.0].reset_index(drop=True)
    log.info("Loaded %d trades (50%%+ gap, 12mo)", len(trades))

    # Deduplicate by ticker+date
    trades = trades.drop_duplicates(subset=["ticker", "date"]).reset_index(drop=True)
    log.info("After dedup: %d unique ticker-dates", len(trades))

    all_results = []
    api_calls = 0
    cache_hits = 0
    t0 = tm.time()

    for idx, trade in trades.iterrows():
        ticker, date, gap_pct = trade["ticker"], trade["date"], trade["gap_pct"]

        # Check cache first
        cache_file = os.path.join(CACHE_DIR, f"{ticker}_{date}.parquet")
        is_cached = os.path.exists(cache_file)

        bars = get_bars_1m_cached(ticker, date)
        if is_cached:
            cache_hits += 1
        else:
            api_calls += 1

        if bars.empty:
            continue

        # Restore timestamps if loaded from cache (parquet may lose tz)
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
        c1_sl = setup["stop_loss"]
        ramp_low = setup["ramp_low"]
        vol_incr = setup["vol_increasing"]
        ei = setup["entry_idx"]

        # Build volume profiles
        vp_full = build_volume_profile(rth, ei, n_bins=50)
        vp_ramp = build_volume_profile(rth, ei, n_bins=30, lookback_bars=ei + 1)

        # === COMPUTE ALL SL LEVELS ===
        sl_methods = {"candle1": c1_sl}

        shelf = compute_shelf_sl(vp_full, entry)
        if shelf is not None:
            sl_methods["vol_shelf"] = shelf

        lvn_r = compute_lvn_sl(vp_ramp, entry)
        if lvn_r is not None:
            sl_methods["lvn_ramp"] = lvn_r

        lvn_a = compute_lvn_sl(vp_full, entry)
        if lvn_a is not None:
            sl_methods["lvn_all"] = lvn_a

        hvn = compute_hvn_sl(vp_full, entry)
        if hvn is not None:
            sl_methods["hvn"] = hvn

        base = {
            "ticker": ticker, "date": date, "gap_pct": gap_pct,
            "vol_increasing": vol_incr,
            "entry_minute": rth.iloc[ei]["timestamp"].hour * 60 +
                            rth.iloc[ei]["timestamp"].minute,
        }

        # === TEST ALL SL × EXIT COMBOS ===
        for sl_name, sl_val in sl_methods.items():
            if sl_val >= entry or sl_val <= 0:
                continue
            risk = entry - sl_val
            risk_pct = risk / entry * 100

            exit_results = {
                "fixed_1R": sim_fixed_rr(rth, ei, entry, sl_val, 1.0),
                "fixed_2R": sim_fixed_rr(rth, ei, entry, sl_val, 2.0),
                "fixed_3R": sim_fixed_rr(rth, ei, entry, sl_val, 3.0),
                "fixed_5R": sim_fixed_rr(rth, ei, entry, sl_val, 5.0),
                "multimodal": sim_multimodal(rth, ei, entry, sl_val, vol_incr),
                "tsl_1.5x": sim_flat_tsl(rth, ei, entry, sl_val, 1.5),
                "tsl_2x": sim_flat_tsl(rth, ei, entry, sl_val, 2.0),
                "tsl_3x": sim_flat_tsl(rth, ei, entry, sl_val, 3.0),
                "ratch_fib": sim_ratchet_fib(
                    rth, ei, entry, sl_val, min(sl_val, ramp_low),
                    [0.15, 0.30, 0.50], [0.20, 0.30, 0.50]),
                "fib_tight": sim_ratchet_fib(
                    rth, ei, entry, sl_val, min(sl_val, ramp_low),
                    [0.10, 0.20, 0.38], [0.25, 0.35, 0.40]),
                "be_trail_2x": sim_breakeven_trail(rth, ei, entry, sl_val, 1.0, 2.0),
                "be_trail_3x": sim_breakeven_trail(rth, ei, entry, sl_val, 1.5, 3.0),
            }

            for exit_name, pnl_r in exit_results.items():
                row = dict(base)
                row["sl_method"] = sl_name
                row["sl_risk_pct"] = risk_pct
                row["exit_method"] = exit_name
                row["pnl_r"] = pnl_r
                row["combo"] = f"{sl_name}+{exit_name}"
                all_results.append(row)

        # Progress
        if (idx + 1) % 50 == 0:
            elapsed = tm.time() - t0
            log.info("  %d/%d | %d API | %d cached | %d combos | %.0fs",
                     idx + 1, len(trades), api_calls, cache_hits,
                     len(all_results), elapsed)

        # Light sleep only for API calls
        if not is_cached and api_calls % 5 == 0:
            tm.sleep(0.05)

    elapsed = tm.time() - t0
    df = pd.DataFrame(all_results)
    log.info("Done: %d trades → %d sims in %.0fs (%d API, %d cached)",
             len(trades), len(df), elapsed, api_calls, cache_hits)

    # =====================================================================
    # RESULTS — Rank all combos
    # =====================================================================
    print(f"\n{'='*110}")
    print("  SL × EXIT GRID — ALL COMBOS RANKED BY CUMULATIVE R")
    print(f"{'='*110}")
    print(f"\n  {'Rank':>4} {'Combo':<30} {'N':>5} {'WR':>6} {'AvgR':>7} {'CumR':>8} "
          f"{'MaxDD':>7} {'AvgRisk%':>9} {'PF':>6}")
    print("  " + "-" * 100)

    combo_stats = []
    for combo in df["combo"].unique():
        sub = df[df["combo"] == combo]
        n = len(sub)
        if n < 10:
            continue
        wr = (sub["pnl_r"] > 0).mean() * 100
        cum = sub["pnl_r"].sum()
        avg = sub["pnl_r"].mean()
        eq = sub["pnl_r"].cumsum()
        dd = (eq - eq.cummax()).min()
        avg_risk = sub["sl_risk_pct"].mean()
        gross_win = sub[sub["pnl_r"] > 0]["pnl_r"].sum()
        gross_loss = abs(sub[sub["pnl_r"] <= 0]["pnl_r"].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else 999
        combo_stats.append({
            "combo": combo, "n": n, "wr": wr, "avg_r": avg,
            "cum_r": cum, "max_dd": dd, "avg_risk": avg_risk, "pf": pf,
        })

    combo_df = pd.DataFrame(combo_stats).sort_values("cum_r", ascending=False)
    for rank, (_, row) in enumerate(combo_df.iterrows(), 1):
        print(f"  {rank:>4} {row['combo']:<30} {row['n']:>5} {row['wr']:>5.0f}% "
              f"{row['avg_r']:>+6.2f}R {row['cum_r']:>+7.1f}R {row['max_dd']:>+6.1f}R "
              f"{row['avg_risk']:>8.1f}% {row['pf']:>5.2f}")

    # =====================================================================
    # BREAKDOWN BY SL METHOD (best exit for each)
    # =====================================================================
    print(f"\n{'='*110}")
    print("  BEST EXIT FOR EACH SL METHOD")
    print(f"{'='*110}\n")

    for sl_m in ["candle1", "vol_shelf", "lvn_ramp", "lvn_all", "hvn"]:
        sub = combo_df[combo_df["combo"].str.startswith(sl_m + "+")]
        if sub.empty:
            continue
        best = sub.iloc[0]
        print(f"  {sl_m:<12} → {best['combo']:<30} N={best['n']:<5.0f} "
              f"WR={best['wr']:.0f}% Cum={best['cum_r']:+.1f}R DD={best['max_dd']:+.1f}R")

    # =====================================================================
    # BREAKDOWN BY EXIT METHOD (best SL for each)
    # =====================================================================
    print(f"\n{'='*110}")
    print("  BEST SL FOR EACH EXIT METHOD")
    print(f"{'='*110}\n")

    for exit_m in ["fixed_1R", "fixed_2R", "fixed_3R", "fixed_5R", "multimodal",
                    "tsl_1.5x", "tsl_2x", "tsl_3x", "ratch_fib", "fib_tight",
                    "be_trail_2x", "be_trail_3x"]:
        sub = combo_df[combo_df["combo"].str.endswith("+" + exit_m)]
        if sub.empty:
            continue
        best = sub.iloc[0]
        print(f"  {exit_m:<14} → {best['combo']:<30} N={best['n']:<5.0f} "
              f"WR={best['wr']:.0f}% Cum={best['cum_r']:+.1f}R DD={best['max_dd']:+.1f}R")

    # =====================================================================
    # PER-BIN PERFORMANCE — Top 5 combos in each bin
    # =====================================================================
    print(f"\n{'='*110}")
    print("  TOP 5 COMBOS PER GAP BIN")
    print(f"{'='*110}")

    for lo, hi, label in [(50, 70, "50-70%"), (70, 100, "70-100%"),
                           (100, 200, "100-200%"), (200, 10000, "200%+")]:
        bin_df = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(bin_df) < 20:
            continue
        print(f"\n  {label}:")
        bin_stats = []
        for combo in bin_df["combo"].unique():
            sub = bin_df[bin_df["combo"] == combo]
            if len(sub) < 5:
                continue
            wr = (sub["pnl_r"] > 0).mean() * 100
            cum = sub["pnl_r"].sum()
            bin_stats.append({"combo": combo, "n": len(sub), "wr": wr, "cum_r": cum})
        if not bin_stats:
            continue
        top5 = pd.DataFrame(bin_stats).nlargest(5, "cum_r")
        for _, r in top5.iterrows():
            print(f"    {r['combo']:<30} N={r['n']:<4} WR={r['wr']:.0f}% Cum={r['cum_r']:+.1f}R")

    # =====================================================================
    # SAVE
    # =====================================================================
    df.to_parquet(os.path.join(out_dir, "grid_results.parquet"), index=False)
    combo_df.to_csv(os.path.join(out_dir, "grid_rankings.csv"), index=False)

    # Chart: top 10 equity curves
    fig, axes = plt.subplots(2, 1, figsize=(16, 12))

    # Top 10 by cum R
    ax = axes[0]
    top10 = combo_df.head(10)
    for _, row in top10.iterrows():
        sub = df[df["combo"] == row["combo"]].sort_values("date")
        eq = sub["pnl_r"].cumsum()
        ax.plot(range(len(eq)), eq.values, label=f"{row['combo']} ({row['cum_r']:+.1f}R)", linewidth=1.5)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_title("Top 10 SL×Exit Combos — Equity Curves", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative R")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.2)

    # Bottom 5 (worst) for reference
    ax = axes[1]
    bot5 = combo_df.tail(5)
    for _, row in bot5.iterrows():
        sub = df[df["combo"] == row["combo"]].sort_values("date")
        eq = sub["pnl_r"].cumsum()
        ax.plot(range(len(eq)), eq.values, label=f"{row['combo']} ({row['cum_r']:+.1f}R)", linewidth=1.5)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_title("Bottom 5 SL×Exit Combos — Equity Curves", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative R")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "grid_equity_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    log.info("Saved: %s/grid_results.parquet", out_dir)
    log.info("Saved: %s/grid_rankings.csv", out_dir)
    log.info("Saved: %s/grid_equity_curves.png", out_dir)


if __name__ == "__main__":
    main()
