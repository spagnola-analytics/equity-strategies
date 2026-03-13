"""
Penny Gapper — Volume Profile / Microstructure-Based SL Placement
==================================================================
Uses volume-at-price (VAP) from 1m bars to find structural SL levels.

Concepts:
  - VPOC (Volume Point of Control): price level with most volume — strongest support
  - HVN (High Volume Node): price bins with significantly above-avg volume — support zones
  - LVN (Low Volume Node): price bins with low volume — air pockets, price slices through
  - Volume gaps: price ranges with zero or near-zero traded volume

SL logic:
  1. Build volume profile from bars BEFORE entry (the ramp and pre-ramp)
  2. Find HVNs below entry price — these are support levels
  3. Place SL just below the nearest HVN (behind the volume wall)
  4. Alternative: place SL in the LVN below the nearest HVN (in the air pocket)
  5. Volume-gap SL: find the biggest volume gap below entry, SL at bottom of gap

Also tests:
  - SL at VPOC if it's below entry
  - SL just below the volume shelf (where cumulative volume drops off a cliff)
  - Hybrid: volume profile SL with ratcheting fib exits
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
                "ramp_start_idx": i,
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
            }
    return None


def build_volume_profile(bars, entry_idx, n_bins=50, lookback_bars=None):
    """
    Build volume-at-price profile from bars up to (and including) entry.

    Returns dict with:
      - bins: array of price bin edges
      - bin_centers: midpoints
      - volumes: volume per bin
      - vpoc: price of highest volume bin
      - hvn_prices: list of high-volume node centers (>= 1.5x avg)
      - lvn_prices: list of low-volume node centers (<= 0.3x avg)
      - vol_gaps: list of (lo, hi) tuples where volume is zero
    """
    if lookback_bars is not None:
        start_idx = max(0, entry_idx - lookback_bars + 1)
    else:
        start_idx = 0

    context = bars.iloc[start_idx:entry_idx + 1]
    if len(context) < 3:
        return None

    price_low = context["low"].min()
    price_high = context["high"].max()
    price_range = price_high - price_low

    if price_range <= 0:
        return None

    # Create price bins
    bin_edges = np.linspace(price_low, price_high, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]
    volumes = np.zeros(n_bins)

    # Distribute each bar's volume across price bins it touches
    for _, bar in context.iterrows():
        bar_low = bar["low"]
        bar_high = bar["high"]
        bar_vol = bar["volume"]

        if bar_vol <= 0 or bar_high <= bar_low:
            continue

        # Find bins this bar spans
        for b in range(n_bins):
            bin_lo = bin_edges[b]
            bin_hi = bin_edges[b + 1]

            # Overlap between bar range and bin range
            overlap_lo = max(bar_low, bin_lo)
            overlap_hi = min(bar_high, bin_hi)

            if overlap_hi > overlap_lo:
                # Distribute volume proportionally to overlap
                frac = (overlap_hi - overlap_lo) / (bar_high - bar_low)
                volumes[b] += bar_vol * frac

    if volumes.sum() == 0:
        return None

    avg_vol = volumes.mean()
    vpoc_idx = np.argmax(volumes)
    vpoc = bin_centers[vpoc_idx]

    # HVN: bins with >= 1.5x average volume
    hvn_mask = volumes >= avg_vol * 1.5
    hvn_prices = bin_centers[hvn_mask].tolist()

    # LVN: bins with <= 0.3x average volume (and non-zero for meaningful range)
    lvn_mask = (volumes <= avg_vol * 0.3) & (volumes >= 0)
    lvn_prices = bin_centers[lvn_mask].tolist()

    # Volume gaps: consecutive bins with near-zero volume
    vol_gaps = []
    in_gap = False
    gap_start = 0
    for b in range(n_bins):
        if volumes[b] <= avg_vol * 0.1:
            if not in_gap:
                in_gap = True
                gap_start = bin_edges[b]
        else:
            if in_gap:
                vol_gaps.append((gap_start, bin_edges[b]))
                in_gap = False
    if in_gap:
        vol_gaps.append((gap_start, bin_edges[-1]))

    return {
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "volumes": volumes,
        "vpoc": vpoc,
        "avg_vol": avg_vol,
        "hvn_prices": hvn_prices,
        "lvn_prices": lvn_prices,
        "vol_gaps": vol_gaps,
        "price_low": price_low,
        "price_high": price_high,
    }


def compute_vpoc_sl(vp, entry_price, ramp_low, min_risk_pct=0.02, max_risk_pct=0.25):
    """
    Place SL just below the highest HVN that's below entry price.
    If no HVN below entry, fall back to VPOC, then candle1 low.
    """
    if vp is None:
        return None, "no_profile"

    bin_width = vp["bin_edges"][1] - vp["bin_edges"][0]

    # Find HVNs below entry
    hvns_below = [p for p in vp["hvn_prices"] if p < entry_price]

    if hvns_below:
        # Use the highest HVN below entry (closest support)
        best_hvn = max(hvns_below)
        sl = best_hvn - bin_width  # just below the HVN
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl, "hvn_nearest"

    # Fallback: VPOC if below entry
    if vp["vpoc"] < entry_price:
        sl = vp["vpoc"] - bin_width
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl, "vpoc"

    return None, "no_valid_level"


def compute_lvn_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    """
    Place SL inside the LVN (air pocket) below the nearest HVN.
    Logic: the HVN is the wall, the LVN below it is the void.
    If price reaches the LVN, the wall has failed.
    """
    if vp is None:
        return None, "no_profile"

    # Find LVNs below entry
    lvns_below = [p for p in vp["lvn_prices"] if p < entry_price]

    if lvns_below:
        # Use the highest LVN below entry
        best_lvn = max(lvns_below)
        sl = best_lvn
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl, "lvn"

    return None, "no_valid_level"


def compute_vol_gap_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    """
    Place SL at the bottom of the biggest volume gap below entry.
    """
    if vp is None:
        return None, "no_profile"

    gaps_below = [(lo, hi) for lo, hi in vp["vol_gaps"]
                  if hi <= entry_price and lo > 0]

    if gaps_below:
        # Biggest gap
        biggest = max(gaps_below, key=lambda g: g[1] - g[0])
        sl = biggest[0]  # bottom of gap
        risk_pct = (entry_price - sl) / entry_price
        if min_risk_pct <= risk_pct <= max_risk_pct:
            return sl, "vol_gap"

    return None, "no_valid_level"


def compute_vol_shelf_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    """
    Find the price level where cumulative volume drops sharply
    (the "shelf" — below this, there's thin support).
    SL goes just below this shelf.
    """
    if vp is None:
        return None, "no_profile"

    # Cumulative volume from top down
    volumes = vp["volumes"]
    centers = vp["bin_centers"]

    # Only look at bins below entry
    below_mask = centers < entry_price
    if below_mask.sum() < 3:
        return None, "too_few_bins"

    below_vols = volumes[below_mask]
    below_centers = centers[below_mask]

    # Walk downward from entry, find where volume drops > 60%
    for i in range(len(below_vols) - 2, -1, -1):
        if below_vols[i + 1] > 0 and below_vols[i] / below_vols[i + 1] < 0.4:
            # Sharp drop — shelf is at this level
            sl = below_centers[i]
            risk_pct = (entry_price - sl) / entry_price
            if min_risk_pct <= risk_pct <= max_risk_pct:
                return sl, "shelf"

    return None, "no_shelf"


# =====================================================================
# SIMULATION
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


def sim_flat_tsl(bars_rth, entry_idx, entry, sl, trail_pct):
    risk = entry - sl
    if risk <= 0:
        return -1.0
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


def main():
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path)
    agg = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()

    print(f"Testing microstructure SL on {len(agg)} trades...\n")

    all_results = []
    vp_stats = []
    example_profiles = []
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
        c1_sl = setup["stop_loss"]  # candle1 low
        risk_c1 = setup["risk"]
        risk_pct = setup["risk_pct"]
        ramp_low = setup["ramp_low"]
        vol_incr = setup["vol_increasing"]
        ei = setup["entry_idx"]

        base = {
            "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
            "risk_pct": risk_pct * 100, "vol_increasing": vol_incr,
        }

        # Build volume profiles with different lookbacks
        vp_all = build_volume_profile(rth, ei, n_bins=40, lookback_bars=None)
        vp_ramp = build_volume_profile(rth, ei, n_bins=30, lookback_bars=ei + 1)
        vp_wide = build_volume_profile(rth, ei, n_bins=50, lookback_bars=min(ei + 20, len(rth)))

        # Compute microstructure SLs
        sl_methods = {}

        # Reference: candle1 low
        sl_methods["candle1_low"] = (c1_sl, "candle1")

        # HVN-based SLs
        for label, vp in [("hvn_all", vp_all), ("hvn_ramp", vp_ramp), ("hvn_wide", vp_wide)]:
            sl_val, method = compute_vpoc_sl(vp, entry, ramp_low)
            if sl_val is not None:
                sl_methods[label] = (sl_val, method)

        # LVN-based
        for label, vp in [("lvn_all", vp_all), ("lvn_ramp", vp_ramp)]:
            sl_val, method = compute_lvn_sl(vp, entry)
            if sl_val is not None:
                sl_methods[label] = (sl_val, method)

        # Volume gap
        sl_val, method = compute_vol_gap_sl(vp_all, entry)
        if sl_val is not None:
            sl_methods["vol_gap"] = (sl_val, method)

        # Shelf
        sl_val, method = compute_vol_shelf_sl(vp_all, entry)
        if sl_val is not None:
            sl_methods["vol_shelf"] = (sl_val, method)

        # Track VP stats
        vp_stat = {"ticker": ticker, "date": date}
        for sl_name, (sl_val, method) in sl_methods.items():
            vp_stat[f"sl_{sl_name}"] = sl_val
            vp_stat[f"risk_{sl_name}"] = (entry - sl_val) / entry * 100
            vp_stat[f"method_{sl_name}"] = method
        if vp_all:
            vp_stat["vpoc"] = vp_all["vpoc"]
            vp_stat["n_hvn"] = len(vp_all["hvn_prices"])
            vp_stat["n_lvn"] = len(vp_all["lvn_prices"])
            vp_stat["n_gaps"] = len(vp_all["vol_gaps"])
        vp_stats.append(vp_stat)

        # Save first 5 profiles for charting
        if len(example_profiles) < 5 and vp_all is not None:
            example_profiles.append({
                "ticker": ticker, "date": date, "entry": entry,
                "vp": vp_all, "sl_methods": sl_methods, "bars": rth,
                "entry_idx": ei,
            })

        # === SIMULATE ALL SL × EXIT COMBOS ===
        exit_methods = {
            "fixed_2R": lambda b, ei, e, s: sim_fixed_rr(b, ei, e, s, 2.0),
            "fixed_3R": lambda b, ei, e, s: sim_fixed_rr(b, ei, e, s, 3.0),
            "multimodal": lambda b, ei, e, s: sim_multimodal(b, ei, e, s, vol_incr),
            "tsl_2x": lambda b, ei, e, s: sim_flat_tsl(b, ei, e, s, (e - s) / e * 2.0),
            "ratch_fib": lambda b, ei, e, s: sim_ratchet_fib(
                b, ei, e, s, min(s, ramp_low), [0.15, 0.30, 0.50], [0.20, 0.30, 0.50]),
        }

        for sl_name, (sl_val, _method) in sl_methods.items():
            if sl_val >= entry or sl_val <= 0:
                continue
            risk = entry - sl_val

            for exit_name, exit_fn in exit_methods.items():
                pnl_r = exit_fn(rth, ei, entry, sl_val)
                row = dict(base)
                row["sl_method"] = sl_name
                row["sl_val"] = sl_val
                row["sl_risk_pct"] = (entry - sl_val) / entry * 100
                row["exit_method"] = exit_name
                row["pnl_r"] = pnl_r
                row["combo"] = f"{sl_name}+{exit_name}"
                all_results.append(row)

        if api_calls % 20 == 0:
            print(f"  {api_calls}/{len(agg)} processed...")
        if api_calls % 5 == 0:
            tm.sleep(0.12)

    res_df = pd.DataFrame(all_results)
    vp_df = pd.DataFrame(vp_stats)
    print(f"\nProcessed {api_calls} tickers, {len(res_df)} sims\n")

    # =====================================================================
    # VP STATISTICS
    # =====================================================================
    print(f"{'=' * 100}")
    print("  VOLUME PROFILE STATISTICS")
    print(f"{'=' * 100}")

    print(f"\n  SL hit rates by method (how many trades had a valid SL):")
    for sl_name in ["candle1_low", "hvn_all", "hvn_ramp", "hvn_wide",
                     "lvn_all", "lvn_ramp", "vol_gap", "vol_shelf"]:
        combos = res_df[res_df["sl_method"] == sl_name]
        n_trades = len(combos[combos["exit_method"] == "fixed_2R"])
        total = len(agg)
        pct = n_trades / api_calls * 100 if api_calls > 0 else 0
        if n_trades > 0:
            avg_risk = combos["sl_risk_pct"].mean()
            print(f"    {sl_name:<15}: {n_trades:>3} trades ({pct:>5.1f}%), avg risk {avg_risk:.1f}%")

    # =====================================================================
    # MAIN RESULTS: SL × EXIT GRID
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  SL METHOD × EXIT METHOD GRID (Cumulative R)")
    print(f"{'=' * 100}")

    sl_names = sorted(res_df["sl_method"].unique())
    exit_names = sorted(res_df["exit_method"].unique())

    # Header
    header = f"  {'SL Method':<15}"
    for en in exit_names:
        header += f" {en:>12}"
    header += f" {'Best Exit':>15}"
    print(header)
    print("  " + "-" * (15 + 13 * len(exit_names) + 16))

    best_combos = []
    for sl_name in sl_names:
        row_str = f"  {sl_name:<15}"
        best_cum = -999
        best_exit = ""
        for exit_name in exit_names:
            sub = res_df[(res_df["sl_method"] == sl_name) &
                          (res_df["exit_method"] == exit_name)]
            if sub.empty:
                row_str += f" {'—':>12}"
                continue
            cum = sub["pnl_r"].sum()
            n = len(sub)
            row_str += f" {cum:>+11.1f}R"
            if cum > best_cum:
                best_cum = cum
                best_exit = exit_name
        row_str += f"  {best_exit:>12} ({best_cum:+.1f}R)"
        print(row_str)
        if best_cum > -999:
            best_combos.append({"sl": sl_name, "exit": best_exit, "cum": best_cum})

    # =====================================================================
    # TOP COMBOS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP 15 SL+EXIT COMBOS BY CUMULATIVE R")
    print(f"{'=' * 100}")

    combo_stats = []
    for combo in res_df["combo"].unique():
        sub = res_df[res_df["combo"] == combo]
        if len(sub) < 5:
            continue
        wr = (sub["pnl_r"] > 0).mean() * 100
        avg = sub["pnl_r"].mean()
        cum = sub["pnl_r"].sum()
        best = sub["pnl_r"].max()
        avg_risk = sub["sl_risk_pct"].mean()
        combo_stats.append({"combo": combo, "n": len(sub), "wr": wr, "avg": avg,
                            "cum": cum, "best": best, "avg_risk": avg_risk})

    top_combos = sorted(combo_stats, key=lambda x: x["cum"], reverse=True)[:15]
    print(f"\n  {'#':>2} {'Combo':<35} {'N':>4} {'WR':>6} {'AvgR':>7} {'CumR':>8} "
          f"{'Best':>7} {'AvgRisk%':>9}")
    print("  " + "-" * 85)
    for i, c in enumerate(top_combos):
        print(f"  {i+1:>2} {c['combo']:<35} {c['n']:>4} {c['wr']:>5.0f}% {c['avg']:>+6.2f}R "
              f"{c['cum']:>+7.1f}R {c['best']:>+6.1f}R {c['avg_risk']:>8.1f}%")

    # =====================================================================
    # VOL FILTER ON TOP COMBOS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP COMBOS — FILTERED")
    print(f"{'=' * 100}")

    top_combo_names = [c["combo"] for c in top_combos[:8]]

    for label, mask in [
        ("All trades", res_df["ticker"].notna()),
        ("Vol increasing", res_df["vol_increasing"] == True),
        ("Gap >= 100%", res_df["gap_pct"] >= 100),
    ]:
        filtered = res_df[mask]
        n = len(filtered[filtered["combo"] == top_combo_names[0]]) if top_combo_names else 0
        if n < 3:
            continue
        print(f"\n  --- {label} ({n} trades) ---")
        print(f"  {'Combo':<35} {'WR':>6} {'AvgR':>7} {'CumR':>8}")
        print("  " + "-" * 55)
        for combo in top_combo_names:
            sub = filtered[filtered["combo"] == combo]
            if sub.empty:
                continue
            wr = (sub["pnl_r"] > 0).mean() * 100
            avg = sub["pnl_r"].mean()
            cum = sub["pnl_r"].sum()
            print(f"  {combo:<35} {wr:>5.0f}% {avg:>+6.2f}R {cum:>+7.1f}R")

    # =====================================================================
    # CHARTS
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    # Volume profile examples
    for idx, ex in enumerate(example_profiles[:3]):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8),
                                        gridspec_kw={"width_ratios": [3, 1]})

        vp = ex["vp"]
        entry = ex["entry"]
        rth = ex["bars"]
        ei = ex["entry_idx"]

        # Left: candlestick with SL levels
        start = max(0, ei - 8)
        end = min(len(rth), ei + 25)
        window = rth.iloc[start:end]
        ei_win = ei - start

        for i, row in window.iterrows():
            idx_w = i - start
            o, h, l, c = row["open"], row["high"], row["low"], row["close"]
            is_green = c >= o
            color = "#26a69a" if is_green else "#ef5350"
            ax1.plot([idx_w, idx_w], [l, h], color=color, linewidth=0.8)
            body_bottom = min(o, c)
            body_height = max(abs(c - o), 0.0001)
            rect = plt.Rectangle((idx_w - 0.35, body_bottom), 0.7, body_height,
                                  facecolor=color, edgecolor=color, linewidth=0.8)
            ax1.add_patch(rect)

        # Entry line
        ax1.axhline(y=entry, color="#2196F3", linewidth=1.5, label=f"Entry ${entry:.4f}")
        ax1.axvline(x=ei_win, color="#2196F3", linewidth=0.5, linestyle=":")

        # SL levels
        sl_colors = {"candle1_low": "#ef5350", "hvn_all": "#FF9800", "hvn_ramp": "#FFC107",
                     "lvn_all": "#9C27B0", "vol_gap": "#4CAF50", "vol_shelf": "#00BCD4"}
        for sl_name, (sl_val, method) in ex["sl_methods"].items():
            color = sl_colors.get(sl_name, "gray")
            ax1.axhline(y=sl_val, color=color, linewidth=1.2, linestyle="--",
                        alpha=0.8, label=f"{sl_name} ${sl_val:.4f} ({method})")

        ax1.legend(fontsize=7, loc="upper left")
        ax1.set_title(f"{ex['ticker']} {ex['date']} — Price + SL Levels", fontweight="bold")
        ax1.set_ylabel("Price ($)")

        # Right: volume profile
        ax2.barh(vp["bin_centers"], vp["volumes"], height=vp["bin_edges"][1] - vp["bin_edges"][0],
                 color="#90CAF9", edgecolor="white", alpha=0.7)

        # Highlight HVN
        for hvn_p in vp["hvn_prices"]:
            ax2.barh(hvn_p, vp["volumes"][np.argmin(abs(vp["bin_centers"] - hvn_p))],
                     height=vp["bin_edges"][1] - vp["bin_edges"][0],
                     color="#FF9800", edgecolor="white", alpha=0.8)

        ax2.axhline(y=entry, color="#2196F3", linewidth=1.5)
        ax2.axhline(y=vp["vpoc"], color="red", linewidth=1, linestyle=":",
                    label=f"VPOC ${vp['vpoc']:.4f}")

        for sl_name, (sl_val, _) in ex["sl_methods"].items():
            color = sl_colors.get(sl_name, "gray")
            ax2.axhline(y=sl_val, color=color, linewidth=1, linestyle="--", alpha=0.7)

        ax2.set_xlabel("Volume")
        ax2.set_title("Volume Profile", fontweight="bold")
        ax2.legend(fontsize=8)

        plt.suptitle(f"Volume Profile SL — {ex['ticker']} {ex['date']}",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        fname = f"penny_vpoc_example_{idx+1}_{ex['ticker']}_{ex['date']}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out_dir}/{fname}")

    # Summary chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Top combos bar chart
    ax = axes[0]
    names = [c["combo"] for c in top_combos[:12]]
    cums = [c["cum"] for c in top_combos[:12]]
    colors_bar = ["#FF9800" if "hvn" in n or "lvn" in n or "vol_" in n or "shelf" in n
                  else "#2196F3" for n in names]
    ax.barh(range(len(names)), cums, color=colors_bar, edgecolor="white")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Cumulative R")
    ax.set_title("Top SL+Exit Combos (orange=microstructure, blue=candle)", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.invert_yaxis()

    # SL method comparison (averaged across exits)
    ax = axes[1]
    sl_avgs = []
    for sl_name in sl_names:
        sub = res_df[res_df["sl_method"] == sl_name]
        if len(sub) < 10:
            continue
        sl_avgs.append({"sl": sl_name, "avg_r": sub["pnl_r"].mean(),
                        "avg_risk": sub["sl_risk_pct"].mean()})

    if sl_avgs:
        sl_avgs_sorted = sorted(sl_avgs, key=lambda x: x["avg_r"], reverse=True)
        names_sl = [s["sl"] for s in sl_avgs_sorted]
        avgs_sl = [s["avg_r"] for s in sl_avgs_sorted]
        risks_sl = [s["avg_risk"] for s in sl_avgs_sorted]
        colors_sl = ["#26a69a" if a > 0 else "#ef5350" for a in avgs_sl]
        ax.barh(range(len(names_sl)), avgs_sl, color=colors_sl, edgecolor="white")
        ax.set_yticks(range(len(names_sl)))
        ax.set_yticklabels([f"{n} ({r:.0f}%)" for n, r in zip(names_sl, risks_sl)], fontsize=9)
        ax.set_xlabel("Avg R per trade")
        ax.set_title("SL Methods — Avg R (risk% in parens)", fontweight="bold")
        ax.axvline(x=0, color="black", linewidth=0.5)
        ax.invert_yaxis()

    plt.suptitle("Microstructure SL Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "penny_vpoc_sl_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    res_df.to_csv(os.path.join(out_dir, "penny_vpoc_results.csv"), index=False)
    print(f"\n  Saved: {out_dir}/penny_vpoc_sl_summary.png")
    print(f"  Saved: {out_dir}/penny_vpoc_results.csv")


if __name__ == "__main__":
    main()
