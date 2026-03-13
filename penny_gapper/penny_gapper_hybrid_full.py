"""
Penny Gapper — Full 12-Month Hybrid SL Backtest (20%+ gappers)
================================================================
Reads directly from raw scanner CSV → fetches 1m bars → detects ramps → runs
hybrid SL analysis.  No intermediate backtest step needed.

Equity curve, MAE/MFE, gap-bin analysis (20-50, 50-70, 70-100, 100-200, 200+),
loser pattern mining with per-bin breakdowns and ramp volatility distributions.

SL cascade: vol_shelf → lvn_ramp → candle1
Exit cascade: context-dependent (tsl_2x / fixed_5R / fixed_3R / multimodal)
"""
from __future__ import annotations

import argparse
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
from matplotlib.gridspec import GridSpec

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-5s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("hybrid")

# Persistent HTTP session for connection reuse
_session = requests.Session()

# =====================================================================
# DATA + SETUP
# =====================================================================

def get_bars_1m(ticker: str, date: str) -> pd.DataFrame:
    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{date}/{date}"
    t0 = tm.time()
    r = _session.get(url, params={
        "adjusted": "true", "sort": "asc", "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    elapsed_ms = (tm.time() - t0) * 1000
    if r.status_code == 429:
        log.warning("RATE LIMITED on %s %s — sleeping 5s", ticker, date)
        tm.sleep(5)
        r = _session.get(url, params={
            "adjusted": "true", "sort": "asc", "limit": 50000,
            "apiKey": POLYGON_API_KEY,
        }, timeout=30)
        elapsed_ms = (tm.time() - t0) * 1000
    if r.status_code != 200:
        log.warning("HTTP %d on %s %s (%.0fms)", r.status_code, ticker, date, elapsed_ms)
        return pd.DataFrame()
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

            # Ramp candle details for pattern analysis
            c1 = bars_rth.iloc[i]
            c3 = bars_rth.iloc[entry_idx]
            c1_body = abs(c1["close"] - c1["open"])
            c3_body = abs(c3["close"] - c3["open"])
            c1_range = c1["high"] - c1["low"]
            c3_range = c3["high"] - c3["low"]
            c1_vol = c1["volume"]
            c3_vol = c3["volume"]
            ramp_total_vol = ramp_bars["volume"].sum()

            # Pre-ramp bar (for context)
            pre_bar = bars_rth.iloc[max(0, i - 1)]
            pre_vol = pre_bar["volume"]

            return {
                "entry_idx": entry_idx,
                "ramp_start_idx": i,
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
                # Pattern features
                "c1_body": c1_body,
                "c3_body": c3_body,
                "c1_range": c1_range,
                "c3_range": c3_range,
                "body_ratio_c3_c1": c3_body / c1_body if c1_body > 0 else 0,
                "c1_vol": c1_vol,
                "c3_vol": c3_vol,
                "vol_ratio_c3_c1": c3_vol / c1_vol if c1_vol > 0 else 0,
                "ramp_total_vol": ramp_total_vol,
                "pre_ramp_vol": pre_vol,
                "vol_spike": ramp_total_vol / pre_vol if pre_vol > 0 else 0,
                "ramp_pct": (entry_price - sl) / sl * 100 if sl > 0 else 0,
                "entry_minute": bars_rth.iloc[entry_idx]["timestamp"].hour * 60 +
                                bars_rth.iloc[entry_idx]["timestamp"].minute,
            }
    return None


# =====================================================================
# VOLUME PROFILE + HYBRID SL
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


def hybrid_sl(bars_rth, entry_idx, entry_price, candle1_low, ramp_low):
    vp = build_volume_profile(bars_rth, entry_idx, n_bins=50)
    shelf_sl = compute_shelf_sl(vp, entry_price)
    if shelf_sl is not None:
        return shelf_sl, "vol_shelf", vp
    vp_ramp = build_volume_profile(bars_rth, entry_idx, n_bins=30,
                                    lookback_bars=entry_idx + 1)
    lvn_sl = compute_lvn_sl(vp_ramp, entry_price)
    if lvn_sl is not None:
        return lvn_sl, "lvn_ramp", vp
    return candle1_low, "candle1", vp


# =====================================================================
# EXIT SIMS — return (pnl_r, exit_idx, exit_price, exit_type, mae_r, mfe_r)
# =====================================================================

def sim_with_mae_mfe(bars_rth, entry_idx, entry, sl, tp):
    """Fixed RR with MAE/MFE tracking."""
    risk = entry - sl
    if risk <= 0:
        return -1.0, entry_idx + 1, sl, "SL", -1.0, 0.0
    mae = 0.0  # max adverse excursion (most negative, in R)
    mfe = 0.0  # max favorable excursion (most positive, in R)
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        low_r = (b["low"] - entry) / risk
        high_r = (b["high"] - entry) / risk
        mae = min(mae, low_r)
        mfe = max(mfe, high_r)
        if b["low"] <= sl:
            return -1.0, j, sl, "SL", mae, mfe
        if tp is not None and b["high"] >= tp:
            return (tp - entry) / risk, j, tp, "TP", mae, mfe
    eod = bars_rth.iloc[-1]["close"]
    return (eod - entry) / risk, len(bars_rth) - 1, eod, "EOD", mae, mfe


def sim_tsl_2x_mae(bars_rth, entry_idx, entry, sl):
    risk = entry - sl
    if risk <= 0:
        return -1.0, entry_idx + 1, sl, "SL", -1.0, 0.0
    trail_pct = (risk / entry) * 2.0
    highest = entry
    current_sl = sl
    mae = 0.0
    mfe = 0.0
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        low_r = (b["low"] - entry) / risk
        high_r = (b["high"] - entry) / risk
        mae = min(mae, low_r)
        mfe = max(mfe, high_r)
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk, j, current_sl, "TSL", mae, mfe
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    eod = bars_rth.iloc[-1]["close"]
    return (eod - entry) / risk, len(bars_rth) - 1, eod, "EOD", mae, mfe


def hybrid_exit(bars_rth, entry_idx, entry, sl, vol_incr, gap_pct, sl_method):
    risk = entry - sl
    if risk <= 0:
        return -1.0, entry_idx + 1, sl, "SL", "none", -1.0, 0.0

    if vol_incr and gap_pct >= 100:
        pnl_r, ei, ep, et, mae, mfe = sim_tsl_2x_mae(bars_rth, entry_idx, entry, sl)
        return pnl_r, ei, ep, et, "tsl_2x", mae, mfe

    if vol_incr or gap_pct >= 100:
        tp = entry + risk * 5.0
        pnl_r, ei, ep, et, mae, mfe = sim_with_mae_mfe(bars_rth, entry_idx, entry, sl, tp)
        return pnl_r, ei, ep, et, "fixed_5R", mae, mfe

    if sl_method in ("vol_shelf", "lvn_ramp"):
        tp = entry + risk * 3.0
        pnl_r, ei, ep, et, mae, mfe = sim_with_mae_mfe(bars_rth, entry_idx, entry, sl, tp)
        return pnl_r, ei, ep, et, "fixed_3R", mae, mfe

    rr = 5.0 if vol_incr else 2.0
    tp = entry + risk * rr
    pnl_r, ei, ep, et, mae, mfe = sim_with_mae_mfe(bars_rth, entry_idx, entry, sl, tp)
    return pnl_r, ei, ep, et, "multimodal", mae, mfe


# =====================================================================
# MAIN
# =====================================================================

def process_one_gapper(row):
    """Fetch 1m bars, detect ramp, run hybrid SL + exit. Returns dict or None."""
    ticker, date, gap_pct = row["ticker"], row["date"], row["gap_pct"]
    try:
        bars = get_bars_1m(ticker, date)
    except Exception as e:
        log.debug("Exception fetching %s %s: %s", ticker, date, e)
        return None, "no_bars"
    if bars.empty:
        return None, "no_bars"

    rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
               (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
    if len(rth) < 10:
        return None, "no_bars"

    setup = find_ramp_and_entry(rth)
    if setup is None:
        return None, "no_ramp"

    entry = setup["entry_price"]
    c1_sl = setup["stop_loss"]
    vol_incr = setup["vol_increasing"]

    # Hybrid SL
    sl, sl_method, vp = hybrid_sl(rth, setup["entry_idx"], entry, c1_sl, setup["ramp_low"])
    risk = entry - sl

    # Hybrid exit
    pnl_r, exit_idx, exit_price, exit_type, exit_method, mae, mfe = hybrid_exit(
        rth, setup["entry_idx"], entry, sl, vol_incr, gap_pct, sl_method)

    # Baseline comparison (candle1 + multimodal)
    c1_risk = entry - c1_sl
    if c1_risk > 0:
        c1_rr = 5.0 if vol_incr else 2.0
        c1_tp = entry + c1_risk * c1_rr
        c1_pnl, _, _, _, _, _ = sim_with_mae_mfe(rth, setup["entry_idx"], entry, c1_sl, c1_tp)
    else:
        c1_pnl = 0.0

    # Ramp volatility features
    ramp_bars_data = rth.iloc[setup["ramp_start_idx"]:setup["entry_idx"] + 1]
    c1_bar = rth.iloc[setup["ramp_start_idx"]]
    c3_bar = rth.iloc[setup["entry_idx"]]
    c1_wick_top = c1_bar["high"] - max(c1_bar["open"], c1_bar["close"])
    c1_wick_bot = min(c1_bar["open"], c1_bar["close"]) - c1_bar["low"]
    c3_wick_top = c3_bar["high"] - max(c3_bar["open"], c3_bar["close"])
    c3_wick_bot = min(c3_bar["open"], c3_bar["close"]) - c3_bar["low"]
    ramp_range = ramp_bars_data["high"].max() - ramp_bars_data["low"].min()
    ramp_body = c3_bar["close"] - c1_bar["open"]

    return {
        "ticker": ticker, "date": date, "gap_pct": gap_pct,
        "entry": entry, "sl": sl, "sl_method": sl_method,
        "risk": risk, "risk_pct": risk / entry * 100,
        "candle1_sl": c1_sl, "candle1_risk_pct": c1_risk / entry * 100 if c1_risk > 0 else 0,
        "vol_increasing": vol_incr,
        "exit_method": exit_method, "exit_type": exit_type,
        "exit_price": exit_price, "pnl_r": pnl_r,
        "baseline_pnl_r": c1_pnl,
        "mae_r": mae, "mfe_r": mfe,
        "c1_body": setup["c1_body"], "c3_body": setup["c3_body"],
        "body_ratio_c3_c1": setup["body_ratio_c3_c1"],
        "c1_vol": setup["c1_vol"], "c3_vol": setup["c3_vol"],
        "vol_ratio_c3_c1": setup["vol_ratio_c3_c1"],
        "ramp_total_vol": setup["ramp_total_vol"],
        "vol_spike": setup["vol_spike"],
        "ramp_pct": setup["ramp_pct"],
        "entry_minute": setup["entry_minute"],
        "c1_wick_top": c1_wick_top,
        "c1_wick_bot": c1_wick_bot,
        "c3_wick_top": c3_wick_top,
        "c3_wick_bot": c3_wick_bot,
        "ramp_range": ramp_range,
        "ramp_body_move": ramp_body,
        "ramp_efficiency": ramp_body / ramp_range if ramp_range > 0 else 0,
        "c1_body_pct": setup["c1_body"] / c1_bar["open"] * 100 if c1_bar["open"] > 0 else 0,
        "c3_body_pct": setup["c3_body"] / c3_bar["open"] * 100 if c3_bar["open"] > 0 else 0,
    }, "ok"


def run_month(gappers_month, month_label, out_dir):
    """Process one month of gappers. Returns DataFrame and saves parquet checkpoint."""
    n = len(gappers_month)
    log.info("=== %s: %d gappers to process ===", month_label, n)
    results = []
    api_calls = 0
    no_bars = 0
    no_ramp = 0
    t0 = tm.time()

    for i, (_, row) in enumerate(gappers_month.iterrows()):
        result, status = process_one_gapper(row)
        api_calls += 1

        if status == "no_bars":
            no_bars += 1
        elif status == "no_ramp":
            no_ramp += 1
        elif result is not None:
            results.append(result)

        # Progress every 50 calls
        if api_calls % 50 == 0:
            elapsed = tm.time() - t0
            rate = api_calls / elapsed if elapsed > 0 else 0
            log.info("  %s: %d/%d fetched | %d setups | %d no_bars | %d no_ramp | "
                     "%.0fs (%.1f/s)",
                     month_label, api_calls, n, len(results), no_bars, no_ramp,
                     elapsed, rate)

        # Light sleep for API politeness (paid plan = generous limits)
        if api_calls % 5 == 0:
            tm.sleep(0.05)

    elapsed = tm.time() - t0
    df = pd.DataFrame(results)
    log.info("  %s DONE: %d/%d → %d setups in %.0fs (%.1f/s)",
             month_label, api_calls, n, len(df), elapsed,
             api_calls / elapsed if elapsed > 0 else 0)

    # Save monthly checkpoint as parquet
    if not df.empty:
        pq_path = os.path.join(out_dir, f"chunk_{month_label}.parquet")
        df.to_parquet(pq_path, index=False)
        log.info("  Saved checkpoint: %s", pq_path)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-gap", type=float, default=20.0,
                        help="Min overnight gap %% (default 20)")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Skip fetching, just analyze existing parquet chunks")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_hybrid_full")
    os.makedirs(out_dir, exist_ok=True)

    combined_pq = os.path.join(out_dir, "hybrid_results.parquet")

    if not args.analyze_only:
        # Read raw scanner CSV
        csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_gappers_polygon.csv")
        raw = pd.read_csv(csv_path)
        gappers = raw[
            (raw["gap_pct"] >= args.min_gap) &
            (raw["prev_close"] >= 0.05) &
            (raw["prev_close"] <= 5.0) &
            (raw["volume"] >= 10000)
        ].sort_values("date").reset_index(drop=True)

        # Add month column for chunking
        gappers["month"] = pd.to_datetime(gappers["date"]).dt.to_period("M").astype(str)
        months = sorted(gappers["month"].unique())

        log.info("Hybrid SL backtest — %d gappers (%.0f%%+ gap) across %d months",
                 len(gappers), args.min_gap, len(months))
        log.info("Gap distribution: %s",
                 {f"{lo}-{hi}%": len(gappers[(gappers['gap_pct']>=lo)&(gappers['gap_pct']<hi)])
                  for lo, hi in [(20,30),(30,50),(50,70),(70,100),(100,200),(200,10000)]})

        all_dfs = []
        t0_total = tm.time()

        for month in months:
            month_gappers = gappers[gappers["month"] == month]

            # Check if checkpoint already exists (resume support)
            pq_path = os.path.join(out_dir, f"chunk_{month}.parquet")
            if os.path.exists(pq_path):
                existing = pd.read_parquet(pq_path)
                log.info("=== %s: LOADED from checkpoint (%d trades) ===", month, len(existing))
                all_dfs.append(existing)
                continue

            month_df = run_month(month_gappers, month, out_dir)
            if not month_df.empty:
                all_dfs.append(month_df)

        total_elapsed = tm.time() - t0_total

        if not all_dfs:
            log.error("No trades found!")
            return

        df = pd.concat(all_dfs, ignore_index=True).sort_values("date").reset_index(drop=True)
        df.to_parquet(combined_pq, index=False)
        log.info("Combined: %d trades in %.0fs → %s", len(df), total_elapsed, combined_pq)
    else:
        # Analyze-only mode: load from combined parquet or assemble from chunks
        if os.path.exists(combined_pq):
            df = pd.read_parquet(combined_pq)
            log.info("Loaded combined parquet: %d trades", len(df))
        else:
            import glob as globmod
            chunks = sorted(globmod.glob(os.path.join(out_dir, "chunk_*.parquet")))
            if not chunks:
                log.error("No parquet files found! Run without --analyze-only first.")
                return
            df = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
            df = df.sort_values("date").reset_index(drop=True)
            df.to_parquet(combined_pq, index=False)
            log.info("Assembled %d chunks → %d trades", len(chunks), len(df))

    # Apply min-gap filter (useful for analyze-only on pre-fetched data)
    before = len(df)
    df = df[df["gap_pct"] >= args.min_gap].reset_index(drop=True)
    if len(df) < before:
        log.info("Filtered to gap >= %.0f%%: %d → %d trades", args.min_gap, before, len(df))

    log.info("Starting analysis on %d trades...\n", len(df))

    # =====================================================================
    # HEADLINE STATS
    # =====================================================================
    print("=" * 100)
    print("  HYBRID SL FULL BACKTEST RESULTS")
    print("=" * 100)

    wins = df[df["pnl_r"] > 0]
    losses = df[df["pnl_r"] <= 0]
    cum_r = df["pnl_r"].sum()
    avg_r = df["pnl_r"].mean()
    wr = len(wins) / len(df) * 100
    avg_win = wins["pnl_r"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl_r"].mean() if len(losses) > 0 else 0

    # Baseline comparison
    bl_cum = df["baseline_pnl_r"].sum()
    bl_wr = (df["baseline_pnl_r"] > 0).mean() * 100

    print(f"\n  HYBRID:    {len(df)} trades | WR: {wr:.0f}% | Avg: {avg_r:+.2f}R | "
          f"Cum: {cum_r:+.1f}R | AvgWin: {avg_win:+.2f}R | AvgLoss: {avg_loss:+.2f}R")
    print(f"  BASELINE:  {len(df)} trades | WR: {bl_wr:.0f}% | Avg: {df['baseline_pnl_r'].mean():+.2f}R | "
          f"Cum: {bl_cum:+.1f}R  (candle1 + multimodal)")
    print(f"  EDGE:      {cum_r - bl_cum:+.1f}R improvement")

    # SL cascade breakdown
    print(f"\n  SL Cascade Breakdown:")
    for sl_m in ["vol_shelf", "lvn_ramp", "candle1"]:
        sub = df[df["sl_method"] == sl_m]
        if len(sub) == 0:
            continue
        s_wr = (sub["pnl_r"] > 0).mean() * 100
        s_cum = sub["pnl_r"].sum()
        s_avg = sub["pnl_r"].mean()
        s_risk = sub["risk_pct"].mean()
        print(f"    {sl_m:<12}: {len(sub):>3} trades | WR: {s_wr:>4.0f}% | "
              f"Avg: {s_avg:+.2f}R | Cum: {s_cum:+.1f}R | AvgRisk: {s_risk:.1f}%")

    # Exit method breakdown
    print(f"\n  Exit Method Breakdown:")
    for ex_m in ["fixed_3R", "fixed_5R", "multimodal", "tsl_2x"]:
        sub = df[df["exit_method"] == ex_m]
        if len(sub) == 0:
            continue
        e_wr = (sub["pnl_r"] > 0).mean() * 100
        e_cum = sub["pnl_r"].sum()
        print(f"    {ex_m:<12}: {len(sub):>3} trades | WR: {e_wr:>4.0f}% | Cum: {e_cum:+.1f}R")

    # =====================================================================
    # GAP BIN ANALYSIS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  GAP SIZE BIN ANALYSIS")
    print("=" * 100)
    bins = [(20, 30, "20-30%"), (30, 50, "30-50%"), (50, 70, "50-70%"),
            (70, 100, "70-100%"), (100, 200, "100-200%"), (200, 10000, "200%+")]
    print(f"\n  {'Bin':<12} {'N':>4} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'AvgRisk':>8} "
          f"{'Shelf':>6} {'LVN':>5} {'C1':>4} {'Vol+':>5}")
    print("  " + "-" * 75)
    for lo, hi, label in bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) == 0:
            continue
        b_wr = (sub["pnl_r"] > 0).mean() * 100
        b_cum = sub["pnl_r"].sum()
        b_avg = sub["pnl_r"].mean()
        b_risk = sub["risk_pct"].mean()
        n_shelf = (sub["sl_method"] == "vol_shelf").sum()
        n_lvn = (sub["sl_method"] == "lvn_ramp").sum()
        n_c1 = (sub["sl_method"] == "candle1").sum()
        n_vi = sub["vol_increasing"].sum()
        print(f"  {label:<12} {len(sub):>4} {b_wr:>5.0f}% {b_avg:>+6.2f}R {b_cum:>+7.1f}R "
              f"{b_risk:>7.1f}% {n_shelf:>6} {n_lvn:>5} {n_c1:>4} {n_vi:>5}")

    # =====================================================================
    # MAE / MFE ANALYSIS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  MAE / MFE ANALYSIS")
    print("=" * 100)

    print(f"\n  Winners ({len(wins)}):")
    if len(wins) > 0:
        print(f"    MAE:  avg {wins['mae_r'].mean():+.2f}R  |  worst {wins['mae_r'].min():+.2f}R  |  "
              f"median {wins['mae_r'].median():+.2f}R")
        print(f"    MFE:  avg {wins['mfe_r'].mean():+.2f}R  |  best  {wins['mfe_r'].max():+.2f}R  |  "
              f"median {wins['mfe_r'].median():+.2f}R")

    print(f"\n  Losers ({len(losses)}):")
    if len(losses) > 0:
        print(f"    MAE:  avg {losses['mae_r'].mean():+.2f}R  |  worst {losses['mae_r'].min():+.2f}R  |  "
              f"median {losses['mae_r'].median():+.2f}R")
        print(f"    MFE:  avg {losses['mfe_r'].mean():+.2f}R  |  best  {losses['mfe_r'].max():+.2f}R  |  "
              f"median {losses['mfe_r'].median():+.2f}R")
        # How many losers went positive first?
        went_pos = losses[losses["mfe_r"] > 0]
        print(f"    Losers that went positive first: {len(went_pos)}/{len(losses)} "
              f"({len(went_pos)/len(losses)*100:.0f}%)  avg MFE before dying: {went_pos['mfe_r'].mean():+.2f}R" if len(went_pos) > 0 else "")

    # =====================================================================
    # LOSER PATTERN ANALYSIS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  LOSER PATTERN ANALYSIS — What separates winners from losers?")
    print("=" * 100)

    features = [
        ("gap_pct", "Gap %"),
        ("risk_pct", "Risk %"),
        ("body_ratio_c3_c1", "Body ratio C3/C1"),
        ("vol_ratio_c3_c1", "Vol ratio C3/C1"),
        ("vol_spike", "Vol spike (ramp/pre)"),
        ("ramp_pct", "Ramp %"),
        ("entry_minute", "Entry minute"),
        ("c1_body", "C1 body size"),
        ("c3_body", "C3 body size"),
    ]

    print(f"\n  {'Feature':<22} {'Winners':>10} {'Losers':>10} {'Delta':>10} {'Signal':>10}")
    print("  " + "-" * 65)
    for feat, label in features:
        w_avg = wins[feat].mean() if len(wins) > 0 else 0
        l_avg = losses[feat].mean() if len(losses) > 0 else 0
        delta = w_avg - l_avg
        signal = ""
        if abs(delta) > 0:
            pct_diff = delta / max(abs(w_avg), abs(l_avg), 0.001) * 100
            if abs(pct_diff) > 20:
                signal = "STRONG" if pct_diff > 0 else "WEAK"
            elif abs(pct_diff) > 10:
                signal = "moderate"
        print(f"  {label:<22} {w_avg:>10.2f} {l_avg:>10.2f} {delta:>+10.2f} {signal:>10}")

    # Body ratio filter test
    print(f"\n  Body Ratio C3/C1 Filter Test:")
    for thresh in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        filtered = df[df["body_ratio_c3_c1"] >= thresh]
        if len(filtered) < 5:
            continue
        f_wr = (filtered["pnl_r"] > 0).mean() * 100
        f_cum = filtered["pnl_r"].sum()
        print(f"    C3/C1 >= {thresh:.1f}:  {len(filtered):>3} trades | WR: {f_wr:.0f}% | Cum: {f_cum:+.1f}R")

    # Vol spike filter test
    print(f"\n  Vol Spike Filter Test (ramp_vol / pre_ramp_vol):")
    for thresh in [1.0, 2.0, 3.0, 5.0, 10.0]:
        filtered = df[df["vol_spike"] >= thresh]
        if len(filtered) < 5:
            continue
        f_wr = (filtered["pnl_r"] > 0).mean() * 100
        f_cum = filtered["pnl_r"].sum()
        print(f"    Spike >= {thresh:.0f}x:  {len(filtered):>3} trades | WR: {f_wr:.0f}% | Cum: {f_cum:+.1f}R")

    # Entry time filter
    print(f"\n  Entry Time Filter:")
    for label, lo, hi in [("09:30-10:00", 570, 600), ("10:00-10:30", 600, 630),
                           ("10:30-11:00", 630, 660), ("11:00-12:00", 660, 720),
                           ("12:00+", 720, 1440)]:
        filtered = df[(df["entry_minute"] >= lo) & (df["entry_minute"] < hi)]
        if len(filtered) < 3:
            continue
        f_wr = (filtered["pnl_r"] > 0).mean() * 100
        f_cum = filtered["pnl_r"].sum()
        print(f"    {label}:  {len(filtered):>3} trades | WR: {f_wr:.0f}% | Cum: {f_cum:+.1f}R")

    # =====================================================================
    # WORST LOSERS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  WORST LOSERS (trades where MFE was high but still lost)")
    print("=" * 100)
    if len(losses) > 0:
        worst = losses.nlargest(10, "mfe_r")[["ticker", "date", "gap_pct", "sl_method",
                                               "risk_pct", "pnl_r", "mae_r", "mfe_r",
                                               "body_ratio_c3_c1", "vol_spike"]]
        print(f"\n{worst.to_string(index=False)}")

    # =====================================================================
    # PER-BIN LOSER TRENDS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  PER-BIN LOSER TRENDS — What kills trades in each gap range?")
    print("=" * 100)

    for lo, hi, label in bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) < 5:
            continue
        sub_w = sub[sub["pnl_r"] > 0]
        sub_l = sub[sub["pnl_r"] <= 0]
        if len(sub_w) == 0 or len(sub_l) == 0:
            continue
        print(f"\n  {label} (n={len(sub)}, WR={len(sub_w)/len(sub)*100:.0f}%, Cum={sub['pnl_r'].sum():+.1f}R):")
        for feat, feat_label in [("ramp_pct", "Ramp%"), ("risk_pct", "Risk%"),
                                   ("vol_spike", "VolSpike"), ("ramp_efficiency", "RampEff"),
                                   ("body_ratio_c3_c1", "C3/C1"), ("entry_minute", "EntryMin"),
                                   ("c1_body_pct", "C1Body%"), ("c3_body_pct", "C3Body%")]:
            if feat not in sub.columns:
                continue
            wm = sub_w[feat].mean()
            lm = sub_l[feat].mean()
            delta = wm - lm
            pct = delta / max(abs(wm), abs(lm), 0.001) * 100
            flag = " ***" if abs(pct) > 25 else ""
            print(f"    {feat_label:<12} Win: {wm:>8.2f}  Loss: {lm:>8.2f}  Δ: {delta:>+8.2f} ({pct:>+5.0f}%){flag}")

    # =====================================================================
    # RAMP VOLATILITY DISTRIBUTIONS
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  RAMP VOLATILITY — Winners vs Losers")
    print("=" * 100)

    ramp_feats = [
        ("ramp_efficiency", "Ramp efficiency (body/range)"),
        ("ramp_pct", "Ramp % move"),
        ("c1_body_pct", "C1 body % of price"),
        ("c3_body_pct", "C3 body % of price"),
        ("c3_wick_top", "C3 upper wick (raw)"),
    ]
    for feat, feat_label in ramp_feats:
        if feat not in df.columns:
            continue
        w_vals = wins[feat].dropna()
        l_vals = losses[feat].dropna()
        if len(w_vals) < 3 or len(l_vals) < 3:
            continue
        print(f"\n  {feat_label}:")
        print(f"    Winners:  mean={w_vals.mean():.4f}  median={w_vals.median():.4f}  "
              f"std={w_vals.std():.4f}  25th={w_vals.quantile(0.25):.4f}  75th={w_vals.quantile(0.75):.4f}")
        print(f"    Losers:   mean={l_vals.mean():.4f}  median={l_vals.median():.4f}  "
              f"std={l_vals.std():.4f}  25th={l_vals.quantile(0.25):.4f}  75th={l_vals.quantile(0.75):.4f}")

    # =====================================================================
    # COMPOSITE FILTER TEST
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  COMPOSITE FILTER TESTS")
    print("=" * 100)

    filter_combos = [
        ("vol_spike >= 3 & entry >= 600", (df["vol_spike"] >= 3) & (df["entry_minute"] >= 600)),
        ("vol_spike >= 5 & entry >= 600", (df["vol_spike"] >= 5) & (df["entry_minute"] >= 600)),
        ("vol_spike >= 3 & gap >= 50", (df["vol_spike"] >= 3) & (df["gap_pct"] >= 50)),
        ("vol_spike >= 5 & gap >= 50", (df["vol_spike"] >= 5) & (df["gap_pct"] >= 50)),
        ("vol_spike >= 3 & gap 30-100", (df["vol_spike"] >= 3) & (df["gap_pct"] >= 30) & (df["gap_pct"] < 100)),
        ("gap >= 50 & entry >= 600", (df["gap_pct"] >= 50) & (df["entry_minute"] >= 600)),
        ("ramp_eff >= 0.5", df["ramp_efficiency"] >= 0.5),
        ("ramp_eff >= 0.5 & vol_spike >= 3", (df["ramp_efficiency"] >= 0.5) & (df["vol_spike"] >= 3)),
        ("c1_body_pct >= 1%", df["c1_body_pct"] >= 1.0),
        ("c1_body_pct >= 2%", df["c1_body_pct"] >= 2.0),
    ]
    print(f"\n  {'Filter':<40} {'N':>5} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'MaxDD':>7}")
    print("  " + "-" * 75)
    for label, mask in filter_combos:
        sub = df[mask]
        if len(sub) < 5:
            continue
        f_wr = (sub["pnl_r"] > 0).mean() * 100
        f_cum = sub["pnl_r"].sum()
        f_avg = sub["pnl_r"].mean()
        eq = sub["pnl_r"].cumsum()
        f_dd = (eq - eq.cummax()).min()
        print(f"  {label:<40} {len(sub):>5} {f_wr:>5.0f}% {f_avg:>+6.2f}R {f_cum:>+7.1f}R {f_dd:>+6.1f}R")

    # =====================================================================
    # CHARTS
    # =====================================================================

    fig = plt.figure(figsize=(20, 24))
    gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)

    # 1. Equity curve — hybrid vs baseline
    ax = fig.add_subplot(gs[0, :])
    eq_hybrid = df["pnl_r"].cumsum()
    eq_baseline = df["baseline_pnl_r"].cumsum()
    ax.plot(range(len(eq_hybrid)), eq_hybrid, color="#FF6F00", linewidth=2, label=f"Hybrid ({cum_r:+.1f}R)")
    ax.plot(range(len(eq_baseline)), eq_baseline, color="#2196F3", linewidth=2,
            label=f"Baseline ({bl_cum:+.1f}R)", alpha=0.7)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.fill_between(range(len(eq_hybrid)), eq_hybrid, alpha=0.15, color="#FF6F00")

    # Color dots by SL method (vectorized)
    sl_colors = {"vol_shelf": "#FF6F00", "lvn_ramp": "#9C27B0", "candle1": "#ef5350"}
    for sl_m, col in sl_colors.items():
        mask = df["sl_method"] == sl_m
        if mask.any():
            idxs = np.where(mask.values)[0]
            ax.scatter(idxs, eq_hybrid.values[idxs], color=col, s=15, zorder=3, alpha=0.7)

    # Max drawdown
    peak = eq_hybrid.cummax()
    dd = eq_hybrid - peak
    max_dd = dd.min()
    max_dd_idx = dd.idxmin()
    ax.annotate(f"Max DD: {max_dd:+.1f}R", xy=(max_dd_idx, eq_hybrid.iloc[max_dd_idx]),
                fontsize=10, color="red", fontweight="bold")

    ax.set_xlabel("Trade #", fontsize=11)
    ax.set_ylabel("Cumulative R", fontsize=11)
    ax.set_title(f"Equity Curve — Hybrid SL vs Baseline  |  {len(df)} trades  |  "
                 f"WR: {wr:.0f}%  |  Max DD: {max_dd:+.1f}R", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # 2. MAE/MFE scatter
    ax = fig.add_subplot(gs[1, 0])
    win_mask = df["pnl_r"] > 0
    ax.scatter(df[win_mask]["mae_r"], df[win_mask]["mfe_r"], color="#26a69a",
               alpha=0.6, s=40, label=f"Winners ({len(wins)})", edgecolors="white", linewidth=0.5)
    ax.scatter(df[~win_mask]["mae_r"], df[~win_mask]["mfe_r"], color="#ef5350",
               alpha=0.6, s=40, label=f"Losers ({len(losses)})", edgecolors="white", linewidth=0.5)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("MAE (R)", fontsize=10)
    ax.set_ylabel("MFE (R)", fontsize=10)
    ax.set_title("MAE vs MFE", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 3. Gap bin performance
    ax = fig.add_subplot(gs[1, 1])
    bin_labels = []
    bin_cums = []
    bin_wrs = []
    bin_ns = []
    for lo, hi, label in bins:
        sub = df[(df["gap_pct"] >= lo) & (df["gap_pct"] < hi)]
        if len(sub) == 0:
            continue
        bin_labels.append(label)
        bin_cums.append(sub["pnl_r"].sum())
        bin_wrs.append((sub["pnl_r"] > 0).mean() * 100)
        bin_ns.append(len(sub))
    colors = ["#26a69a" if c > 0 else "#ef5350" for c in bin_cums]
    bars_plt = ax.bar(range(len(bin_labels)), bin_cums, color=colors, edgecolor="white")
    ax.set_xticks(range(len(bin_labels)))
    ax.set_xticklabels(bin_labels, fontsize=9)
    for i, (c, w, n) in enumerate(zip(bin_cums, bin_wrs, bin_ns)):
        ax.text(i, c + 0.3 * (1 if c >= 0 else -1), f"{w:.0f}% WR\n(n={n})",
                ha="center", fontsize=8, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_ylabel("Cumulative R", fontsize=10)
    ax.set_title("Performance by Gap Size", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")

    # 4. SL method comparison
    ax = fig.add_subplot(gs[2, 0])
    sl_methods_list = ["vol_shelf", "lvn_ramp", "candle1"]
    sl_cum = [df[df["sl_method"] == m]["pnl_r"].sum() for m in sl_methods_list]
    sl_n = [len(df[df["sl_method"] == m]) for m in sl_methods_list]
    sl_wr = [(df[df["sl_method"] == m]["pnl_r"] > 0).mean() * 100
             if len(df[df["sl_method"] == m]) > 0 else 0 for m in sl_methods_list]
    sl_col = [sl_colors[m] for m in sl_methods_list]
    ax.bar(range(len(sl_methods_list)), sl_cum, color=sl_col, edgecolor="white")
    ax.set_xticks(range(len(sl_methods_list)))
    ax.set_xticklabels(sl_methods_list, fontsize=10)
    for i, (c, w, n) in enumerate(zip(sl_cum, sl_wr, sl_n)):
        ax.text(i, c + 0.3, f"{w:.0f}% WR\n(n={n})", ha="center", fontsize=9, fontweight="bold")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_ylabel("Cumulative R", fontsize=10)
    ax.set_title("Cumulative R by SL Method", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2, axis="y")

    # 5. PnL distribution histogram
    ax = fig.add_subplot(gs[2, 1])
    pnl_bins = np.arange(-2, 8, 0.5)
    ax.hist(df["pnl_r"], bins=pnl_bins, color="#90CAF9", edgecolor="white", alpha=0.8)
    ax.axvline(x=0, color="black", linewidth=1)
    ax.axvline(x=df["pnl_r"].mean(), color="#FF6F00", linewidth=2, linestyle="--",
               label=f"Mean: {avg_r:+.2f}R")
    ax.set_xlabel("PnL (R)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title("PnL Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 6. Body ratio C3/C1 vs outcome
    ax = fig.add_subplot(gs[3, 0])
    ax.scatter(df[win_mask]["body_ratio_c3_c1"], df[win_mask]["pnl_r"], color="#26a69a",
               alpha=0.6, s=40, label="Winners")
    ax.scatter(df[~win_mask]["body_ratio_c3_c1"], df[~win_mask]["pnl_r"], color="#ef5350",
               alpha=0.6, s=40, label="Losers")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Body Ratio C3/C1", fontsize=10)
    ax.set_ylabel("PnL (R)", fontsize=10)
    ax.set_title("Body Ratio C3/C1 vs Outcome", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 7. Entry time vs outcome
    ax = fig.add_subplot(gs[3, 1])
    ax.scatter(df[win_mask]["entry_minute"], df[win_mask]["pnl_r"], color="#26a69a",
               alpha=0.6, s=40, label="Winners")
    ax.scatter(df[~win_mask]["entry_minute"], df[~win_mask]["pnl_r"], color="#ef5350",
               alpha=0.6, s=40, label="Losers")
    ax.axhline(y=0, color="black", linewidth=0.5)
    time_ticks = [570, 600, 630, 660, 720, 780, 840, 900]
    time_labels = ["9:30", "10:00", "10:30", "11:00", "12:00", "13:00", "14:00", "15:00"]
    ax.set_xticks(time_ticks)
    ax.set_xticklabels(time_labels, fontsize=8)
    ax.set_xlabel("Entry Time", fontsize=10)
    ax.set_ylabel("PnL (R)", fontsize=10)
    ax.set_title("Entry Time vs Outcome", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.suptitle(f"Penny Gapper Hybrid SL — {len(df)} trades, 12mo", fontsize=15, fontweight="bold", y=0.98)
    plt.savefig(os.path.join(out_dir, "hybrid_full_analysis.png"), dpi=150, bbox_inches="tight")
    plt.close()

    log.info("Saved: %s/hybrid_full_analysis.png", out_dir)
    log.info("Saved: %s/hybrid_results.parquet", out_dir)


if __name__ == "__main__":
    main()
