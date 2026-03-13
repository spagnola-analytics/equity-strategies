"""
Penny Gapper — Runner-Optimization Grid Search + Walk-Forward Validation
=========================================================================
Rebuilds setups from cached 1m bars, computes per-trade features,
simulates baseline vs conditional wider-hold fib ratchet profiles,
runs threshold grid search, and validates via anchored walk-forward.

No forward-looking bias:
  - Entry from completed 1m bars only
  - Entry fill: adverse model max(signal_close, next_open)
  - Bar processing: stop checks first, then ratchet update
  - Only closed RTH bars used
"""
from __future__ import annotations

import os
import sys
import time as tm

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dotenv import load_dotenv
load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(__file__) or "."
GRID_RESULTS = os.path.join(SCRIPT_DIR, "outputs", "penny_grid_test", "grid_results.parquet")
BAR_CACHE_DIR = os.path.join(SCRIPT_DIR, "outputs", "bar_cache")
OUT_DIR = os.path.join(SCRIPT_DIR, "outputs", "penny_runner_score_grid_walkforward")

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY") or ""
POLYGON_BASE = "https://api.polygon.io"

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()
MIN_RAMP = 3
MAX_RISK_PCT = 0.30

# ─── Fib profiles ─────────────────────────────────────────────────────────
BASELINE_FIBS = [0.03, 0.08, 0.38]
BASELINE_ALLOCS = [0.25, 0.35, 0.40]

PROFILES = {
    "baseline": {"fibs": [0.03, 0.08, 0.38], "allocs": [0.25, 0.35, 0.40]},
    "mild":     {"fibs": [0.04, 0.10, 0.42], "allocs": [0.25, 0.35, 0.40]},
    "wide":     {"fibs": [0.05, 0.12, 0.45], "allocs": [0.25, 0.35, 0.40]},
}

# ─── Threshold grid ───────────────────────────────────────────────────────
BODY_RATIO_THRESHOLDS = [1.2, 1.5, 2.0, 2.5, 3.0]
VOL_SPIKE_THRESHOLDS = [2.0, 3.0, 5.0]
GAP_PCT_THRESHOLDS = [70, 100, 150]
ACTIVATION_DELAYS = [0.0, 0.25, 0.5, 0.75]

# ─── HTTP session for Polygon ─────────────────────────────────────────────
import requests
_session = requests.Session()


# =====================================================================
# BAR LOADING
# =====================================================================

def load_bars(ticker: str, date_str: str) -> pd.DataFrame:
    """Load 1m bars from cache or Polygon API."""
    cache_path = os.path.join(BAR_CACHE_DIR, f"{ticker}_{date_str}.parquet")
    if os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        if df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize("US/Eastern")
        return df

    if not POLYGON_API_KEY:
        return pd.DataFrame()

    url = f"{POLYGON_BASE}/v2/aggs/ticker/{ticker}/range/1/minute/{date_str}/{date_str}"
    r = _session.get(url, params={
        "adjusted": "true", "sort": "asc", "limit": 50000,
        "apiKey": POLYGON_API_KEY,
    }, timeout=30)
    if r.status_code == 429:
        tm.sleep(5)
        r = _session.get(url, params={
            "adjusted": "true", "sort": "asc", "limit": 50000,
            "apiKey": POLYGON_API_KEY,
        }, timeout=30)
    if r.status_code != 200:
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
    df = pd.DataFrame(rows)
    # Cache for future use
    os.makedirs(BAR_CACHE_DIR, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def get_rth_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Filter to RTH bars only."""
    if bars.empty:
        return bars
    mask = (bars["timestamp"].dt.time >= RTH_START) & (bars["timestamp"].dt.time <= RTH_END)
    return bars[mask].reset_index(drop=True)


# =====================================================================
# RAMP DETECTION
# =====================================================================

def find_ramp(bars_rth: pd.DataFrame) -> dict | None:
    """Detect first valid 3-candle ramp. Returns setup dict or None."""
    n = len(bars_rth)
    for i in range(n - MIN_RAMP):
        ok = True
        for j in range(MIN_RAMP):
            bar = bars_rth.iloc[i + j]
            if bar["close"] <= bar["open"]:
                ok = False
                break
            if j > 0 and bar["close"] < bars_rth.iloc[i + j - 1]["close"]:
                ok = False
                break
        if not ok:
            continue

        entry_idx = i + MIN_RAMP - 1
        ramp_bars = bars_rth.iloc[i:entry_idx + 1]
        entry_price = float(bars_rth.iloc[entry_idx]["close"])
        sl = float(bars_rth.iloc[i]["low"])
        risk = entry_price - sl
        if risk <= 0 or (risk / entry_price) > MAX_RISK_PCT:
            continue

        c1 = bars_rth.iloc[i]
        c3 = bars_rth.iloc[entry_idx]
        c1_body = abs(float(c1["close"]) - float(c1["open"]))
        c3_body = abs(float(c3["close"]) - float(c3["open"]))
        ramp_total_vol = float(ramp_bars["volume"].sum())
        pre_idx = max(0, i - 1)
        pre_vol = float(bars_rth.iloc[pre_idx]["volume"])
        entry_minute = int(bars_rth.iloc[entry_idx]["timestamp"].hour * 60 +
                           bars_rth.iloc[entry_idx]["timestamp"].minute)

        return {
            "entry_idx": entry_idx,
            "ramp_start_idx": i,
            "entry_price": entry_price,
            "stop_loss": sl,
            "risk": risk,
            "ramp_low": float(ramp_bars["low"].min()),
            "c1_body": c1_body,
            "c3_body": c3_body,
            "body_ratio_c3_c1": c3_body / c1_body if c1_body > 0 else 0.0,
            "ramp_total_vol": ramp_total_vol,
            "pre_ramp_vol": pre_vol,
            "vol_spike": ramp_total_vol / pre_vol if pre_vol > 0 else 0.0,
            "entry_minute": entry_minute,
            "entry_volume": int(bars_rth.iloc[entry_idx]["volume"]),
        }
    return None


# =====================================================================
# FIB RATCHET SIMULATION (parity with live trader)
# =====================================================================

def sim_fib_ratchet(bars_rth: pd.DataFrame, entry_idx: int,
                    entry: float, sl: float, ramp_low: float,
                    fib_levels: list[float], allocs: list[float],
                    activation_delay_r: float = 0.0) -> float:
    """
    Simulate fib ratchet trade from entry_idx forward.

    Conservative bar sequencing (no lookahead):
      1. Check stops on existing SLs using bar low
      2. Update highest watermark
      3. Recompute ratchet SLs

    activation_delay_r: ratchet only activates after MFE >= this R threshold.
    Until then, layers keep their initial SL.
    """
    risk = entry - sl
    if risk <= 0:
        return 0.0

    highest = entry
    layers = [{"fib": f, "alloc": a, "sl": sl, "active": True, "pnl_r": 0.0}
              for f, a in zip(fib_levels, allocs)]
    ratchet_activated = (activation_delay_r <= 0.0)

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        bar_low = float(b["low"])
        bar_high = float(b["high"])

        # Step 1: Check stops on EXISTING SLs first (conservative)
        for i_layer, layer in enumerate(layers):
            if not layer["active"]:
                continue
            if bar_low <= layer["sl"]:
                layer["active"] = False
                layer["pnl_r"] = (layer["sl"] - entry) / risk
                # Cascade: bump remaining layers
                for rem in layers[i_layer + 1:]:
                    if rem["active"]:
                        rem["sl"] = max(rem["sl"], layer["sl"])

        if all(not l["active"] for l in layers):
            break

        # Step 2: Update highest watermark
        if bar_high > highest:
            highest = bar_high

        # Step 3: Check activation threshold
        if not ratchet_activated:
            mfe_r = (highest - entry) / risk
            if mfe_r >= activation_delay_r:
                ratchet_activated = True

        # Step 4: Recompute ratchet SLs (only if activated)
        if ratchet_activated:
            for layer in layers:
                if not layer["active"]:
                    continue
                fib_sl = highest - layer["fib"] * (highest - ramp_low)
                layer["sl"] = max(layer["sl"], fib_sl)

    # EOD: close remaining layers at last bar close
    eod = float(bars_rth.iloc[-1]["close"])
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk

    return sum(l["alloc"] * l["pnl_r"] for l in layers)


# =====================================================================
# SETUP BUILDER
# =====================================================================

def build_setups(universe: pd.DataFrame) -> pd.DataFrame:
    """Rebuild setups from bar cache with per-trade features."""
    rows = []
    n = len(universe)
    skipped = 0

    for idx, row in universe.iterrows():
        ticker = row["ticker"]
        date_str = row["date"]
        gap_pct = row["gap_pct"]

        bars = load_bars(ticker, date_str)
        if bars.empty:
            skipped += 1
            continue

        rth = get_rth_bars(bars)
        if len(rth) < MIN_RAMP + 1:
            skipped += 1
            continue

        setup = find_ramp(rth)
        if setup is None:
            skipped += 1
            continue

        entry_idx = setup["entry_idx"]
        # Adverse entry model: entry = max(signal_close, next_open)
        if entry_idx + 1 < len(rth):
            next_open = float(rth.iloc[entry_idx + 1]["open"])
            entry_fill = max(setup["entry_price"], next_open)
            sim_start_idx = entry_idx + 1  # simulate from bar AFTER signal
        else:
            skipped += 1
            continue

        sl = setup["stop_loss"]
        risk = entry_fill - sl
        if risk <= 0:
            skipped += 1
            continue

        rows.append({
            "ticker": ticker,
            "date": date_str,
            "gap_pct": gap_pct,
            "entry_fill": entry_fill,
            "signal_close": setup["entry_price"],
            "next_open": next_open,
            "stop_loss": sl,
            "risk": risk,
            "ramp_low": setup["ramp_low"],
            "entry_idx": entry_idx,
            "sim_start_idx": sim_start_idx,
            "body_ratio_c3_c1": setup["body_ratio_c3_c1"],
            "vol_spike": setup["vol_spike"],
            "entry_minute": setup["entry_minute"],
        })

    print(f"  Built {len(rows)} setups ({skipped} skipped)")
    return pd.DataFrame(rows)


# =====================================================================
# SIMULATE ALL TRADES FOR A GIVEN CONFIG
# =====================================================================

def simulate_trades(setups: pd.DataFrame,
                    family: str,
                    body_ratio_thresh: float,
                    vol_spike_thresh: float,
                    gap_pct_thresh: float,
                    activation_delay: float) -> pd.DataFrame:
    """
    Run fib ratchet simulation for each setup.
    If thresholds met → use family profile + activation delay.
    Else → use baseline profile.
    """
    baseline = PROFILES["baseline"]
    wider = PROFILES[family]
    results = []

    for _, s in setups.iterrows():
        ticker = s["ticker"]
        date_str = s["date"]
        entry_fill = s["entry_fill"]
        sl = s["stop_loss"]
        ramp_low = s["ramp_low"]
        sim_start_idx = int(s["sim_start_idx"])

        bars = load_bars(ticker, date_str)
        if bars.empty:
            continue
        rth = get_rth_bars(bars)
        if sim_start_idx >= len(rth):
            continue

        # Determine profile
        passes = (s["body_ratio_c3_c1"] >= body_ratio_thresh and
                  s["vol_spike"] >= vol_spike_thresh and
                  s["gap_pct"] >= gap_pct_thresh)

        if passes:
            fibs = wider["fibs"]
            allocs = wider["allocs"]
            delay = activation_delay
            used_profile = family
        else:
            fibs = baseline["fibs"]
            allocs = baseline["allocs"]
            delay = 0.0
            used_profile = "baseline"

        pnl_r = sim_fib_ratchet(rth, sim_start_idx - 1, entry_fill, sl, ramp_low,
                                fibs, allocs, activation_delay_r=delay)

        results.append({
            "ticker": ticker,
            "date": date_str,
            "gap_pct": s["gap_pct"],
            "entry_fill": entry_fill,
            "stop_loss": sl,
            "risk": s["risk"],
            "pnl_r": pnl_r,
            "profile_used": used_profile,
            "body_ratio_c3_c1": s["body_ratio_c3_c1"],
            "vol_spike": s["vol_spike"],
            "entry_minute": s["entry_minute"],
        })

    return pd.DataFrame(results)


def compute_metrics(trades: pd.DataFrame) -> dict:
    """Compute summary metrics from trades DataFrame."""
    if trades.empty:
        return {"trades": 0, "wr_pct": 0, "avg_r": 0, "cum_r": 0,
                "max_dd_r": 0, "profit_factor": 0, "switch_rate": 0}
    n = len(trades)
    wins = (trades["pnl_r"] >= 0).sum()
    wr = wins / n * 100
    avg_r = trades["pnl_r"].mean()
    cum_r = trades["pnl_r"].sum()

    # Max drawdown in R
    equity = trades["pnl_r"].cumsum()
    peak = equity.cummax()
    dd = equity - peak
    max_dd_r = abs(dd.min()) if len(dd) > 0 else 0

    # Profit factor
    gross_win = trades.loc[trades["pnl_r"] > 0, "pnl_r"].sum()
    gross_loss = abs(trades.loc[trades["pnl_r"] < 0, "pnl_r"].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else (999 if gross_win > 0 else 0)

    # Switch rate
    switch = 0
    if "profile_used" in trades.columns:
        switch = (trades["profile_used"] != "baseline").sum() / n * 100

    return {
        "trades": n,
        "wr_pct": round(wr, 2),
        "avg_r": round(avg_r, 4),
        "cum_r": round(cum_r, 2),
        "max_dd_r": round(max_dd_r, 2),
        "profit_factor": round(pf, 3),
        "switch_rate": round(switch, 1),
    }


# =====================================================================
# GRID SEARCH
# =====================================================================

def run_grid_search(setups: pd.DataFrame) -> pd.DataFrame:
    """Run full grid search over all parameter combinations."""
    configs = []
    total = (len(["baseline"]) +
             len(["mild", "wide"]) *
             len(BODY_RATIO_THRESHOLDS) *
             len(VOL_SPIKE_THRESHOLDS) *
             len(GAP_PCT_THRESHOLDS) *
             len(ACTIVATION_DELAYS))
    print(f"  Grid: {total} configs to test")

    # Pre-simulate baseline (no switching)
    baseline_trades = simulate_trades(setups, "baseline",
                                      body_ratio_thresh=9999,
                                      vol_spike_thresh=9999,
                                      gap_pct_thresh=9999,
                                      activation_delay=0.0)
    baseline_metrics = compute_metrics(baseline_trades)
    baseline_metrics["config"] = "baseline"
    baseline_metrics["family"] = "baseline"
    baseline_metrics["body_ratio_thresh"] = 0
    baseline_metrics["vol_spike_thresh"] = 0
    baseline_metrics["gap_pct_thresh"] = 0
    baseline_metrics["activation_delay"] = 0
    configs.append(baseline_metrics)

    done = 1
    for family in ["mild", "wide"]:
        for br in BODY_RATIO_THRESHOLDS:
            for vs in VOL_SPIKE_THRESHOLDS:
                for gp in GAP_PCT_THRESHOLDS:
                    for ad in ACTIVATION_DELAYS:
                        trades = simulate_trades(setups, family,
                                                 body_ratio_thresh=br,
                                                 vol_spike_thresh=vs,
                                                 gap_pct_thresh=gp,
                                                 activation_delay=ad)
                        m = compute_metrics(trades)
                        config_name = f"{family}_br{br}_vs{vs}_gp{gp}_ad{ad}"
                        m["config"] = config_name
                        m["family"] = family
                        m["body_ratio_thresh"] = br
                        m["vol_spike_thresh"] = vs
                        m["gap_pct_thresh"] = gp
                        m["activation_delay"] = ad
                        configs.append(m)
                        done += 1
                        if done % 50 == 0:
                            print(f"    {done}/{total} configs done...")

    return pd.DataFrame(configs)


# =====================================================================
# WALK-FORWARD VALIDATION
# =====================================================================

def walk_forward(setups: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Anchored walk-forward with 3 expanding folds.
    Each fold: pick best config on train by cum_r (tie-break avg_r, lower DD).
    Apply to test set. Return fold results + aggregate OOS trades.
    """
    setups_sorted = setups.sort_values("date").reset_index(drop=True)
    n = len(setups_sorted)

    # Fold boundaries (expanding window)
    splits = [
        (0, int(n * 0.60), int(n * 0.60), int(n * 0.7333)),
        (0, int(n * 0.7333), int(n * 0.7333), int(n * 0.8666)),
        (0, int(n * 0.8666), int(n * 0.8666), n),
    ]

    fold_results = []
    oos_trades_all = []

    for fold_i, (train_start, train_end, test_start, test_end) in enumerate(splits):
        train = setups_sorted.iloc[train_start:train_end].copy()
        test = setups_sorted.iloc[test_start:test_end].copy()

        print(f"\n  Fold {fold_i+1}: train={len(train)} ({train['date'].min()}-{train['date'].max()}), "
              f"test={len(test)} ({test['date'].min()}-{test['date'].max()})")

        # Find best config on train set
        best_config = None
        best_cum_r = -999
        best_avg_r = -999
        best_dd = 999

        # Test baseline on train
        bl_trades = simulate_trades(train, "baseline",
                                    body_ratio_thresh=9999,
                                    vol_spike_thresh=9999,
                                    gap_pct_thresh=9999,
                                    activation_delay=0.0)
        bl_m = compute_metrics(bl_trades)
        best_config = {"family": "baseline", "body_ratio_thresh": 9999,
                       "vol_spike_thresh": 9999, "gap_pct_thresh": 9999,
                       "activation_delay": 0.0}
        best_cum_r = bl_m["cum_r"]
        best_avg_r = bl_m["avg_r"]
        best_dd = bl_m["max_dd_r"]

        for family in ["mild", "wide"]:
            for br in BODY_RATIO_THRESHOLDS:
                for vs in VOL_SPIKE_THRESHOLDS:
                    for gp in GAP_PCT_THRESHOLDS:
                        for ad in ACTIVATION_DELAYS:
                            tr = simulate_trades(train, family,
                                                 body_ratio_thresh=br,
                                                 vol_spike_thresh=vs,
                                                 gap_pct_thresh=gp,
                                                 activation_delay=ad)
                            m = compute_metrics(tr)
                            # Selection: cum_r > best, or tie -> avg_r > best, or tie -> lower DD
                            better = False
                            if m["cum_r"] > best_cum_r:
                                better = True
                            elif m["cum_r"] == best_cum_r:
                                if m["avg_r"] > best_avg_r:
                                    better = True
                                elif m["avg_r"] == best_avg_r and m["max_dd_r"] < best_dd:
                                    better = True
                            if better:
                                best_config = {
                                    "family": family,
                                    "body_ratio_thresh": br,
                                    "vol_spike_thresh": vs,
                                    "gap_pct_thresh": gp,
                                    "activation_delay": ad,
                                }
                                best_cum_r = m["cum_r"]
                                best_avg_r = m["avg_r"]
                                best_dd = m["max_dd_r"]

        # Apply best config to test set
        test_trades = simulate_trades(test, best_config["family"],
                                      body_ratio_thresh=best_config["body_ratio_thresh"],
                                      vol_spike_thresh=best_config["vol_spike_thresh"],
                                      gap_pct_thresh=best_config["gap_pct_thresh"],
                                      activation_delay=best_config["activation_delay"])
        test_m = compute_metrics(test_trades)

        # Baseline on test for comparison
        bl_test = simulate_trades(test, "baseline",
                                  body_ratio_thresh=9999,
                                  vol_spike_thresh=9999,
                                  gap_pct_thresh=9999,
                                  activation_delay=0.0)
        bl_test_m = compute_metrics(bl_test)

        config_str = (f"{best_config['family']}_br{best_config['body_ratio_thresh']}"
                      f"_vs{best_config['vol_spike_thresh']}"
                      f"_gp{best_config['gap_pct_thresh']}"
                      f"_ad{best_config['activation_delay']}")

        fold_results.append({
            "fold": fold_i + 1,
            "train_n": len(train),
            "test_n": len(test),
            "train_dates": f"{train['date'].min()}-{train['date'].max()}",
            "test_dates": f"{test['date'].min()}-{test['date'].max()}",
            "best_config": config_str,
            "train_cum_r": best_cum_r,
            "train_avg_r": best_avg_r,
            "oos_trades": test_m["trades"],
            "oos_wr_pct": test_m["wr_pct"],
            "oos_avg_r": test_m["avg_r"],
            "oos_cum_r": test_m["cum_r"],
            "oos_max_dd_r": test_m["max_dd_r"],
            "oos_pf": test_m["profit_factor"],
            "oos_switch_rate": test_m["switch_rate"],
            "bl_oos_cum_r": bl_test_m["cum_r"],
            "bl_oos_avg_r": bl_test_m["avg_r"],
            "oos_lift_r": round(test_m["cum_r"] - bl_test_m["cum_r"], 2),
        })

        if not test_trades.empty:
            test_trades["fold"] = fold_i + 1
            oos_trades_all.append(test_trades)

        print(f"    Best train config: {config_str} (cum_r={best_cum_r:.2f})")
        print(f"    OOS: cum_r={test_m['cum_r']:.2f} vs baseline={bl_test_m['cum_r']:.2f} "
              f"(lift={test_m['cum_r'] - bl_test_m['cum_r']:+.2f}R)")

    fold_df = pd.DataFrame(fold_results)
    oos_trades_df = pd.concat(oos_trades_all, ignore_index=True) if oos_trades_all else pd.DataFrame()
    return fold_df, oos_trades_df


# =====================================================================
# CHARTING
# =====================================================================

def plot_equity(baseline_trades: pd.DataFrame, best_trades: pd.DataFrame,
                label_best: str, path: str, title: str = "Equity Comparison"):
    """Plot cumulative R equity curves."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), height_ratios=[3, 1],
                                    sharex=True)
    fig.suptitle(title, fontsize=13)

    bl_eq = baseline_trades["pnl_r"].cumsum().values
    best_eq = best_trades["pnl_r"].cumsum().values

    ax1.plot(range(len(bl_eq)), bl_eq, label="Baseline", color="gray", alpha=0.7)
    ax1.plot(range(len(best_eq)), best_eq, label=label_best, color="#2196f3", linewidth=1.5)
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_ylabel("Cumulative R")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Drawdown
    bl_peak = pd.Series(bl_eq).cummax()
    bl_dd = bl_eq - bl_peak.values
    best_peak = pd.Series(best_eq).cummax()
    best_dd = best_eq - best_peak.values

    ax2.fill_between(range(len(bl_dd)), bl_dd, 0, alpha=0.3, color="gray", label="Baseline DD")
    ax2.fill_between(range(len(best_dd)), best_dd, 0, alpha=0.3, color="#2196f3", label=f"{label_best} DD")
    ax2.set_ylabel("Drawdown (R)")
    ax2.set_xlabel("Trade #")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap(grid_df: pd.DataFrame, path: str):
    """Plot heatmap of body_ratio vs activation_delay for best family."""
    # Find best family
    non_bl = grid_df[grid_df["family"] != "baseline"]
    if non_bl.empty:
        return
    best_family = non_bl.sort_values("cum_r", ascending=False).iloc[0]["family"]
    subset = non_bl[non_bl["family"] == best_family]

    # Aggregate: for each (body_ratio, activation_delay), take max cum_r over (vol_spike, gap_pct)
    pivot_data = subset.groupby(["body_ratio_thresh", "activation_delay"])["cum_r"].max().reset_index()
    pivot = pivot_data.pivot(index="body_ratio_thresh", columns="activation_delay", values="cum_r")

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   extent=[pivot.columns.min() - 0.05, pivot.columns.max() + 0.05,
                           pivot.index.max() + 0.2, pivot.index.min() - 0.2])
    ax.set_xlabel("Activation Delay (R)")
    ax.set_ylabel("Body Ratio Threshold")
    ax.set_title(f"Cum R Heatmap — {best_family} family (max over vol_spike, gap_pct)")
    ax.set_xticks(pivot.columns)
    ax.set_yticks(pivot.index)
    fig.colorbar(im, ax=ax, label="Cum R")

    # Annotate cells
    for i, br in enumerate(pivot.index):
        for j, ad in enumerate(pivot.columns):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(ad, br, f"{val:.1f}", ha="center", va="center", fontsize=8,
                        color="black" if abs(val) < pivot.values.max() * 0.5 else "white")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =====================================================================
# MAIN
# =====================================================================

def main():
    t0 = tm.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load universe
    print("Loading universe from grid_results (candle1+fib_tight)...")
    grid = pd.read_parquet(GRID_RESULTS)
    universe = grid[grid["combo"] == "candle1+fib_tight"][["ticker", "date", "gap_pct"]].copy()
    universe = universe.drop_duplicates(subset=["ticker", "date"]).reset_index(drop=True)
    print(f"  {len(universe)} unique ticker/date setups")

    # Build setups with features
    print("\nRebuilding setups from bar cache...")
    setups = build_setups(universe)
    if setups.empty:
        print("ERROR: No setups built. Check bar cache.")
        return

    setups = setups.sort_values("date").reset_index(drop=True)
    print(f"  Final: {len(setups)} setups, dates {setups['date'].min()} - {setups['date'].max()}")
    print(f"  Feature ranges:")
    print(f"    body_ratio_c3_c1: {setups['body_ratio_c3_c1'].describe()[['min','25%','50%','75%','max']].to_dict()}")
    print(f"    vol_spike:        {setups['vol_spike'].describe()[['min','25%','50%','75%','max']].to_dict()}")
    print(f"    gap_pct:          {setups['gap_pct'].describe()[['min','25%','50%','75%','max']].to_dict()}")

    # ── Full-sample grid search ──────────────────────────────────
    print("\n" + "="*60)
    print("FULL-SAMPLE GRID SEARCH")
    print("="*60)
    grid_df = run_grid_search(setups)

    # Sort by cum_r descending
    grid_df = grid_df.sort_values("cum_r", ascending=False).reset_index(drop=True)

    # Baseline metrics
    bl_row = grid_df[grid_df["config"] == "baseline"].iloc[0]
    print(f"\n  BASELINE: trades={bl_row['trades']} WR={bl_row['wr_pct']:.1f}% "
          f"avg_r={bl_row['avg_r']:.4f} cum_r={bl_row['cum_r']:.2f} "
          f"maxDD={bl_row['max_dd_r']:.2f} PF={bl_row['profit_factor']:.3f}")

    # Best config
    best_row = grid_df.iloc[0]
    print(f"\n  BEST: {best_row['config']}")
    print(f"    trades={best_row['trades']} WR={best_row['wr_pct']:.1f}% "
          f"avg_r={best_row['avg_r']:.4f} cum_r={best_row['cum_r']:.2f} "
          f"maxDD={best_row['max_dd_r']:.2f} PF={best_row['profit_factor']:.3f} "
          f"switch={best_row['switch_rate']:.1f}%")
    print(f"    Lift vs baseline: {best_row['cum_r'] - bl_row['cum_r']:+.2f}R")

    # Save grid outputs
    grid_df.to_csv(os.path.join(OUT_DIR, "summary_full.csv"), index=False)
    grid_df.head(25).to_csv(os.path.join(OUT_DIR, "top_configs_by_cumr.csv"), index=False)
    grid_df.sort_values("avg_r", ascending=False).head(25).to_csv(
        os.path.join(OUT_DIR, "top_configs_by_avgr.csv"), index=False)

    # Baseline vs best comparison
    bl_vs_best = pd.DataFrame([
        {"label": "baseline", **{k: bl_row[k] for k in
         ["trades", "wr_pct", "avg_r", "cum_r", "max_dd_r", "profit_factor", "switch_rate"]}},
        {"label": best_row["config"], **{k: best_row[k] for k in
         ["trades", "wr_pct", "avg_r", "cum_r", "max_dd_r", "profit_factor", "switch_rate"]}},
    ])
    bl_vs_best.to_csv(os.path.join(OUT_DIR, "baseline_vs_best_fullsample.csv"), index=False)

    # Simulate best config trades for export + chart
    best_cfg = grid_df.iloc[0]
    best_trades = simulate_trades(setups, best_cfg["family"],
                                  body_ratio_thresh=best_cfg["body_ratio_thresh"],
                                  vol_spike_thresh=best_cfg["vol_spike_thresh"],
                                  gap_pct_thresh=best_cfg["gap_pct_thresh"],
                                  activation_delay=best_cfg["activation_delay"])
    best_trades.to_csv(os.path.join(OUT_DIR, "trades_best_fullsample.csv"), index=False)

    # Baseline trades
    bl_trades = simulate_trades(setups, "baseline",
                                body_ratio_thresh=9999,
                                vol_spike_thresh=9999,
                                gap_pct_thresh=9999,
                                activation_delay=0.0)

    # Equity chart
    plot_equity(bl_trades, best_trades,
                label_best=best_cfg["config"],
                path=os.path.join(OUT_DIR, "equity_baseline_vs_best_fullsample.png"),
                title=f"Full Sample: Baseline vs {best_cfg['config']}")

    # Heatmap
    plot_heatmap(grid_df, os.path.join(OUT_DIR, "heatmap_ratio_vs_activation_best_family.png"))

    # ── Walk-Forward Validation ──────────────────────────────────
    print("\n" + "="*60)
    print("WALK-FORWARD VALIDATION (3 expanding folds)")
    print("="*60)
    fold_df, oos_trades = walk_forward(setups)

    fold_df.to_csv(os.path.join(OUT_DIR, "walkforward_fold_results.csv"), index=False)

    if not oos_trades.empty:
        oos_trades.to_csv(os.path.join(OUT_DIR, "trades_walkforward_oos.csv"), index=False)

    # Aggregate OOS metrics
    if not oos_trades.empty:
        oos_m = compute_metrics(oos_trades)

        # OOS baseline: simulate baseline on same dates
        oos_dates = oos_trades[["ticker", "date"]].drop_duplicates()
        oos_setups = setups.merge(oos_dates, on=["ticker", "date"], how="inner")
        bl_oos_trades = simulate_trades(oos_setups, "baseline",
                                        body_ratio_thresh=9999,
                                        vol_spike_thresh=9999,
                                        gap_pct_thresh=9999,
                                        activation_delay=0.0)
        bl_oos_m = compute_metrics(bl_oos_trades)

        oos_summary = pd.DataFrame([
            {"label": "baseline_oos", **bl_oos_m},
            {"label": "walkforward_oos", **oos_m},
        ])
        oos_summary.to_csv(os.path.join(OUT_DIR, "walkforward_oos_summary.csv"), index=False)

        # OOS equity chart
        if not bl_oos_trades.empty:
            plot_equity(bl_oos_trades, oos_trades,
                        label_best="WF-OOS Selected",
                        path=os.path.join(OUT_DIR, "equity_walkforward_oos_vs_baseline.png"),
                        title="Walk-Forward OOS: Selected Config vs Baseline")

        print(f"\n  OOS AGGREGATE: trades={oos_m['trades']} WR={oos_m['wr_pct']:.1f}% "
              f"avg_r={oos_m['avg_r']:.4f} cum_r={oos_m['cum_r']:.2f} "
              f"maxDD={oos_m['max_dd_r']:.2f} PF={oos_m['profit_factor']:.3f}")
        print(f"  BL OOS:        trades={bl_oos_m['trades']} WR={bl_oos_m['wr_pct']:.1f}% "
              f"avg_r={bl_oos_m['avg_r']:.4f} cum_r={bl_oos_m['cum_r']:.2f}")
        print(f"  OOS lift: {oos_m['cum_r'] - bl_oos_m['cum_r']:+.2f}R")
    else:
        print("\n  WARNING: No OOS trades generated")

    # ── Final Verdict ────────────────────────────────────────────
    print("\n" + "="*60)
    print("VERDICT")
    print("="*60)

    fs_beats = best_row["cum_r"] > bl_row["cum_r"]
    print(f"  Full-sample: best config {'BEATS' if fs_beats else 'DOES NOT BEAT'} "
          f"baseline ({best_row['cum_r']:.2f}R vs {bl_row['cum_r']:.2f}R)")

    if not oos_trades.empty:
        oos_beats = oos_m["cum_r"] > bl_oos_m["cum_r"]
        print(f"  Walk-forward OOS: {'BEATS' if oos_beats else 'DOES NOT BEAT'} "
              f"baseline ({oos_m['cum_r']:.2f}R vs {bl_oos_m['cum_r']:.2f}R)")

        if fs_beats and oos_beats:
            print("  -> PROMISING: Full-sample edge confirmed in OOS walk-forward")
        elif fs_beats and not oos_beats:
            print("  -> OVERFIT: Full-sample edge vanishes out-of-sample")
        elif not fs_beats:
            print("  -> NO EDGE: Conditional switching does not improve on baseline")

    elapsed = tm.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()
