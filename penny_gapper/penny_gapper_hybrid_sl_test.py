"""
Penny Gapper — Hybrid Microstructure SL (vol_shelf → LVN → candle1)
====================================================================
Visual verification on select trades, then full backtest with equity + MAE/MFE.

SL cascade:
  1. vol_shelf: price where cumulative volume drops > 60% (sharp support cliff)
  2. lvn_ramp: highest LVN (air pocket, <= 0.3x avg vol) below entry from ramp context
  3. candle1 low: fallback — first ramp candle's low

Exit cascade (context-dependent):
  - Vol increasing + gap >= 100%: tsl_2x (let runners run)
  - Vol increasing OR gap >= 100%: multimodal 5R
  - Default: fixed_3R (shelf's best combo) if shelf/LVN, else multimodal 2R/5R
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
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch

load_dotenv()
POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()

# =====================================================================
# DATA + SETUP DETECTION (reused from vpoc_sl_test)
# =====================================================================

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


# =====================================================================
# VOLUME PROFILE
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
        "bin_width": bin_width,
        "vpoc": bin_centers[vpoc_idx], "avg_vol": avg_vol,
        "hvn_prices": bin_centers[hvn_mask].tolist(),
        "lvn_prices": bin_centers[lvn_mask].tolist(),
        "price_low": price_low, "price_high": price_high,
    }


# =====================================================================
# HYBRID SL CASCADE
# =====================================================================

def compute_shelf_sl(vp, entry_price, min_risk_pct=0.02, max_risk_pct=0.25):
    """SL just below the volume shelf — where cumulative vol drops > 60%."""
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
    """SL at highest LVN (air pocket) below entry."""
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
    """
    Cascade: vol_shelf → lvn_ramp → candle1_low.
    Returns (sl_price, sl_method_name, volume_profile_or_None).
    """
    vp = build_volume_profile(bars_rth, entry_idx, n_bins=50)

    # Tier 1: vol shelf
    shelf_sl = compute_shelf_sl(vp, entry_price)
    if shelf_sl is not None:
        return shelf_sl, "vol_shelf", vp

    # Tier 2: LVN from ramp context
    vp_ramp = build_volume_profile(bars_rth, entry_idx, n_bins=30,
                                    lookback_bars=entry_idx + 1)
    lvn_sl = compute_lvn_sl(vp_ramp, entry_price)
    if lvn_sl is not None:
        return lvn_sl, "lvn_ramp", vp

    # Tier 3: candle1 low
    return candle1_low, "candle1", vp


# =====================================================================
# EXIT SIMS
# =====================================================================

def sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr):
    """Returns (pnl_r, exit_idx, exit_price, exit_type)."""
    risk = entry - sl
    if risk <= 0:
        return -1.0, entry_idx + 1, sl, "SL"
    tp = entry + risk * rr
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= sl:
            return -1.0, j, sl, "SL"
        if b["high"] >= tp:
            return rr, j, tp, "TP"
    eod_price = bars_rth.iloc[-1]["close"]
    return (eod_price - entry) / risk, len(bars_rth) - 1, eod_price, "EOD"


def sim_multimodal(bars_rth, entry_idx, entry, sl, vol_incr):
    rr = 5.0 if vol_incr else 2.0
    return sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr)


def sim_tsl_2x(bars_rth, entry_idx, entry, sl):
    """Flat % TSL at 2x initial risk %."""
    risk = entry - sl
    if risk <= 0:
        return -1.0, entry_idx + 1, sl, "SL"
    trail_pct = (risk / entry) * 2.0
    highest = entry
    current_sl = sl
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk, j, current_sl, "TSL"
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest * (1.0 - trail_pct))
    eod_price = bars_rth.iloc[-1]["close"]
    return (eod_price - entry) / risk, len(bars_rth) - 1, eod_price, "EOD"


def hybrid_exit(bars_rth, entry_idx, entry, sl, vol_incr, gap_pct, sl_method):
    """
    Context-dependent exit:
      - vol_incr AND gap >= 100%: tsl_2x (let it rip)
      - vol_incr OR gap >= 100%: multimodal 5R
      - shelf/lvn SL: fixed_3R (best combo from test)
      - candle1 SL: multimodal 2R/5R
    """
    if vol_incr and gap_pct >= 100:
        pnl_r, exit_idx, exit_price, exit_type = sim_tsl_2x(bars_rth, entry_idx, entry, sl)
        return pnl_r, exit_idx, exit_price, exit_type, "tsl_2x"

    if vol_incr or gap_pct >= 100:
        pnl_r, exit_idx, exit_price, exit_type = sim_fixed_rr(bars_rth, entry_idx, entry, sl, 5.0)
        return pnl_r, exit_idx, exit_price, exit_type, "fixed_5R"

    if sl_method in ("vol_shelf", "lvn_ramp"):
        pnl_r, exit_idx, exit_price, exit_type = sim_fixed_rr(bars_rth, entry_idx, entry, sl, 3.0)
        return pnl_r, exit_idx, exit_price, exit_type, "fixed_3R"

    # candle1 default → multimodal
    pnl_r, exit_idx, exit_price, exit_type = sim_multimodal(bars_rth, entry_idx, entry, sl, vol_incr)
    return pnl_r, exit_idx, exit_price, exit_type, "multimodal"


# =====================================================================
# CHARTING — 1m candles + volume profile + SL/TP overlay
# =====================================================================

def plot_hybrid_trade(bars_rth, setup, sl, sl_method, vp,
                      exit_idx, exit_price, exit_type, exit_method,
                      pnl_r, ticker, date, gap_pct, out_path,
                      window_before=5, window_after=30):
    entry_idx = setup["entry_idx"]
    entry = setup["entry_price"]
    ramp_start = setup["ramp_start_idx"]
    c1_sl = setup["stop_loss"]
    risk = entry - sl

    if sl_method in ("vol_shelf", "lvn_ramp"):
        tp_rr = 3.0
    else:
        tp_rr = 5.0 if setup["vol_increasing"] else 2.0
    tp = entry + risk * tp_rr

    # Window bounds
    start = max(0, ramp_start - window_before)
    end = min(len(bars_rth), exit_idx + window_after)
    window = bars_rth.iloc[start:end].copy().reset_index(drop=True)
    ei_win = entry_idx - start
    ex_win = exit_idx - start
    rs_win = ramp_start - start

    fig, axes = plt.subplots(1, 2, figsize=(20, 10),
                              gridspec_kw={"width_ratios": [3, 1]})
    ax1 = axes[0]

    # --- Candlestick ---
    for i, row in window.iterrows():
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        is_green = c >= o
        color = "#26a69a" if is_green else "#ef5350"
        edge = "#1b7a6e" if is_green else "#c62828"
        ax1.plot([i, i], [l, h], color=edge, linewidth=0.8, zorder=1)
        body_bottom = min(o, c)
        body_height = max(abs(c - o), 0.0001)
        rect = plt.Rectangle((i - 0.35, body_bottom), 0.7, body_height,
                               facecolor=color, edgecolor=edge, linewidth=0.8, zorder=2)
        ax1.add_patch(rect)

        # Highlight ramp
        if rs_win <= i <= ei_win:
            rect2 = plt.Rectangle((i - 0.45, l - risk * 0.02), 0.9,
                                   h - l + risk * 0.04,
                                   facecolor="none", edgecolor="#FFA726",
                                   linewidth=2.0, linestyle="--", zorder=3, alpha=0.7)
            ax1.add_patch(rect2)

    # Entry
    ax1.axhline(y=entry, color="#2196F3", linewidth=1.8, linestyle="-", alpha=0.9,
                label=f"Entry ${entry:.4f}")
    ax1.axvline(x=ei_win, color="#2196F3", linewidth=0.8, linestyle=":", alpha=0.5)

    # Hybrid SL
    sl_colors = {"vol_shelf": "#FF6F00", "lvn_ramp": "#9C27B0", "candle1": "#ef5350"}
    sl_col = sl_colors.get(sl_method, "#ef5350")
    ax1.axhline(y=sl, color=sl_col, linewidth=2.0, linestyle="--", alpha=0.9,
                label=f"SL ${sl:.4f} ({sl_method})")

    # Also show candle1 SL for reference if different
    if sl_method != "candle1":
        ax1.axhline(y=c1_sl, color="#ef5350", linewidth=1.0, linestyle=":", alpha=0.5,
                     label=f"Candle1 SL ${c1_sl:.4f} (ref)")

    # TP line
    ax1.axhline(y=tp, color="#26a69a", linewidth=1.5, linestyle="--", alpha=0.8,
                label=f"TP ${tp:.4f} ({tp_rr:.0f}R)")

    # SL/TP shading
    ax1.axhspan(sl, entry, alpha=0.05, color="red")
    ax1.axhspan(entry, tp, alpha=0.05, color="green")

    # Entry marker
    ax1.plot(ei_win, entry, marker="^", color="#2196F3", markersize=14, zorder=5)

    # Exit marker
    exit_color = "#26a69a" if pnl_r > 0 else "#ef5350" if pnl_r < 0 else "#FF9800"
    exit_marker = "*" if exit_type == "TP" else "v" if exit_type == "SL" else "s"
    exit_ms = 16 if exit_type == "TP" else 14
    ax1.plot(ex_win, exit_price, marker=exit_marker, color=exit_color,
             markersize=exit_ms, zorder=5, markeredgecolor="white", markeredgewidth=1)

    # Result text
    result_text = f"{exit_type}  {pnl_r:+.2f}R"
    result_color = "#26a69a" if pnl_r > 0 else "#ef5350"
    ax1.text(ex_win + 1, exit_price, result_text, fontsize=12, fontweight="bold",
             color=result_color, va="center")

    # Time labels
    time_labels = [window.iloc[i]["timestamp"].strftime("%H:%M") for i in range(len(window))]
    tick_positions = list(range(0, len(window), max(1, len(window) // 15)))
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([time_labels[i] for i in tick_positions], rotation=45, fontsize=8)
    ax1.set_ylabel("Price ($)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)

    vol_tag = "VOL+" if setup["vol_increasing"] else ""
    ax1.set_title(
        f"{ticker}  |  {date}  |  Gap {gap_pct:+.0f}%  |  SL: {sl_method}  |  "
        f"Risk: {risk / entry * 100:.1f}%  |  Exit: {exit_method}  |  {result_text}  {vol_tag}",
        fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.15)
    ax1.set_xlim(-1, len(window))

    all_lows = window["low"].min()
    all_highs = window["high"].max()
    y_pad = (all_highs - all_lows) * 0.1
    ax1.set_ylim(min(all_lows, sl) - y_pad, max(all_highs, tp) + y_pad)

    # --- Volume Profile (right panel) ---
    ax2 = axes[1]
    if vp is not None:
        bin_centers = vp["bin_centers"]
        volumes = vp["volumes"]
        bw = vp["bin_width"]
        avg_vol = vp["avg_vol"]

        # Color bins by type: HVN=orange, LVN=purple, normal=blue
        colors = []
        for i_b in range(len(bin_centers)):
            v = volumes[i_b]
            if v >= avg_vol * 1.5:
                colors.append("#FF9800")  # HVN
            elif v <= avg_vol * 0.3:
                colors.append("#CE93D8")  # LVN
            else:
                colors.append("#90CAF9")  # normal

        ax2.barh(bin_centers, volumes, height=bw * 0.95, color=colors,
                 edgecolor="white", linewidth=0.3, alpha=0.85)

        # Entry + SL lines
        ax2.axhline(y=entry, color="#2196F3", linewidth=1.5, label="Entry")
        ax2.axhline(y=sl, color=sl_col, linewidth=2.0, linestyle="--",
                     label=f"SL ({sl_method})")
        if sl_method != "candle1":
            ax2.axhline(y=c1_sl, color="#ef5350", linewidth=1.0, linestyle=":",
                         alpha=0.5, label="Candle1 ref")
        ax2.axhline(y=vp["vpoc"], color="#F44336", linewidth=1, linestyle=":",
                     alpha=0.6, label=f"VPOC ${vp['vpoc']:.4f}")

        ax2.set_xlabel("Volume", fontsize=10)
        ax2.set_title("Volume Profile\n(orange=HVN, purple=LVN)", fontsize=10, fontweight="bold")
        ax2.legend(fontsize=7, loc="upper right")
        ax2.set_ylim(ax1.get_ylim())
        ax2.yaxis.set_visible(False)
    else:
        ax2.text(0.5, 0.5, "No volume\nprofile", transform=ax2.transAxes,
                 ha="center", va="center", fontsize=14, color="gray")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out_path}")


# =====================================================================
# MAIN — visual verification on select trades
# =====================================================================

def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_hybrid_sl")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path)
    agg = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()

    # Select test trades: mix of shelf/LVN/candle1, winners/losers
    test_trades = [
        # Shelf winners
        {"ticker": "ROLR",  "date": "2026-01-14", "gap_pct": 340, "expect": "shelf winner"},
        {"ticker": "GDRZF", "date": "2026-01-05", "gap_pct": 89,  "expect": "shelf winner"},
        # Shelf loser
        {"ticker": "FATBB", "date": "2026-01-30", "gap_pct": 444, "expect": "shelf loser"},
        # LVN trades
        {"ticker": "BATL",  "date": "2026-01-26", "gap_pct": 55,  "expect": "LVN trade"},
        # Candle1 fallback
        {"ticker": "SEGG",  "date": "2026-01-14", "gap_pct": 70,  "expect": "candle1 winner"},
        {"ticker": "GVH",   "date": "2026-02-17", "gap_pct": 59,  "expect": "candle1 loser"},
    ]

    print("=" * 90)
    print("  HYBRID SL VISUAL VERIFICATION")
    print("  Cascade: vol_shelf → lvn_ramp → candle1")
    print("=" * 90)

    results = []

    for idx, t in enumerate(test_trades):
        ticker, date, gap_pct = t["ticker"], t["date"], t["gap_pct"]
        print(f"\n[{idx+1}/{len(test_trades)}] {ticker} {date} — {t['expect']}")

        bars = get_bars_1m(ticker, date)
        if bars.empty:
            print(f"  No bars for {ticker} {date}")
            continue

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            print(f"  Too few RTH bars: {len(rth)}")
            continue

        setup = find_ramp_and_entry(rth)
        if setup is None:
            print(f"  No ramp found")
            continue

        entry = setup["entry_price"]
        c1_sl = setup["stop_loss"]
        vol_incr = setup["vol_increasing"]

        # Hybrid SL
        sl, sl_method, vp = hybrid_sl(rth, setup["entry_idx"], entry, c1_sl, setup["ramp_low"])
        risk = entry - sl
        risk_pct = risk / entry * 100

        print(f"  Entry: ${entry:.4f} | SL: ${sl:.4f} ({sl_method}) | Risk: {risk_pct:.1f}%"
              f" | Candle1 SL: ${c1_sl:.4f} | Vol+: {vol_incr}")

        # Hybrid exit
        pnl_r, exit_idx, exit_price, exit_type, exit_method = hybrid_exit(
            rth, setup["entry_idx"], entry, sl, vol_incr, gap_pct, sl_method)

        print(f"  Exit: ${exit_price:.4f} ({exit_type}) via {exit_method} → {pnl_r:+.2f}R")

        results.append({
            "ticker": ticker, "date": date, "gap_pct": gap_pct,
            "entry": entry, "sl": sl, "sl_method": sl_method,
            "risk_pct": risk_pct, "vol_increasing": vol_incr,
            "exit_method": exit_method, "exit_type": exit_type,
            "exit_price": exit_price, "pnl_r": pnl_r,
        })

        # Chart
        fname = f"{idx+1:02d}_{ticker}_{date}_{sl_method}_{pnl_r:+.1f}R.png"
        plot_hybrid_trade(rth, setup, sl, sl_method, vp,
                          exit_idx, exit_price, exit_type, exit_method,
                          pnl_r, ticker, date, gap_pct,
                          os.path.join(out_dir, fname))

        if (idx + 1) % 3 == 0:
            tm.sleep(0.15)

    # Summary table
    print(f"\n{'=' * 90}")
    print("  VERIFICATION SUMMARY")
    print(f"{'=' * 90}")
    print(f"  {'Ticker':<8} {'Date':<12} {'SL Method':<12} {'Risk%':>6} {'Exit':>10} "
          f"{'Type':>5} {'PnL R':>8} {'Vol+':>5}")
    print("  " + "-" * 75)
    for r in results:
        print(f"  {r['ticker']:<8} {r['date']:<12} {r['sl_method']:<12} "
              f"{r['risk_pct']:>5.1f}% {r['exit_method']:>10} {r['exit_type']:>5} "
              f"{r['pnl_r']:>+7.2f}R {'Y' if r['vol_increasing'] else 'N':>5}")

    total_r = sum(r["pnl_r"] for r in results)
    wins = sum(1 for r in results if r["pnl_r"] > 0)
    n = len(results)
    print(f"\n  Total: {total_r:+.2f}R | WR: {wins}/{n} ({wins/n*100:.0f}%) | "
          f"Avg: {total_r/n:+.2f}R")

    shelf_count = sum(1 for r in results if r["sl_method"] == "vol_shelf")
    lvn_count = sum(1 for r in results if r["sl_method"] == "lvn_ramp")
    c1_count = sum(1 for r in results if r["sl_method"] == "candle1")
    print(f"  SL cascade: {shelf_count} shelf, {lvn_count} LVN, {c1_count} candle1")

    print(f"\nCharts saved to {out_dir}/")


if __name__ == "__main__":
    main()
