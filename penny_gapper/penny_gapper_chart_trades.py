"""
Penny Gapper Trade Charts — 1m Candlestick with Entry/SL/TP Overlay
====================================================================
Fetches 1m bars for specific trades and plots candlestick charts with
entry, SL, TP lines and exit markers.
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
    """Find the first 3-candle ramp and return entry info."""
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
            return {
                "entry_idx": entry_idx,
                "ramp_start_idx": i,
                "entry_price": bars_rth.iloc[entry_idx]["close"],
                "sl_candle3": bars_rth.iloc[entry_idx]["low"],
                "sl_candle2": bars_rth.iloc[i + 1]["low"] if min_ramp >= 2 else bars_rth.iloc[entry_idx]["low"],
                "sl_candle1": bars_rth.iloc[i]["low"],
                "sl_ramp_low": ramp_bars["low"].min(),
                "ramp_high": ramp_bars["high"].max(),
            }
    return None


def simulate_exit(bars_rth, entry_idx, entry_price, sl, rr):
    """Find where SL or TP gets hit."""
    risk = entry_price - sl
    if risk <= 0:
        return None, None, None
    tp = entry_price + risk * rr

    for j in range(entry_idx + 1, len(bars_rth)):
        bar = bars_rth.iloc[j]
        if bar["low"] <= sl:
            return j, sl, "STOP"
        if bar["high"] >= tp:
            return j, tp, "TP"

    # EOD
    last_idx = len(bars_rth) - 1
    return last_idx, bars_rth.iloc[last_idx]["close"], "EOD"


def plot_trade(bars_rth, setup, ticker, date, gap_pct, sl_method, rr, out_path,
               window_before=5, window_after=30):
    """Plot candlestick chart with entry/SL/TP overlay."""
    entry_idx = setup["entry_idx"]
    entry_price = setup["entry_price"]
    ramp_start = setup["ramp_start_idx"]

    sl_key = f"sl_{sl_method}"
    sl = setup.get(sl_key, setup["sl_candle3"])

    risk = entry_price - sl
    if risk <= 0:
        return
    tp = entry_price + risk * rr

    # Find exit
    exit_idx, exit_price, exit_type = simulate_exit(bars_rth, entry_idx, entry_price, sl, rr)
    if exit_idx is None:
        return

    # Window
    start = max(0, ramp_start - window_before)
    end = min(len(bars_rth), exit_idx + window_after)
    window = bars_rth.iloc[start:end].copy().reset_index(drop=True)

    # Adjust indices to window
    entry_win = entry_idx - start
    exit_win = exit_idx - start
    ramp_start_win = ramp_start - start

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), height_ratios=[3, 1],
                                    gridspec_kw={"hspace": 0.08})

    # --- Candlestick chart ---
    for i, row in window.iterrows():
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        is_green = c >= o
        color = "#26a69a" if is_green else "#ef5350"
        edge_color = "#1b7a6e" if is_green else "#c62828"

        # Wick
        ax1.plot([i, i], [l, h], color=edge_color, linewidth=0.8, zorder=1)
        # Body
        body_bottom = min(o, c)
        body_height = abs(c - o)
        if body_height < 0.0001:
            body_height = 0.0001
        rect = plt.Rectangle((i - 0.35, body_bottom), 0.7, body_height,
                               facecolor=color, edgecolor=edge_color, linewidth=0.8, zorder=2)
        ax1.add_patch(rect)

        # Highlight ramp candles
        if ramp_start_win <= i <= entry_win:
            rect2 = plt.Rectangle((i - 0.45, l - risk * 0.02), 0.9,
                                   h - l + risk * 0.04,
                                   facecolor="none", edgecolor="#FFA726",
                                   linewidth=2.0, linestyle="--", zorder=3, alpha=0.7)
            ax1.add_patch(rect2)

    # Entry line
    ax1.axhline(y=entry_price, color="#2196F3", linewidth=1.5, linestyle="-", alpha=0.8,
                label=f"Entry ${entry_price:.4f}")
    ax1.axvline(x=entry_win, color="#2196F3", linewidth=0.8, linestyle=":", alpha=0.5)

    # SL line
    ax1.axhline(y=sl, color="#ef5350", linewidth=1.5, linestyle="--", alpha=0.8,
                label=f"SL ${sl:.4f} ({sl_method})")

    # TP line
    ax1.axhline(y=tp, color="#26a69a", linewidth=1.5, linestyle="--", alpha=0.8,
                label=f"TP ${tp:.4f} ({rr}R)")

    # SL shading
    ax1.axhspan(sl, entry_price, alpha=0.05, color="red")
    # TP shading
    ax1.axhspan(entry_price, tp, alpha=0.05, color="green")

    # Entry marker
    ax1.plot(entry_win, entry_price, marker="^", color="#2196F3", markersize=14, zorder=5)

    # Exit marker
    exit_color = "#26a69a" if exit_type == "TP" else "#ef5350" if exit_type == "STOP" else "#FF9800"
    exit_marker = "v" if exit_type == "STOP" else "*" if exit_type == "TP" else "s"
    exit_ms = 16 if exit_type == "TP" else 14
    ax1.plot(exit_win, exit_price, marker=exit_marker, color=exit_color,
             markersize=exit_ms, zorder=5, markeredgecolor="white", markeredgewidth=1)

    # Also show candle1 SL for reference if using different SL
    if sl_method != "candle1":
        sl_c1 = setup["sl_candle1"]
        ax1.axhline(y=sl_c1, color="#FF9800", linewidth=1.0, linestyle=":", alpha=0.6,
                     label=f"SL candle1 ${sl_c1:.4f} (ref)")

    # Result text
    pnl_r = (exit_price - entry_price) / risk
    result_text = f"{exit_type}  {pnl_r:+.2f}R"
    result_color = "#26a69a" if pnl_r > 0 else "#ef5350"
    ax1.text(exit_win + 1, exit_price, result_text, fontsize=11, fontweight="bold",
             color=result_color, va="center")

    # Time labels
    time_labels = [window.iloc[i]["timestamp"].strftime("%H:%M") for i in range(len(window))]
    tick_positions = list(range(0, len(window), max(1, len(window) // 15)))
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels([time_labels[i] for i in tick_positions], rotation=45, fontsize=8)

    ax1.set_ylabel("Price ($)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax1.set_title(f"{ticker}  |  {date}  |  Gap {gap_pct:+.0f}%  |  SL: {sl_method}  |  "
                  f"Risk: {risk/entry_price*100:.1f}%  |  {rr}R target  |  {result_text}",
                  fontsize=13, fontweight="bold", pad=10)
    ax1.grid(True, alpha=0.15)
    ax1.set_xlim(-1, len(window))

    # Pad y-axis
    all_lows = window["low"].min()
    all_highs = window["high"].max()
    y_pad = (all_highs - all_lows) * 0.1
    ax1.set_ylim(min(all_lows, sl) - y_pad, max(all_highs, tp) + y_pad)

    # --- Volume bars ---
    for i, row in window.iterrows():
        is_green = row["close"] >= row["open"]
        color = "#26a69a" if is_green else "#ef5350"
        ax2.bar(i, row["volume"], width=0.7, color=color, alpha=0.7, edgecolor="none")

    # Highlight ramp volume
    for i in range(max(0, ramp_start_win), entry_win + 1):
        if i < len(window):
            ax2.bar(i, window.iloc[i]["volume"], width=0.7, color="#FFA726", alpha=0.5,
                    edgecolor="#FFA726", linewidth=1.5)

    ax2.axvline(x=entry_win, color="#2196F3", linewidth=0.8, linestyle=":", alpha=0.5)
    ax2.set_ylabel("Volume", fontsize=10)
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels([time_labels[i] for i in tick_positions], rotation=45, fontsize=8)
    ax2.set_xlim(-1, len(window))
    ax2.grid(True, alpha=0.15)

    # Format volume axis
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}K" if x < 1e6 else f"{x/1e6:.1f}M"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_charts")
    os.makedirs(out_dir, exist_ok=True)

    # Load trade results to get gap info
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()

    # Trades to chart — the ones from our analysis
    trades_to_plot = [
        # Winners
        {"ticker": "SEGG",  "date": "2026-01-14", "gap_pct": 70,  "label": "WINNER"},
        {"ticker": "FATBP", "date": "2026-02-02", "gap_pct": 71,  "label": "WINNER"},
        {"ticker": "OBAI",  "date": "2026-02-17", "gap_pct": 86,  "label": "WINNER"},
        {"ticker": "ABP",   "date": "2026-02-10", "gap_pct": 68,  "label": "WINNER"},
        {"ticker": "ROLR",  "date": "2026-01-14", "gap_pct": 340, "label": "WINNER"},
        {"ticker": "BVC",   "date": "2026-01-05", "gap_pct": 893, "label": "WINNER"},
        # Losers
        {"ticker": "GVH",   "date": "2026-02-17", "gap_pct": 59,  "label": "LOSER"},
        {"ticker": "FATBB", "date": "2026-01-30", "gap_pct": 444, "label": "LOSER"},
        {"ticker": "CCHH",  "date": "2026-02-06", "gap_pct": 69,  "label": "LOSER"},
        {"ticker": "SVACW", "date": "2026-01-22", "gap_pct": 212, "label": "LOSER"},
        {"ticker": "CCHH",  "date": "2026-01-20", "gap_pct": 51,  "label": "LOSER"},
        {"ticker": "AEVAW", "date": "2026-01-06", "gap_pct": 52,  "label": "LOSER"},
    ]

    for idx, t in enumerate(trades_to_plot):
        ticker, date, gap_pct, label = t["ticker"], t["date"], t["gap_pct"], t["label"]
        print(f"\n[{idx+1}/{len(trades_to_plot)}] {ticker} {date} ({label})...")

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
        print(f"  Entry: ${entry:.4f} at bar {setup['entry_idx']} "
              f"| SL3: ${setup['sl_candle3']:.4f} "
              f"| SL1: ${setup['sl_candle1']:.4f} "
              f"| Ramp low: ${setup['sl_ramp_low']:.4f}")

        # Plot with current SL (candle3_low) at 2R
        fname = f"{idx+1:02d}_{label}_{ticker}_{date}_c3sl_2R.png"
        plot_trade(rth, setup, ticker, date, gap_pct, "candle3",
                   rr=2.0, out_path=os.path.join(out_dir, fname))

        # Plot with candle1_low SL at 2R
        fname2 = f"{idx+1:02d}_{label}_{ticker}_{date}_c1sl_2R.png"
        plot_trade(rth, setup, ticker, date, gap_pct, "candle1",
                   rr=2.0, out_path=os.path.join(out_dir, fname2))

        # Plot with candle1_low at 3R
        fname3 = f"{idx+1:02d}_{label}_{ticker}_{date}_c1sl_3R.png"
        plot_trade(rth, setup, ticker, date, gap_pct, "candle1",
                   rr=3.0, out_path=os.path.join(out_dir, fname3))

        if (idx + 1) % 3 == 0:
            tm.sleep(0.15)

    print(f"\nDone! Charts saved to {out_dir}/")


if __name__ == "__main__":
    main()
