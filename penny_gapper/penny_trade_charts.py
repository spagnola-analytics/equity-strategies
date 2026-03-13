"""
Penny Gapper Trade Charts — Candlestick visualization of fib_tight trades
=========================================================================
Shows actual 1m candles with entry, stop loss, fib layers, and MFE annotations.
Groups trades into: Big Runners, Normal Wins, Losses
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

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
            return {
                "entry_idx": entry_idx, "ramp_start_idx": i,
                "entry_price": entry_price, "stop_loss": sl,
                "risk": risk, "ramp_low": ramp_bars["low"].min(),
            }
    return None


def sim_fib_tight_detailed(bars_rth, entry_idx, entry, sl, ramp_low):
    """Returns per-layer exit info for annotation."""
    risk = entry - sl
    if risk <= 0:
        return 0.0, [], 0.0
    fib_levels = [0.10, 0.20, 0.38]
    allocs = [0.25, 0.35, 0.40]
    highest = entry
    layers = [{"fib": f, "alloc": a, "sl": sl, "active": True,
               "pnl_r": 0.0, "exit_bar": None, "exit_price": None}
              for f, a in zip(fib_levels, allocs)]

    mfe_price = entry
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["high"] > highest:
            highest = b["high"]
        if b["high"] > mfe_price:
            mfe_price = b["high"]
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
                layer["exit_price"] = layer["sl"]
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
            layer["exit_price"] = eod
    total = sum(l["alloc"] * l["pnl_r"] for l in layers)
    return total, layers, mfe_price


def draw_candlestick_chart(ax, bars_rth, setup, layers, trade_info, mfe_price,
                           show_bars=90):
    """Draw candlestick chart with entry/exit annotations."""
    entry_idx = setup["entry_idx"]
    entry = setup["entry_price"]
    sl = setup["stop_loss"]
    risk = setup["risk"]
    ramp_low = setup["ramp_low"]

    # Determine chart window: start a few bars before ramp, end after last exit
    start_bar = max(0, setup["ramp_start_idx"] - 3)
    last_exit = max((l["exit_bar"] for l in layers if l["exit_bar"] is not None), default=entry_idx + 30)
    # Show enough to see the full move
    end_bar = min(len(bars_rth), max(last_exit + 10, entry_idx + show_bars))
    window = bars_rth.iloc[start_bar:end_bar].reset_index(drop=True)
    adj_entry_idx = entry_idx - start_bar
    adj_ramp_start = setup["ramp_start_idx"] - start_bar

    # Draw candles
    width = 0.6
    for i, (_, bar) in enumerate(window.iterrows()):
        color = "#26a69a" if bar["close"] >= bar["open"] else "#ef5350"
        body_bottom = min(bar["open"], bar["close"])
        body_top = max(bar["open"], bar["close"])
        body_height = max(body_top - body_bottom, (bar["high"] - bar["low"]) * 0.005)

        # Wick
        ax.plot([i, i], [bar["low"], bar["high"]], color=color, linewidth=0.7, zorder=1)
        # Body
        ax.bar(i, body_height, bottom=body_bottom, width=width,
               color=color, edgecolor=color, linewidth=0.5, zorder=2)

    # Highlight ramp candles
    for j in range(adj_ramp_start, adj_entry_idx + 1):
        ax.axvspan(j - 0.4, j + 0.4, alpha=0.08, color="#2196F3", zorder=0)

    # Entry line
    ax.axhline(y=entry, color="#2196F3", linewidth=1.5, linestyle="--", alpha=0.8, zorder=3)
    ax.text(len(window) - 1, entry, f"  Entry ${entry:.2f}", color="#2196F3",
            fontsize=7, fontweight="bold", va="bottom", ha="right", zorder=4)

    # Stop loss line
    ax.axhline(y=sl, color="#ef5350", linewidth=1.5, linestyle="--", alpha=0.8, zorder=3)
    ax.text(len(window) - 1, sl, f"  SL ${sl:.2f}", color="#ef5350",
            fontsize=7, fontweight="bold", va="top", ha="right", zorder=4)

    # MFE line
    ax.axhline(y=mfe_price, color="#FF9800", linewidth=1, linestyle=":", alpha=0.6, zorder=3)
    mfe_r = (mfe_price - entry) / risk
    ax.text(0, mfe_price, f"MFE ${mfe_price:.2f} ({mfe_r:+.1f}R) ",
            color="#FF9800", fontsize=6, va="bottom", ha="left", zorder=4)

    # Layer exits
    layer_colors = ["#4CAF50", "#FF9800", "#9C27B0"]
    layer_names = ["L1 (25%)", "L2 (35%)", "L3 (40%)"]
    for i_l, layer in enumerate(layers):
        if layer["exit_bar"] is not None:
            adj_exit = layer["exit_bar"] - start_bar
            if 0 <= adj_exit < len(window):
                ax.plot(adj_exit, layer["exit_price"], marker="v", color=layer_colors[i_l],
                        markersize=8, zorder=5)
                ax.annotate(f"{layer_names[i_l]}\n{layer['pnl_r']:+.2f}R",
                           xy=(adj_exit, layer["exit_price"]),
                           xytext=(adj_exit + 2, layer["exit_price"] + risk * 0.3 * (i_l + 1)),
                           fontsize=6, color=layer_colors[i_l], fontweight="bold",
                           arrowprops=dict(arrowstyle="-", color=layer_colors[i_l],
                                         lw=0.5, alpha=0.5),
                           zorder=5)

    # Entry marker
    ax.plot(adj_entry_idx, entry, marker="^", color="#2196F3", markersize=10, zorder=6)

    # X-axis time labels
    tick_positions = list(range(0, len(window), max(1, len(window) // 10)))
    tick_labels = []
    for pos in tick_positions:
        if pos < len(window):
            ts = window.iloc[pos]["timestamp"]
            if hasattr(ts, "strftime"):
                tick_labels.append(ts.strftime("%H:%M"))
            else:
                tick_labels.append(str(pos))
        else:
            tick_labels.append("")
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=6, rotation=45)

    # Title
    pnl = sum(l["alloc"] * l["pnl_r"] for l in layers)
    ticker = trade_info["ticker"]
    date = trade_info["date"]
    gap_pct = trade_info["gap_pct"]
    vol_spike = trade_info.get("vol_spike", 0)
    title = (f"{ticker} — {date} — gap {gap_pct:.0f}% — "
             f"PnL {pnl:+.2f}R — MFE {mfe_r:+.1f}R — "
             f"vol_spike {vol_spike:.1f}x — risk {risk/entry*100:.1f}%")
    ax.set_title(title, fontsize=8, fontweight="bold", pad=8)
    ax.set_ylabel("Price ($)", fontsize=7)
    ax.grid(True, alpha=0.15)
    ax.tick_params(axis="y", labelsize=7)


def draw_volume_subplot(ax, bars_rth, setup, show_bars=90):
    """Draw volume bars under candlestick chart."""
    start_bar = max(0, setup["ramp_start_idx"] - 3)
    end_bar = min(len(bars_rth), start_bar + show_bars)
    window = bars_rth.iloc[start_bar:end_bar].reset_index(drop=True)
    adj_entry_idx = setup["entry_idx"] - start_bar
    adj_ramp_start = setup["ramp_start_idx"] - start_bar

    for i, (_, bar) in enumerate(window.iterrows()):
        color = "#26a69a" if bar["close"] >= bar["open"] else "#ef5350"
        alpha = 0.8 if adj_ramp_start <= i <= adj_entry_idx else 0.4
        ax.bar(i, bar["volume"], width=0.6, color=color, alpha=alpha)

    ax.set_ylabel("Vol", fontsize=6)
    ax.tick_params(axis="both", labelsize=5)
    ax.set_xlim(-1, len(window))
    ax.grid(True, alpha=0.1, axis="y")


def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_trade_charts")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet("outputs/penny_fib_tight/fib_tight_results.parquet")

    # Select trades for each category
    # Big runners: MFE >= 10R, sorted by MFE
    big_runners = df[df["mfe_r"] >= 10].nlargest(8, "mfe_r")
    # Medium runners: MFE 5-10R
    med_runners = df[(df["mfe_r"] >= 5) & (df["mfe_r"] < 10)].nlargest(8, "mfe_r")
    # Normal wins: MFE 1-3R, fib_tight > 0, diverse gap bins
    normal_wins = df[(df["fib_tight"] > 0) & (df["mfe_r"] >= 0.5) & (df["mfe_r"] < 3)]
    normal_sample = normal_wins.sample(min(8, len(normal_wins)), random_state=42)
    # Losses: worst losses
    losses = df[df["fib_tight"] < 0].nsmallest(8, "fib_tight")

    categories = [
        ("Big Runners (MFE >= 10R) — What we're leaving on the table", big_runners, "big_runners.png"),
        ("Medium Runners (MFE 5-10R) — Catchable?", med_runners, "med_runners.png"),
        ("Normal Wins (MFE 0.5-3R) — Bread & butter", normal_sample, "normal_wins.png"),
        ("Losses — What goes wrong", losses, "losses.png"),
    ]

    for cat_title, trades, filename in categories:
        n_trades = len(trades)
        if n_trades == 0:
            continue

        # 2 columns, N rows — each trade gets candle + volume subplot
        n_cols = 2
        n_rows = (n_trades + 1) // 2
        fig, axes_grid = plt.subplots(n_rows * 2, n_cols, figsize=(20, 5.5 * n_rows),
                                       gridspec_kw={"height_ratios": [3, 1] * n_rows,
                                                    "hspace": 0.4, "wspace": 0.25})
        if n_rows == 1 and n_cols == 2:
            axes_grid = axes_grid.reshape(2, 2)

        fig.suptitle(cat_title, fontsize=14, fontweight="bold", y=1.01)

        for i, (_, trade) in enumerate(trades.iterrows()):
            row = (i // n_cols) * 2  # candle row
            col = i % n_cols

            ax_candle = axes_grid[row, col]
            ax_vol = axes_grid[row + 1, col]

            ticker, date = trade["ticker"], trade["date"]
            bars = get_bars_1m_cached(ticker, date)
            if bars.empty:
                ax_candle.text(0.5, 0.5, f"No data: {ticker} {date}",
                              transform=ax_candle.transAxes, ha="center")
                ax_vol.set_visible(False)
                continue

            if "timestamp" in bars.columns and bars["timestamp"].dt.tz is None:
                bars["timestamp"] = bars["timestamp"].dt.tz_localize("US/Eastern")

            rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                       (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
            if len(rth) < 10:
                ax_candle.text(0.5, 0.5, f"Insufficient RTH data: {ticker} {date}",
                              transform=ax_candle.transAxes, ha="center")
                ax_vol.set_visible(False)
                continue

            setup = find_ramp_and_entry(rth)
            if setup is None:
                ax_candle.text(0.5, 0.5, f"No ramp found: {ticker} {date}",
                              transform=ax_candle.transAxes, ha="center")
                ax_vol.set_visible(False)
                continue

            pnl, layers, mfe_price = sim_fib_tight_detailed(
                rth, setup["entry_idx"], setup["entry_price"],
                setup["stop_loss"], setup["ramp_low"])

            trade_info = {
                "ticker": ticker, "date": date,
                "gap_pct": trade["gap_pct"],
                "vol_spike": trade.get("vol_spike", 0),
            }

            draw_candlestick_chart(ax_candle, rth, setup, layers, trade_info, mfe_price)
            draw_volume_subplot(ax_vol, rth, setup)

        # Hide unused subplots
        for i in range(n_trades, n_rows * n_cols):
            row = (i // n_cols) * 2
            col = i % n_cols
            axes_grid[row, col].set_visible(False)
            axes_grid[row + 1, col].set_visible(False)

        plt.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_dir}/{filename}", flush=True)

    # =====================================================================
    # COMPOSITE: Side-by-side runner vs normal for direct comparison
    # =====================================================================
    # Pick 3 runners and 3 normals
    comp_runners = df[df["mfe_r"] >= 10].nlargest(3, "mfe_r")
    comp_normals = normal_wins.sample(3, random_state=7)
    comp_trades = pd.concat([comp_runners, comp_normals])

    fig, axes_grid = plt.subplots(6 * 2, 1, figsize=(18, 42),
                                   gridspec_kw={"height_ratios": [3, 1] * 6,
                                                "hspace": 0.35})

    fig.suptitle("Runner vs Normal Win — Side by Side Comparison",
                 fontsize=16, fontweight="bold", y=1.005)

    for i, (_, trade) in enumerate(comp_trades.iterrows()):
        ax_candle = axes_grid[i * 2]
        ax_vol = axes_grid[i * 2 + 1]

        ticker, date = trade["ticker"], trade["date"]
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

        pnl, layers, mfe_price = sim_fib_tight_detailed(
            rth, setup["entry_idx"], setup["entry_price"],
            setup["stop_loss"], setup["ramp_low"])

        trade_info = {"ticker": ticker, "date": date,
                      "gap_pct": trade["gap_pct"],
                      "vol_spike": trade.get("vol_spike", 0)}

        # Show more bars for runners to see the full move
        show = 180 if trade["mfe_r"] >= 5 else 90
        draw_candlestick_chart(ax_candle, rth, setup, layers, trade_info, mfe_price, show_bars=show)
        draw_volume_subplot(ax_vol, rth, setup, show_bars=show)

        # Add category label
        cat = "RUNNER" if trade["mfe_r"] >= 5 else "NORMAL WIN"
        ax_candle.text(0.01, 0.95, cat, transform=ax_candle.transAxes,
                      fontsize=10, fontweight="bold",
                      color="#FF6F00" if cat == "RUNNER" else "#26a69a",
                      va="top", ha="left",
                      bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                               edgecolor="#FF6F00" if cat == "RUNNER" else "#26a69a",
                               alpha=0.9))

    plt.savefig(os.path.join(out_dir, "runner_vs_normal_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_dir}/runner_vs_normal_comparison.png")

    print("\nDone — all trade charts saved.")


if __name__ == "__main__":
    main()
