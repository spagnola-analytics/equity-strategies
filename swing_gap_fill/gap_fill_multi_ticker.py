"""
Gap Fill Strategy — Multi-Ticker Universe Scan
================================================
Runs the top QQQ variants across large/mid/small cap tickers
and aggregates results by market-cap bin.

Run:  python3 swing_gap_fill/gap_fill_multi_ticker.py
"""

from __future__ import annotations

import os
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse everything from the single-ticker backtester
from gap_fill_backtest import (
    POLYGON_API_KEY, VariantConfig, Trade,
    fetch_daily_bars, fetch_hourly_bars,
    run_variant, simulate_trade,
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs_multi")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Ticker Universe ──

TICKERS = {
    "mega": [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK.B",
        "JPM", "V",
    ],
    "large": [
        "QQQ", "SPY", "IWM",  # ETFs
        "AMD", "NFLX", "CRM", "COST", "ADBE", "ORCL", "INTC",
    ],
    "mid": [
        "SNAP", "ROKU", "SQ", "HOOD", "RBLX", "PINS", "DASH", "COIN",
        "MARA", "RIOT",
    ],
    "small": [
        "SOFI", "PLTR", "IONQ", "RIVN", "LCID", "DNA", "OPEN", "WISH",
        "BB", "NOK",
    ],
}

# Top variants from QQQ results — keep it focused
VARIANTS = [
    VariantConfig("90pct_1R", fill_pct=0.90, rr_target=1.0, min_gap_pct=0.3),
    VariantConfig("85pct_1R", fill_pct=0.85, rr_target=1.0, min_gap_pct=0.3),
    VariantConfig("95pct_1R", fill_pct=0.95, rr_target=1.0, min_gap_pct=0.3),
    VariantConfig("90pct_1R_gap05", fill_pct=0.90, rr_target=1.0, min_gap_pct=0.5),
    VariantConfig("95pct_1R_buf01", fill_pct=0.95, rr_target=1.0, min_gap_pct=0.3, sl_buffer_pct=0.1),
]

START = "2024-01-01"
END = "2026-02-22"


def run_ticker(ticker: str) -> dict:
    """Run all variants on one ticker, return stats dict."""
    try:
        daily = fetch_daily_bars(ticker, START, END)
        if len(daily) < 50:
            print(f"    {ticker}: only {len(daily)} daily bars, skipping")
            return {}
        hourly = fetch_hourly_bars(ticker, START, END)
        if len(hourly) < 200:
            print(f"    {ticker}: only {len(hourly)} hourly bars, skipping")
            return {}
    except Exception as e:
        print(f"    {ticker}: data fetch error: {e}")
        return {}

    result = {}
    for cfg in VARIANTS:
        trades = run_variant(cfg, ticker, daily, hourly)
        if not trades:
            continue
        wins = sum(1 for t in trades if t.result == "win")
        total_pnl = sum(t.pnl_pct for t in trades)
        win_pnl = [t.pnl_pct for t in trades if t.result == "win"]
        loss_pnl = [t.pnl_pct for t in trades if t.result == "loss"]
        gross_win = sum(win_pnl)
        gross_loss = abs(sum(loss_pnl))
        pf = gross_win / gross_loss if gross_loss > 0 else 999

        eq = 0.0
        pk = 0.0
        dd = 0.0
        for t in trades:
            eq += t.pnl_pct
            pk = max(pk, eq)
            dd = max(dd, pk - eq)

        longs = [t for t in trades if t.direction == "long"]
        shorts = [t for t in trades if t.direction == "short"]

        result[cfg.name] = {
            "ticker": ticker,
            "variant": cfg.name,
            "trades": len(trades),
            "wins": wins,
            "wr": 100 * wins / len(trades),
            "total_pnl": total_pnl,
            "pf": pf,
            "max_dd": dd,
            "avg_win": np.mean(win_pnl) if win_pnl else 0,
            "avg_loss": np.mean(loss_pnl) if loss_pnl else 0,
            "long_pnl": sum(t.pnl_pct for t in longs),
            "short_pnl": sum(t.pnl_pct for t in shorts),
            "long_count": len(longs),
            "short_count": len(shorts),
        }
    return result


def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KY in .env")
        sys.exit(1)

    all_rows = []  # flat list of per-ticker-per-variant rows
    ticker_best = {}  # ticker -> best variant stats

    for cap_bin, tickers in TICKERS.items():
        print(f"\n{'='*70}")
        print(f"  {cap_bin.upper()} CAP  ({len(tickers)} tickers)")
        print(f"{'='*70}")

        for ticker in tickers:
            print(f"  {ticker}...", end=" ", flush=True)
            result = run_ticker(ticker)
            if not result:
                print("no trades")
                continue

            best_var = max(result.values(), key=lambda r: r["total_pnl"])
            ticker_best[ticker] = {**best_var, "cap_bin": cap_bin}
            print(f"{best_var['trades']}t, {best_var['wr']:.0f}%WR, "
                  f"{best_var['total_pnl']:+.1f}%, PF {best_var['pf']:.2f} "
                  f"[{best_var['variant']}]")

            for v_name, stats in result.items():
                all_rows.append({**stats, "cap_bin": cap_bin})

    if not all_rows:
        print("No results!")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, "all_ticker_variant_results.csv"), index=False)

    # ── Per-Variant Aggregate by Cap Bin ──
    print(f"\n\n{'='*120}")
    print("AGGREGATE BY VARIANT × CAP BIN")
    print(f"{'='*120}")

    for v_name in [v.name for v in VARIANTS]:
        vdf = df[df["variant"] == v_name]
        if vdf.empty:
            continue
        print(f"\n  ── {v_name} ──")
        print(f"  {'Cap Bin':<10} {'Tickers':>8} {'Trades':>8} {'Avg WR':>8} {'Avg Ret':>10} "
              f"{'Med Ret':>10} {'Avg PF':>8} {'Avg DD':>8} {'Win/Tot':>8}")
        print(f"  {'─'*10} {'─'*8} {'─'*8} {'─'*8} {'─'*10} {'─'*10} {'─'*8} {'─'*8} {'─'*8}")

        for cap_bin in ["mega", "large", "mid", "small"]:
            bdf = vdf[vdf["cap_bin"] == cap_bin]
            if bdf.empty:
                continue
            n_tickers = bdf["ticker"].nunique()
            profitable = (bdf["total_pnl"] > 0).sum()
            print(f"  {cap_bin:<10} {n_tickers:>8} {bdf['trades'].sum():>8} "
                  f"{bdf['wr'].mean():>7.1f}% {bdf['total_pnl'].mean():>+9.2f}% "
                  f"{bdf['total_pnl'].median():>+9.2f}% {bdf['pf'].mean():>7.2f} "
                  f"{bdf['max_dd'].mean():>7.2f}% {profitable}/{n_tickers}")

        # All bins combined
        n_all = vdf["ticker"].nunique()
        profitable_all = (vdf["total_pnl"] > 0).sum()
        print(f"  {'ALL':<10} {n_all:>8} {vdf['trades'].sum():>8} "
              f"{vdf['wr'].mean():>7.1f}% {vdf['total_pnl'].mean():>+9.2f}% "
              f"{vdf['total_pnl'].median():>+9.2f}% {vdf['pf'].mean():>7.2f} "
              f"{vdf['max_dd'].mean():>7.2f}% {profitable_all}/{n_all}")

    # ── Best variant per ticker table ──
    print(f"\n\n{'='*120}")
    print("BEST VARIANT PER TICKER")
    print(f"{'='*120}")
    print(f"  {'Ticker':<8} {'Bin':<7} {'Variant':<18} {'Trades':>7} {'WR':>7} "
          f"{'Return':>10} {'PF':>7} {'MaxDD':>8} {'L/S':>12}")
    print(f"  {'─'*8} {'─'*7} {'─'*18} {'─'*7} {'─'*7} {'─'*10} {'─'*7} {'─'*8} {'─'*12}")

    for cap_bin in ["mega", "large", "mid", "small"]:
        bin_tickers = [(tk, st) for tk, st in ticker_best.items() if st["cap_bin"] == cap_bin]
        bin_tickers.sort(key=lambda x: x[1]["total_pnl"], reverse=True)
        for tk, st in bin_tickers:
            m = "+" if st["total_pnl"] > 0 else " "
            ls = f"{st['long_count']}L/{st['short_count']}S"
            print(f"  {tk:<8} {cap_bin:<7} {st['variant']:<18} {st['trades']:>7} "
                  f"{st['wr']:>6.1f}% {m}{st['total_pnl']:>8.2f}% {st['pf']:>7.2f} "
                  f"{st['max_dd']:>7.2f}% {ls:>12}")

    # ── Cap Bin Summary (best variant per ticker, aggregated) ──
    print(f"\n\n{'='*80}")
    print("CAP BIN SUMMARY (best variant per ticker)")
    print(f"{'='*80}")
    print(f"  {'Bin':<8} {'Tickers':>8} {'Profitable':>11} {'Avg Ret':>10} {'Med Ret':>10} "
          f"{'Avg WR':>8} {'Avg PF':>8}")
    print(f"  {'─'*8} {'─'*8} {'─'*11} {'─'*10} {'─'*10} {'─'*8} {'─'*8}")

    for cap_bin in ["mega", "large", "mid", "small"]:
        bin_stats = [st for st in ticker_best.values() if st["cap_bin"] == cap_bin]
        if not bin_stats:
            continue
        rets = [s["total_pnl"] for s in bin_stats]
        wrs = [s["wr"] for s in bin_stats]
        pfs = [s["pf"] for s in bin_stats]
        prof = sum(1 for r in rets if r > 0)
        print(f"  {cap_bin:<8} {len(bin_stats):>8} {prof}/{len(bin_stats):>9} "
              f"{np.mean(rets):>+9.2f}% {np.median(rets):>+9.2f}% "
              f"{np.mean(wrs):>7.1f}% {np.mean(pfs):>7.2f}")

    all_rets = [s["total_pnl"] for s in ticker_best.values()]
    all_wrs = [s["wr"] for s in ticker_best.values()]
    all_pfs = [s["pf"] for s in ticker_best.values()]
    all_prof = sum(1 for r in all_rets if r > 0)
    print(f"  {'ALL':<8} {len(ticker_best):>8} {all_prof}/{len(ticker_best):>9} "
          f"{np.mean(all_rets):>+9.2f}% {np.median(all_rets):>+9.2f}% "
          f"{np.mean(all_wrs):>7.1f}% {np.mean(all_pfs):>7.2f}")

    # ── Charts ──

    # 1. Return by ticker, colored by cap bin
    fig, ax = plt.subplots(figsize=(16, 12))
    cap_colors = {"mega": "#58a6ff", "large": "#3fb950", "mid": "#d29922", "small": "#f85149"}
    sorted_tickers = sorted(ticker_best.items(), key=lambda x: x[1]["total_pnl"], reverse=True)
    names = [t[0] for t in sorted_tickers]
    rets = [t[1]["total_pnl"] for t in sorted_tickers]
    colors = [cap_colors[t[1]["cap_bin"]] for t in sorted_tickers]
    bars_plt = ax.barh(range(len(names)), rets, color=colors, alpha=0.85)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="#8b949e", linewidth=1)
    ax.set_xlabel("Total Return (%)")
    ax.set_title("Gap Fill Strategy — Best Variant per Ticker (Jan 2024 – Feb 2026)")
    for i, (b, ret) in enumerate(zip(bars_plt, rets)):
        ax.text(ret + (0.3 if ret >= 0 else -0.3), i, f"{ret:+.1f}%",
                va="center", ha="left" if ret >= 0 else "right", fontsize=7)
    # Legend
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=b.upper()) for b, c in cap_colors.items()]
    ax.legend(handles=legend_elems, loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "returns_by_ticker.png"), dpi=180)
    plt.close(fig)

    # 2. Box plot by cap bin
    fig, ax = plt.subplots(figsize=(10, 6))
    bin_data = []
    bin_labels = []
    for cap_bin in ["mega", "large", "mid", "small"]:
        bin_rets = [s["total_pnl"] for s in ticker_best.values() if s["cap_bin"] == cap_bin]
        if bin_rets:
            bin_data.append(bin_rets)
            bin_labels.append(f"{cap_bin.upper()}\n(n={len(bin_rets)})")
    bp = ax.boxplot(bin_data, labels=bin_labels, patch_artist=True, widths=0.6)
    for patch, cap_bin in zip(bp["boxes"], ["mega", "large", "mid", "small"]):
        patch.set_facecolor(cap_colors.get(cap_bin, "#888"))
        patch.set_alpha(0.6)
    ax.axhline(0, color="#f85149", linewidth=1, linestyle="--")
    ax.set_ylabel("Total Return (%)")
    ax.set_title("Gap Fill Return Distribution by Cap Bin")
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "returns_boxplot_by_bin.png"), dpi=180)
    plt.close(fig)

    # 3. WR vs PF scatter by cap bin
    fig, ax = plt.subplots(figsize=(10, 7))
    for cap_bin in ["mega", "large", "mid", "small"]:
        bin_stats = [s for s in ticker_best.values() if s["cap_bin"] == cap_bin]
        if not bin_stats:
            continue
        wrs_plot = [s["wr"] for s in bin_stats]
        pfs_plot = [min(s["pf"], 5.0) for s in bin_stats]
        ax.scatter(wrs_plot, pfs_plot, c=cap_colors[cap_bin], label=cap_bin.upper(),
                   s=80, alpha=0.7, edgecolors="white", linewidth=0.5)
        for s in bin_stats:
            ax.annotate(s["ticker"], (s["wr"], min(s["pf"], 5.0)),
                        fontsize=6, ha="center", va="bottom")
    ax.axhline(1.0, color="#f85149", linewidth=1, linestyle="--", alpha=0.5)
    ax.axvline(50, color="#8b949e", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_xlabel("Win Rate (%)")
    ax.set_ylabel("Profit Factor (capped at 5)")
    ax.set_title("Gap Fill: Win Rate vs Profit Factor by Cap Bin")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "wr_vs_pf_scatter.png"), dpi=180)
    plt.close(fig)

    print(f"\n  All outputs: {OUT_DIR}/")


if __name__ == "__main__":
    main()
