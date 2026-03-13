"""
Penny Gapper — Monte Carlo Robustness Analysis
=================================================
Bootstrap simulation + rolling performance + per-bin equity curves
for the top combos from the grid test.

Tests:
  1. Monte Carlo: shuffle trade order 10K times → distribution of outcomes
  2. Rolling 50-trade performance windows
  3. Monthly returns breakdown
  4. Drawdown analysis with recovery times
  5. Per-bin dedicated equity curves
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

np.random.seed(42)

TOP_COMBOS = [
    "candle1+fib_tight",
    "hvn+fib_tight",
    "candle1+ratch_fib",
    "lvn_all+tsl_2x",
    "vol_shelf+tsl_2x",
]

COMBO_COLORS = {
    "candle1+fib_tight": "#FF6F00",
    "hvn+fib_tight": "#2196F3",
    "candle1+ratch_fib": "#4CAF50",
    "lvn_all+tsl_2x": "#9C27B0",
    "vol_shelf+tsl_2x": "#ef5350",
}


def monte_carlo(pnl_series, n_sims=10000):
    """Shuffle trade order N times, compute outcome distributions."""
    n = len(pnl_series)
    arr = pnl_series.values.copy()
    cum_rs = np.zeros(n_sims)
    max_dds = np.zeros(n_sims)
    wrs = np.zeros(n_sims)

    for i in range(n_sims):
        shuffled = np.random.permutation(arr)
        eq = np.cumsum(shuffled)
        cum_rs[i] = eq[-1]
        peak = np.maximum.accumulate(eq)
        dd = eq - peak
        max_dds[i] = dd.min()
        wrs[i] = (shuffled > 0).mean() * 100

    return {
        "cum_r": cum_rs,
        "max_dd": max_dds,
        "wr": wrs,
        "cum_r_mean": cum_rs.mean(),
        "cum_r_5th": np.percentile(cum_rs, 5),
        "cum_r_25th": np.percentile(cum_rs, 25),
        "cum_r_median": np.median(cum_rs),
        "cum_r_75th": np.percentile(cum_rs, 75),
        "cum_r_95th": np.percentile(cum_rs, 95),
        "max_dd_mean": max_dds.mean(),
        "max_dd_5th": np.percentile(max_dds, 5),  # worst 5% of DDs
        "max_dd_median": np.median(max_dds),
        "max_dd_95th": np.percentile(max_dds, 95),  # best 5% of DDs
        "prob_positive": (cum_rs > 0).mean() * 100,
        "prob_gt_50r": (cum_rs > 50).mean() * 100,
    }


def rolling_stats(pnl_series, window=50):
    """Rolling window performance."""
    cum = pnl_series.cumsum()
    roll_wr = pnl_series.rolling(window).apply(lambda x: (x > 0).mean() * 100)
    roll_avg = pnl_series.rolling(window).mean()
    roll_cum = pnl_series.rolling(window).sum()
    return roll_wr, roll_avg, roll_cum


def main():
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_robustness")
    os.makedirs(out_dir, exist_ok=True)

    # Load grid results
    grid_path = os.path.join(os.path.dirname(__file__) or ".",
                             "outputs", "penny_grid_test", "grid_results.parquet")
    df = pd.read_parquet(grid_path)

    print(f"{'='*110}")
    print("  MONTE CARLO ROBUSTNESS ANALYSIS — TOP 5 COMBOS")
    print(f"{'='*110}\n")

    mc_results = {}

    for combo in TOP_COMBOS:
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 10:
            continue

        mc = monte_carlo(sub["pnl_r"], n_sims=10000)
        mc_results[combo] = mc

        print(f"  {combo} ({len(sub)} trades)")
        print(f"    Actual:    Cum={sub['pnl_r'].sum():+.1f}R  WR={100*(sub['pnl_r']>0).mean():.0f}%  "
              f"Avg={sub['pnl_r'].mean():+.3f}R  Std={sub['pnl_r'].std():.3f}R")
        print(f"    MC Mean:   Cum={mc['cum_r_mean']:+.1f}R  "
              f"(same as actual — order doesn't change total)")
        print(f"    MC Max DD: mean={mc['max_dd_mean']:+.1f}R  "
              f"5th={mc['max_dd_5th']:+.1f}R  "
              f"median={mc['max_dd_median']:+.1f}R  "
              f"95th={mc['max_dd_95th']:+.1f}R")
        print(f"    P(positive): {mc['prob_positive']:.1f}%  "
              f"P(>50R): {mc['prob_gt_50r']:.1f}%")
        print(f"    Cum R [5th-95th]: [{mc['cum_r_5th']:+.1f}R, {mc['cum_r_95th']:+.1f}R]")
        print()

    # =====================================================================
    # MONTHLY RETURNS
    # =====================================================================
    print(f"\n{'='*110}")
    print("  MONTHLY RETURNS")
    print(f"{'='*110}\n")

    for combo in TOP_COMBOS:
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 10:
            continue
        sub["month"] = pd.to_datetime(sub["date"]).dt.to_period("M").astype(str)
        monthly = sub.groupby("month").agg(
            n=("pnl_r", "count"),
            cum_r=("pnl_r", "sum"),
            wr=("pnl_r", lambda x: (x > 0).mean() * 100),
            avg_r=("pnl_r", "mean"),
        )
        n_positive = (monthly["cum_r"] > 0).sum()
        n_months = len(monthly)
        print(f"  {combo}: {n_positive}/{n_months} months positive "
              f"({n_positive/n_months*100:.0f}%)")
        for month, row in monthly.iterrows():
            flag = " <<<" if row["cum_r"] < -5 else ""
            print(f"    {month}: {row['n']:>3} trades | "
                  f"Cum={row['cum_r']:+6.1f}R | WR={row['wr']:4.0f}% | "
                  f"Avg={row['avg_r']:+.3f}R{flag}")
        print()

    # =====================================================================
    # DRAWDOWN ANALYSIS
    # =====================================================================
    print(f"\n{'='*110}")
    print("  DRAWDOWN ANALYSIS")
    print(f"{'='*110}\n")

    for combo in TOP_COMBOS:
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 10:
            continue
        eq = sub["pnl_r"].cumsum()
        peak = eq.cummax()
        dd = eq - peak

        # Find top 5 drawdown periods
        in_dd = False
        dd_periods = []
        dd_start = 0
        for i in range(len(dd)):
            if dd.iloc[i] < 0 and not in_dd:
                in_dd = True
                dd_start = i
            elif dd.iloc[i] >= 0 and in_dd:
                in_dd = False
                dd_min = dd.iloc[dd_start:i].min()
                dd_periods.append({
                    "start": dd_start, "end": i,
                    "depth": dd_min, "length": i - dd_start,
                    "start_date": sub.iloc[dd_start]["date"],
                    "end_date": sub.iloc[i-1]["date"],
                })
        if in_dd:
            dd_min = dd.iloc[dd_start:].min()
            dd_periods.append({
                "start": dd_start, "end": len(dd) - 1,
                "depth": dd_min, "length": len(dd) - dd_start,
                "start_date": sub.iloc[dd_start]["date"],
                "end_date": sub.iloc[-1]["date"],
            })

        dd_df = pd.DataFrame(dd_periods).nsmallest(5, "depth")
        print(f"  {combo}: max DD = {dd.min():+.2f}R")
        for _, d in dd_df.iterrows():
            print(f"    DD={d['depth']:+.2f}R  len={d['length']} trades  "
                  f"({d['start_date']} → {d['end_date']})")
        print()

    # =====================================================================
    # STREAK ANALYSIS
    # =====================================================================
    print(f"\n{'='*110}")
    print("  STREAK ANALYSIS")
    print(f"{'='*110}\n")

    for combo in TOP_COMBOS:
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 10:
            continue
        wins = (sub["pnl_r"] > 0).astype(int)
        losses = (sub["pnl_r"] <= 0).astype(int)

        # Max win streak
        max_win = 0
        cur_win = 0
        for w in wins:
            cur_win = cur_win + 1 if w else 0
            max_win = max(max_win, cur_win)

        # Max loss streak
        max_loss = 0
        cur_loss = 0
        for l in losses:
            cur_loss = cur_loss + 1 if l else 0
            max_loss = max(max_loss, cur_loss)

        print(f"  {combo}: max win streak={max_win}, max loss streak={max_loss}")

    # =====================================================================
    # CHARTS
    # =====================================================================

    # Figure 1: Monte Carlo distributions
    fig, axes = plt.subplots(len(TOP_COMBOS), 2, figsize=(16, 4 * len(TOP_COMBOS)))
    for i, combo in enumerate(TOP_COMBOS):
        if combo not in mc_results:
            continue
        mc = mc_results[combo]
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        color = COMBO_COLORS.get(combo, "gray")

        # Sample equity paths (50 random shuffles)
        ax = axes[i, 0]
        arr = sub["pnl_r"].values.copy()
        for _ in range(50):
            shuffled = np.random.permutation(arr)
            ax.plot(np.cumsum(shuffled), color=color, alpha=0.08, linewidth=0.8)
        # Actual path on top
        actual_eq = sub["pnl_r"].cumsum()
        ax.plot(actual_eq.values, color="black", linewidth=2, label="Actual path")
        ax.axhline(y=0, color="red", linewidth=0.5)
        ax.set_title(f"{combo} — 50 Random Paths vs Actual", fontsize=11, fontweight="bold")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative R")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

        # Max DD distribution
        ax = axes[i, 1]
        n_bins = min(60, max(10, len(set(mc["max_dd"].round(2)))))
        ax.hist(mc["max_dd"], bins=n_bins, color=color, alpha=0.7, edgecolor="white")
        actual_dd = (actual_eq - actual_eq.cummax()).min()
        ax.axvline(x=actual_dd, color="black", linewidth=2, linestyle="--",
                   label=f"Actual: {actual_dd:+.1f}R")
        ax.axvline(x=mc["max_dd_5th"], color="red", linewidth=1, linestyle=":",
                   label=f"5th pctl: {mc['max_dd_5th']:+.1f}R")
        ax.set_title(f"{combo} — Max DD Distribution (10K shuffles)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Max Drawdown (R)")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "monte_carlo_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 2: Individual equity curves with drawdown shading
    fig, axes = plt.subplots(len(TOP_COMBOS), 1, figsize=(16, 4 * len(TOP_COMBOS)))
    for i, combo in enumerate(TOP_COMBOS):
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 10:
            continue
        ax = axes[i]
        eq = sub["pnl_r"].cumsum()
        peak = eq.cummax()
        dd = eq - peak
        color = COMBO_COLORS.get(combo, "gray")

        ax.plot(range(len(eq)), eq.values, color=color, linewidth=2, label=combo)
        ax.fill_between(range(len(eq)), eq.values, peak.values, alpha=0.15, color="red")
        ax.axhline(y=0, color="black", linewidth=0.5)

        # Annotate max DD
        max_dd_idx = dd.idxmin()
        ax.annotate(f"Max DD: {dd.min():+.1f}R",
                    xy=(max_dd_idx, eq.iloc[max_dd_idx]),
                    fontsize=10, color="red", fontweight="bold",
                    xytext=(max_dd_idx + 20, eq.iloc[max_dd_idx] - 5),
                    arrowprops=dict(arrowstyle="->", color="red"))

        cum = sub["pnl_r"].sum()
        wr = (sub["pnl_r"] > 0).mean() * 100
        ax.set_title(f"{combo}  |  {len(sub)} trades  |  {cum:+.1f}R  |  "
                     f"WR: {wr:.0f}%  |  DD: {dd.min():+.1f}R",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative R")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "equity_curves_detailed.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 3: Rolling 50-trade performance
    fig, axes = plt.subplots(len(TOP_COMBOS), 1, figsize=(16, 3.5 * len(TOP_COMBOS)))
    for i, combo in enumerate(TOP_COMBOS):
        sub = df[df["combo"] == combo].sort_values("date").reset_index(drop=True)
        if len(sub) < 50:
            continue
        ax = axes[i]
        roll_wr, roll_avg, roll_cum = rolling_stats(sub["pnl_r"], window=50)
        color = COMBO_COLORS.get(combo, "gray")

        ax.plot(range(len(roll_wr)), roll_wr.values, color=color, linewidth=1.5)
        ax.axhline(y=50, color="black", linewidth=0.5, linestyle="--")
        ax.axhline(y=(sub["pnl_r"] > 0).mean() * 100, color=color,
                   linewidth=1, linestyle=":", alpha=0.5)
        ax.fill_between(range(len(roll_wr)), roll_wr.values, 50,
                        where=roll_wr.values > 50, alpha=0.15, color="green")
        ax.fill_between(range(len(roll_wr)), roll_wr.values, 50,
                        where=roll_wr.values <= 50, alpha=0.15, color="red")
        ax.set_title(f"{combo} — Rolling 50-Trade Win Rate", fontsize=11, fontweight="bold")
        ax.set_ylabel("Win Rate %")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rolling_winrate.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Figure 4: Per-bin equity curves for top 2
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    bins = [(50, 70, "50-70%"), (70, 100, "70-100%"),
            (100, 200, "100-200%"), (200, 10000, "200%+")]

    for bi, (lo, hi, label) in enumerate(bins):
        ax = fig.add_subplot(gs[bi // 2, bi % 2])
        for combo in TOP_COMBOS:
            sub = df[(df["combo"] == combo) &
                     (df["gap_pct"] >= lo) & (df["gap_pct"] < hi)].sort_values("date")
            if len(sub) < 3:
                continue
            eq = sub["pnl_r"].cumsum()
            color = COMBO_COLORS.get(combo, "gray")
            ax.plot(range(len(eq)), eq.values, color=color, linewidth=1.5,
                    label=f"{combo} ({eq.iloc[-1]:+.1f}R)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.set_title(f"Gap Bin: {label}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative R")
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.2)

    plt.suptitle("Per-Bin Equity Curves — Top 5 Combos", fontsize=14, fontweight="bold")
    plt.savefig(os.path.join(out_dir, "per_bin_equity.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nSaved to {out_dir}/:")
    print(f"  monte_carlo_distributions.png")
    print(f"  equity_curves_detailed.png")
    print(f"  rolling_winrate.png")
    print(f"  per_bin_equity.png")


if __name__ == "__main__":
    main()
