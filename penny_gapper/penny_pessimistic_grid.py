"""
Penny Ramp — Pessimistic Grid Test
====================================
Re-tests the n-candle ramp strategy on 50%+ gappers with ALL pessimistic assumptions:

1. Entry at NEXT BAR OPEN with adverse fill (max of signal close, next open)
2. Stop check BEFORE high-watermark ratchet on every bar
3. All trailing stops: check SL first, then update watermark
4. Tests multiple ramp lengths (3, 4, 5 candles)
5. Tests aggressive (immediate) and pullback (wait for dip) entry modes
6. Tests reasonable fib levels, flat TSL, fixed R:R, and BE-trail exits

Uses cached 1m bars from outputs/bar_cache/ (566 ticker-dates, 50%+ gappers).
"""
from __future__ import annotations

import os
import sys
import time as tm
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHE_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "bar_cache")
OUT_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_pessimistic_grid")
RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()

MAX_RISK_PCT = 0.30  # skip if risk > 30% of entry price


# =====================================================================
# RAMP DETECTION — parameterized ramp length
# =====================================================================
def find_latest_ramp(bars_rth: pd.DataFrame, min_ramp: int = 3) -> Optional[dict]:
    """Find the LATEST valid n-candle ramp (most recent, not first).
    Green = close > open, each close >= prior close (monotonic)."""
    latest = None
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
        if not ramp_ok:
            continue

        entry_idx = i + min_ramp - 1
        ramp_bars = bars_rth.iloc[i:entry_idx + 1]
        signal_close = float(bars_rth.iloc[entry_idx]["close"])
        ramp_first_low = float(bars_rth.iloc[i]["low"])
        ramp_low = float(ramp_bars["low"].min())
        risk = signal_close - ramp_first_low
        if risk <= 0 or (risk / signal_close) > MAX_RISK_PCT:
            continue

        vols = ramp_bars["volume"].values
        vol_increasing = all(vols[k] >= vols[k - 1] for k in range(1, len(vols)))

        latest = {
            "entry_idx": entry_idx,
            "ramp_start_idx": i,
            "signal_close": signal_close,
            "stop_loss": ramp_first_low,
            "risk": risk,
            "risk_pct": risk / signal_close,
            "ramp_low": ramp_low,
            "vol_increasing": vol_increasing,
            "ramp_candles": min_ramp,
        }
    return latest


def find_pullback_entry(bars_rth: pd.DataFrame, ramp_end_idx: int,
                        signal_close: float, ramp_low: float,
                        max_wait_bars: int = 10) -> Optional[dict]:
    """After ramp, wait for a red candle (pullback), then enter at close of
    first green candle that closes above the pullback low.
    Returns adjusted entry info or None if no pullback found in time."""
    saw_red = False
    pullback_low = float("inf")

    for j in range(ramp_end_idx + 1, min(ramp_end_idx + 1 + max_wait_bars, len(bars_rth))):
        bar = bars_rth.iloc[j]
        if bar["close"] < bar["open"]:  # red candle
            saw_red = True
            pullback_low = min(pullback_low, bar["low"])
        elif saw_red and bar["close"] > bar["open"]:  # green after red
            # Enter at this bar's close (we see the close, enter next bar)
            return {
                "fill_idx": j,
                "signal_close": float(bar["close"]),
                "pullback_low": pullback_low,
            }
    return None


# =====================================================================
# PESSIMISTIC FILL MODEL
# =====================================================================
def get_pessimistic_fill(bars_rth: pd.DataFrame, signal_idx: int,
                         signal_close: float) -> Optional[tuple[int, float]]:
    """Fill at next bar open, with adverse model: max(signal_close, next_open).
    Returns (fill_idx, fill_price) or None."""
    fill_idx = signal_idx + 1
    if fill_idx >= len(bars_rth):
        return None
    next_open = float(bars_rth.iloc[fill_idx]["open"])
    fill_price = max(signal_close, next_open)  # adverse for longs
    return fill_idx, fill_price


# =====================================================================
# EXIT STRATEGIES — ALL PESSIMISTIC (stop-first ordering)
# =====================================================================
def sim_fixed_rr(bars_rth, fill_idx, entry, sl, rr):
    """Fixed R:R. SL checked before TP on same bar."""
    risk = entry - sl
    if risk <= 0:
        return None
    tp = entry + risk * rr
    for j in range(fill_idx, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= sl:
            return -1.0
        if b["high"] >= tp:
            return rr
    eod = float(bars_rth.iloc[-1]["close"])
    return (eod - entry) / risk


def sim_flat_tsl(bars_rth, fill_idx, entry, sl, trail_mult):
    """Flat trailing stop. PESSIMISTIC: check SL before updating watermark."""
    risk = entry - sl
    if risk <= 0:
        return None
    trail_dist = risk * trail_mult
    highest = entry
    current_sl = sl
    for j in range(fill_idx, len(bars_rth)):
        b = bars_rth.iloc[j]
        # Stop check FIRST
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        # THEN update watermark
        if b["high"] > highest:
            highest = b["high"]
            current_sl = max(current_sl, highest - trail_dist)
    eod = float(bars_rth.iloc[-1]["close"])
    return (eod - entry) / risk


def sim_ratchet_fib_pessimistic(bars_rth, fill_idx, entry, sl, ramp_low,
                                 fib_levels, allocs):
    """Fib ratchet with PESSIMISTIC ordering: stop check BEFORE ratchet."""
    risk = entry - sl
    if risk <= 0:
        return None
    highest = entry
    layers = [{"fib": f, "alloc": a, "sl": sl, "active": True, "pnl_r": 0.0}
              for f, a in zip(fib_levels, allocs)]

    for j in range(fill_idx, len(bars_rth)):
        b = bars_rth.iloc[j]
        # 1) STOP CHECK FIRST (pessimistic — stops at old levels)
        for i_layer, layer in enumerate(layers):
            if not layer["active"]:
                continue
            if b["low"] <= layer["sl"]:
                layer["active"] = False
                layer["pnl_r"] = (layer["sl"] - entry) / risk
                # Ratchet remaining layers up to this SL
                for rem in layers[i_layer + 1:]:
                    if rem["active"]:
                        rem["sl"] = max(rem["sl"], layer["sl"])

        if all(not l["active"] for l in layers):
            break

        # 2) THEN ratchet watermark (for next bar)
        if b["high"] > highest:
            highest = b["high"]
        for layer in layers:
            if not layer["active"]:
                continue
            fib_sl = highest - layer["fib"] * (highest - ramp_low)
            layer["sl"] = max(layer["sl"], fib_sl)

    # EOD close remaining
    eod = float(bars_rth.iloc[-1]["close"])
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk
    return sum(l["alloc"] * l["pnl_r"] for l in layers)


def sim_be_trail(bars_rth, fill_idx, entry, sl, be_trigger_r, trail_mult):
    """Breakeven-triggered trailing stop. PESSIMISTIC: check SL first."""
    risk = entry - sl
    if risk <= 0:
        return None
    trail_dist = risk * trail_mult
    highest = entry
    current_sl = sl
    triggered_be = False

    for j in range(fill_idx, len(bars_rth)):
        b = bars_rth.iloc[j]
        # Stop check FIRST
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        # THEN update watermark
        if b["high"] > highest:
            highest = b["high"]
        high_r = (highest - entry) / risk
        if not triggered_be and high_r >= be_trigger_r:
            triggered_be = True
            current_sl = max(current_sl, entry)
        if triggered_be:
            current_sl = max(current_sl, highest - trail_dist)
    eod = float(bars_rth.iloc[-1]["close"])
    return (eod - entry) / risk


# =====================================================================
# MAIN — Pessimistic Grid
# =====================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load universe from grid results
    pq_path = os.path.join(os.path.dirname(__file__) or ".",
                           "outputs", "penny_grid_test", "grid_results.parquet")
    grid = pd.read_parquet(pq_path)
    universe = grid[["ticker", "date", "gap_pct"]].drop_duplicates().reset_index(drop=True)
    print(f"Universe: {len(universe)} ticker-dates")

    all_results = []
    t0 = tm.time()

    for idx, row in universe.iterrows():
        ticker, date, gap_pct = row["ticker"], row["date"], row["gap_pct"]

        # Load cached bars
        cache_file = os.path.join(CACHE_DIR, f"{ticker}_{date}.parquet")
        if not os.path.exists(cache_file):
            continue
        bars = pd.read_parquet(cache_file)
        if bars.empty:
            continue
        if "timestamp" in bars.columns and bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize("US/Eastern")

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) &
                   (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            continue

        base = {"ticker": ticker, "date": date, "gap_pct": gap_pct}

        # === TEST MULTIPLE RAMP LENGTHS ===
        for ramp_len in [3, 4, 5]:
            setup = find_latest_ramp(rth, min_ramp=ramp_len)
            if setup is None:
                continue

            signal_close = setup["signal_close"]
            c1_sl = setup["stop_loss"]
            ramp_low = setup["ramp_low"]
            vol_incr = setup["vol_increasing"]

            # === TWO ENTRY MODES ===
            entries = []

            # Mode 1: Aggressive — fill at next bar open (adverse)
            fill_result = get_pessimistic_fill(rth, setup["entry_idx"], signal_close)
            if fill_result:
                fill_idx, fill_price = fill_result
                agg_risk = fill_price - c1_sl
                if agg_risk > 0 and (agg_risk / fill_price) <= MAX_RISK_PCT:
                    entries.append({
                        "mode": "aggressive",
                        "fill_idx": fill_idx,
                        "entry_price": fill_price,
                        "sl": c1_sl,
                        "risk": agg_risk,
                        "ramp_low": ramp_low,
                    })

            # Mode 2: Pullback — wait for red then green, fill at next bar open
            pb = find_pullback_entry(rth, setup["entry_idx"], signal_close,
                                     ramp_low, max_wait_bars=10)
            if pb:
                pb_fill = get_pessimistic_fill(rth, pb["fill_idx"], pb["signal_close"])
                if pb_fill:
                    pb_fill_idx, pb_fill_price = pb_fill
                    pb_sl = pb["pullback_low"]
                    pb_risk = pb_fill_price - pb_sl
                    if pb_risk > 0 and (pb_risk / pb_fill_price) <= MAX_RISK_PCT:
                        entries.append({
                            "mode": "pullback",
                            "fill_idx": pb_fill_idx,
                            "entry_price": pb_fill_price,
                            "sl": pb_sl,
                            "risk": pb_risk,
                            "ramp_low": ramp_low,
                        })

            # === TEST ALL EXIT STRATEGIES FOR EACH ENTRY ===
            for ent in entries:
                fi = ent["fill_idx"]
                ep = ent["entry_price"]
                sl = ent["sl"]
                rl = ent["ramp_low"]
                risk_pct = ent["risk"] / ep * 100

                exit_results = {}

                # Fixed R:R
                for rr in [1.0, 1.5, 2.0, 3.0]:
                    r = sim_fixed_rr(rth, fi, ep, sl, rr)
                    if r is not None:
                        exit_results[f"fixed_{rr:.0f}R" if rr == int(rr) else f"fixed_{rr}R"] = r

                # Flat trailing stops
                for mult in [1.0, 1.5, 2.0, 3.0]:
                    r = sim_flat_tsl(rth, fi, ep, sl, mult)
                    if r is not None:
                        exit_results[f"tsl_{mult}x"] = r

                # Fib ratchet — PESSIMISTIC ordering
                fib_configs = [
                    ("fib_std",   [0.236, 0.382, 0.618], [0.33, 0.33, 0.34]),
                    ("fib_mod",   [0.15, 0.30, 0.50],    [0.25, 0.35, 0.40]),
                    ("fib_tight", [0.10, 0.20, 0.38],    [0.25, 0.35, 0.40]),
                    ("fib_ultra", [0.03, 0.08, 0.38],    [0.25, 0.35, 0.40]),
                    ("fib_wide",  [0.30, 0.50, 0.786],   [0.33, 0.33, 0.34]),
                ]
                for fname, flevels, fallocs in fib_configs:
                    r = sim_ratchet_fib_pessimistic(rth, fi, ep, sl, min(sl, rl),
                                                     flevels, fallocs)
                    if r is not None:
                        exit_results[fname] = r

                # Breakeven + trail
                for be_r, tmult in [(1.0, 1.5), (1.0, 2.0), (1.5, 2.0), (1.5, 3.0)]:
                    r = sim_be_trail(rth, fi, ep, sl, be_r, tmult)
                    if r is not None:
                        exit_results[f"be{be_r:.0f}R_tsl{tmult}x"] = r

                for exit_name, pnl_r in exit_results.items():
                    result = dict(base)
                    result["ramp_len"] = ramp_len
                    result["entry_mode"] = ent["mode"]
                    result["vol_increasing"] = vol_incr
                    result["sl_risk_pct"] = risk_pct
                    result["exit_method"] = exit_name
                    result["pnl_r"] = pnl_r
                    result["combo"] = f"ramp{ramp_len}_{ent['mode']}+{exit_name}"
                    all_results.append(result)

        if (idx + 1) % 100 == 0:
            elapsed = tm.time() - t0
            print(f"  {idx + 1}/{len(universe)} | {len(all_results)} sims | {elapsed:.0f}s")

    elapsed = tm.time() - t0
    df = pd.DataFrame(all_results)
    print(f"\nDone: {len(universe)} trades → {len(df)} sims in {elapsed:.0f}s")

    if df.empty:
        print("No results!")
        return

    # Save raw results
    df.to_parquet(os.path.join(OUT_DIR, "pessimistic_grid.parquet"), index=False)

    # =====================================================================
    # RANK ALL COMBOS
    # =====================================================================
    print(f"\n{'='*120}")
    print("  PESSIMISTIC GRID — ALL COMBOS RANKED BY CUM R")
    print(f"{'='*120}")
    print(f"\n  {'Rank':>4} {'Combo':<45} {'N':>5} {'WR':>6} {'AvgR':>7} {'CumR':>8} "
          f"{'MaxDD':>7} {'AvgRisk%':>9} {'PF':>6}")
    print("  " + "-" * 110)

    combo_stats = []
    for combo in df["combo"].unique():
        sub = df[df["combo"] == combo]
        n = len(sub)
        if n < 20:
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
        marker = " ***" if row["pf"] >= 1.3 and row["wr"] >= 40 else ""
        print(f"  {rank:>4} {row['combo']:<45} {row['n']:>5} {row['wr']:>5.0f}% "
              f"{row['avg_r']:>+6.2f}R {row['cum_r']:>+7.1f}R {row['max_dd']:>+6.1f}R "
              f"{row['avg_risk']:>8.1f}% {row['pf']:>5.2f}{marker}")

    combo_df.to_csv(os.path.join(OUT_DIR, "pessimistic_rankings.csv"), index=False)

    # =====================================================================
    # BREAKDOWN: ramp length comparison
    # =====================================================================
    print(f"\n{'='*120}")
    print("  BEST COMBO PER RAMP LENGTH")
    print(f"{'='*120}\n")
    for rl in [3, 4, 5]:
        sub = combo_df[combo_df["combo"].str.startswith(f"ramp{rl}_")]
        if sub.empty:
            continue
        best = sub.iloc[0]
        print(f"  Ramp {rl}: {best['combo']:<45} N={best['n']:<5.0f} "
              f"WR={best['wr']:.0f}% Cum={best['cum_r']:+.1f}R DD={best['max_dd']:+.1f}R PF={best['pf']:.2f}")

    # =====================================================================
    # BREAKDOWN: aggressive vs pullback
    # =====================================================================
    print(f"\n{'='*120}")
    print("  AGGRESSIVE vs PULLBACK (best exit for each)")
    print(f"{'='*120}\n")
    for mode in ["aggressive", "pullback"]:
        sub = combo_df[combo_df["combo"].str.contains(f"_{mode}+", regex=False)]
        if sub.empty:
            print(f"  {mode}: no qualifying combos")
            continue
        best = sub.iloc[0]
        print(f"  {mode:<12}: {best['combo']:<45} N={best['n']:<5.0f} "
              f"WR={best['wr']:.0f}% Cum={best['cum_r']:+.1f}R DD={best['max_dd']:+.1f}R PF={best['pf']:.2f}")

    # =====================================================================
    # BREAKDOWN: best exit strategy across all configs
    # =====================================================================
    print(f"\n{'='*120}")
    print("  BEST RAMP+MODE FOR EACH EXIT STRATEGY")
    print(f"{'='*120}\n")
    exit_methods = sorted(set(r["exit_method"] for r in all_results))
    for em in exit_methods:
        sub = combo_df[combo_df["combo"].str.endswith("+" + em)]
        if sub.empty:
            continue
        best = sub.iloc[0]
        print(f"  {em:<20} → {best['combo']:<45} N={best['n']:<5.0f} "
              f"WR={best['wr']:.0f}% Cum={best['cum_r']:+.1f}R PF={best['pf']:.2f}")

    # =====================================================================
    # VOLUME FILTER: vol_increasing vs not
    # =====================================================================
    print(f"\n{'='*120}")
    print("  VOLUME FILTER: increasing vs not (top 3 combos)")
    print(f"{'='*120}\n")
    for vol_flag in [True, False]:
        sub_df = df[df["vol_increasing"] == vol_flag]
        vol_stats = []
        for combo in sub_df["combo"].unique():
            s = sub_df[sub_df["combo"] == combo]
            if len(s) < 10:
                continue
            vol_stats.append({
                "combo": combo,
                "n": len(s),
                "wr": (s["pnl_r"] > 0).mean() * 100,
                "cum_r": s["pnl_r"].sum(),
                "avg_r": s["pnl_r"].mean(),
            })
        vs = pd.DataFrame(vol_stats).sort_values("cum_r", ascending=False)
        label = "vol_increasing=True" if vol_flag else "vol_increasing=False"
        print(f"  {label}:")
        for _, r in vs.head(3).iterrows():
            print(f"    {r['combo']:<45} N={r['n']:<5.0f} WR={r['wr']:.0f}% Cum={r['cum_r']:+.1f}R")
        print()

    # =====================================================================
    # EQUITY CURVES — top 10 combos
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle("Penny Ramp — Pessimistic Grid: Top 10 Combos", fontsize=14)

    top10 = combo_df.head(10)
    for _, row in top10.iterrows():
        sub = df[df["combo"] == row["combo"]].sort_values(["date", "ticker"])
        eq = sub["pnl_r"].cumsum()
        ax1.plot(range(len(eq)), eq.values,
                 label=f"{row['combo']} ({row['n']:.0f}t, {row['wr']:.0f}%WR, PF={row['pf']:.2f})",
                 alpha=0.8)
        dd = eq - eq.cummax()
        ax2.plot(range(len(dd)), dd.values, alpha=0.6)

    ax1.set_ylabel("Cumulative R")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color="black", linewidth=0.5)
    ax2.set_ylabel("Drawdown (R)")
    ax2.set_xlabel("Trade #")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "pessimistic_equity_curves.png"), dpi=150)
    plt.close()
    print(f"\nEquity curves saved: {os.path.join(OUT_DIR, 'pessimistic_equity_curves.png')}")

    # =====================================================================
    # GAP SIZE ANALYSIS — does gap% matter?
    # =====================================================================
    print(f"\n{'='*120}")
    print("  TOP 5 COMBOS BY GAP BUCKET (pessimistic)")
    print(f"{'='*120}")
    df["gap_bucket"] = pd.cut(df["gap_pct"],
                               bins=[0, 75, 100, 200, 500, 10000],
                               labels=["50-75%", "75-100%", "100-200%", "200-500%", "500%+"])
    for bucket in ["50-75%", "75-100%", "100-200%", "200-500%", "500%+"]:
        bsub = df[df["gap_bucket"] == bucket]
        if bsub.empty:
            continue
        print(f"\n  {bucket}:")
        bstats = []
        for combo in bsub["combo"].unique():
            s = bsub[bsub["combo"] == combo]
            if len(s) < 5:
                continue
            bstats.append({
                "combo": combo, "n": len(s),
                "wr": (s["pnl_r"] > 0).mean() * 100,
                "cum_r": s["pnl_r"].sum(),
            })
        bs = pd.DataFrame(bstats).sort_values("cum_r", ascending=False)
        for _, r in bs.head(5).iterrows():
            print(f"    {r['combo']:<45} N={r['n']:<4.0f} WR={r['wr']:.0f}% Cum={r['cum_r']:+.1f}R")

    print(f"\nAll results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
