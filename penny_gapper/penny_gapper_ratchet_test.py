"""
Penny Gapper — Ratcheting Fib Exit Strategies
==============================================
Tests fib-layered exits where layer peel events ratchet remaining stops up.

Layer peel = when a layer's trailing stop gets hit, the remaining layers'
stops jump upward (protecting gains).

Configurations tested:
  1. Standard order (50%/30%/20% at tight/mid/wide)
  2. Reversed order (20%/30%/50% at tight/mid/wide) — more $ on wide runner
  3. Ratchet modes:
     a. Jump to next level: remaining stops jump to the just-stopped level
     b. Jump 50% toward next level: remaining stops move halfway up
     c. Jump 75% toward next level
     d. Lock at current highest close: remaining stops go to best close seen
  4. Fib levels from (ramp_low, highest_high) — scales naturally
  5. Fixed % levels for comparison

Also re-tests best strategies from prior analysis for direct comparison.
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
                "entry_price": entry_price,
                "stop_loss": sl,
                "risk": risk,
                "risk_pct": risk / entry_price,
                "ramp_low": ramp_bars["low"].min(),
                "vol_increasing": vol_increasing,
            }
    return None


# =====================================================================
# RATCHETING FIB LAYERED EXITS
# =====================================================================

def sim_ratchet_fib(bars_rth, entry_idx, entry, sl, ramp_low,
                     fib_levels, allocs, ratchet_mode="next_level",
                     ratchet_strength=1.0):
    """
    Layered fib exit with ratcheting.

    fib_levels: list of fib retrace pcts from tight to wide, e.g. [0.236, 0.382, 0.618]
    allocs: list of position allocations per layer (sum to 1.0)
    ratchet_mode:
      "next_level" — on peel, remaining stops jump to the peeled layer's last stop level
      "halfway"    — remaining stops jump 50% toward the peeled layer's stop
      "pct"        — remaining stops jump ratchet_strength % toward peeled stop
      "lock_close" — remaining stops jump to the highest close seen so far
      "none"       — no ratcheting (original behavior)
    """
    risk = entry - sl
    if risk <= 0:
        return 0.0

    highest = entry
    best_close = entry

    # Build layers: each has fib level, allocation, current SL, active flag
    layers = []
    for fib, alloc in zip(fib_levels, allocs):
        layers.append({
            "fib": fib,
            "alloc": alloc,
            "sl": sl,
            "active": True,
            "pnl_r": 0.0,
        })

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]

        # Update highest
        if b["high"] > highest:
            highest = b["high"]
        if b["close"] > best_close:
            best_close = b["close"]

        # Update fib-based trailing stops for all active layers
        for layer in layers:
            if not layer["active"]:
                continue
            # Fib retrace: SL = highest - fib * (highest - ramp_low)
            fib_sl = highest - layer["fib"] * (highest - ramp_low)
            layer["sl"] = max(layer["sl"], fib_sl)

        # Check stops — process from tightest to widest
        peeled_this_bar = False
        peeled_sl = None

        for i_layer, layer in enumerate(layers):
            if not layer["active"]:
                continue

            if b["low"] <= layer["sl"]:
                # This layer gets stopped out
                layer["active"] = False
                layer["pnl_r"] = (layer["sl"] - entry) / risk
                peeled_this_bar = True
                peeled_sl = layer["sl"]

                # RATCHET remaining layers
                if ratchet_mode != "none" and peeled_sl is not None:
                    for remaining in layers[i_layer + 1:]:
                        if not remaining["active"]:
                            continue

                        old_sl = remaining["sl"]

                        if ratchet_mode == "next_level":
                            # Jump to the peeled layer's stop level
                            remaining["sl"] = max(remaining["sl"],
                                                  peeled_sl * ratchet_strength +
                                                  old_sl * (1 - ratchet_strength))
                        elif ratchet_mode == "halfway":
                            # Move halfway from current SL toward peeled SL
                            new_sl = old_sl + 0.5 * (peeled_sl - old_sl)
                            remaining["sl"] = max(remaining["sl"], new_sl)
                        elif ratchet_mode == "pct":
                            # Move ratchet_strength % toward peeled SL
                            new_sl = old_sl + ratchet_strength * (peeled_sl - old_sl)
                            remaining["sl"] = max(remaining["sl"], new_sl)
                        elif ratchet_mode == "lock_close":
                            # Lock at best close minus a small buffer
                            buffer = (highest - ramp_low) * remaining["fib"] * 0.5
                            new_sl = best_close - buffer
                            remaining["sl"] = max(remaining["sl"], new_sl)

        if all(not l["active"] for l in layers):
            break

    # EOD close remaining
    eod = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk

    return sum(l["alloc"] * l["pnl_r"] for l in layers)


def sim_ratchet_pct(bars_rth, entry_idx, entry, sl,
                     trail_pcts, allocs, ratchet_mode="next_level",
                     ratchet_strength=1.0):
    """
    Same ratcheting logic but with fixed % trailing instead of fib.
    trail_pcts: [0.08, 0.15, 0.25] — tight to wide
    """
    risk = entry - sl
    if risk <= 0:
        return 0.0

    highest = entry
    best_close = entry

    layers = []
    for pct, alloc in zip(trail_pcts, allocs):
        layers.append({
            "trail_pct": pct,
            "alloc": alloc,
            "sl": sl,
            "active": True,
            "pnl_r": 0.0,
        })

    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]

        if b["high"] > highest:
            highest = b["high"]
        if b["close"] > best_close:
            best_close = b["close"]

        # Update % trailing stops
        for layer in layers:
            if not layer["active"]:
                continue
            new_sl = highest * (1.0 - layer["trail_pct"])
            layer["sl"] = max(layer["sl"], new_sl)

        # Check and ratchet
        peeled_sl = None
        for i_layer, layer in enumerate(layers):
            if not layer["active"]:
                continue

            if b["low"] <= layer["sl"]:
                layer["active"] = False
                layer["pnl_r"] = (layer["sl"] - entry) / risk
                peeled_sl = layer["sl"]

                if ratchet_mode != "none" and peeled_sl is not None:
                    for remaining in layers[i_layer + 1:]:
                        if not remaining["active"]:
                            continue
                        old_sl = remaining["sl"]
                        if ratchet_mode == "next_level":
                            remaining["sl"] = max(remaining["sl"],
                                                  peeled_sl * ratchet_strength +
                                                  old_sl * (1 - ratchet_strength))
                        elif ratchet_mode == "halfway":
                            new_sl = old_sl + 0.5 * (peeled_sl - old_sl)
                            remaining["sl"] = max(remaining["sl"], new_sl)
                        elif ratchet_mode == "pct":
                            new_sl = old_sl + ratchet_strength * (peeled_sl - old_sl)
                            remaining["sl"] = max(remaining["sl"], new_sl)
                        elif ratchet_mode == "lock_close":
                            buffer = highest * remaining["trail_pct"] * 0.5
                            new_sl = best_close - buffer
                            remaining["sl"] = max(remaining["sl"], new_sl)

        if all(not l["active"] for l in layers):
            break

    eod = bars_rth.iloc[-1]["close"]
    for layer in layers:
        if layer["active"]:
            layer["pnl_r"] = (eod - entry) / risk

    return sum(l["alloc"] * l["pnl_r"] for l in layers)


# Reference strategies
def sim_fixed_rr(bars_rth, entry_idx, entry, sl, rr):
    risk = entry - sl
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


def sim_flat_pct_tsl(bars_rth, entry_idx, entry, sl, trail_pct):
    risk = entry - sl
    highest = entry
    current_sl = sl
    for j in range(entry_idx + 1, len(bars_rth)):
        b = bars_rth.iloc[j]
        if b["low"] <= current_sl:
            return (current_sl - entry) / risk
        if b["high"] > highest:
            highest = b["high"]
            new_sl = highest * (1.0 - trail_pct)
            current_sl = max(current_sl, new_sl)
    return (bars_rth.iloc[-1]["close"] - entry) / risk


def main():
    csv_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_bt_all.csv")
    trade_df = pd.read_csv(csv_path)
    agg = trade_df[(trade_df["mode"] == "aggressive") & (trade_df["rr"] == 2.0)].copy()

    print(f"Testing ratcheting exits on {len(agg)} trades...\n")

    all_results = []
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
        sl = setup["stop_loss"]
        risk = setup["risk"]
        risk_pct = setup["risk_pct"]
        ramp_low = setup["ramp_low"]
        vol_incr = setup["vol_increasing"]
        ei = setup["entry_idx"]

        base = {
            "ticker": ticker, "date": date, "gap_pct": trade["gap_pct"],
            "risk_pct": risk_pct * 100, "vol_increasing": vol_incr,
        }

        strats = {}

        # === REFERENCE STRATEGIES ===
        strats["REF_fixed_2R"] = sim_fixed_rr(rth, ei, entry, sl, 2.0)
        strats["REF_multimodal"] = sim_multimodal(rth, ei, entry, sl, vol_incr)
        strats["REF_tsl_2x_pct"] = sim_flat_pct_tsl(rth, ei, entry, sl, risk_pct * 2.0)

        # === FIB RATCHETING — STANDARD ORDER (50/30/20 tight/mid/wide) ===
        std_fibs = [0.236, 0.382, 0.618]
        std_alloc = [0.50, 0.30, 0.20]

        strats["fib_std_no_ratchet"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, std_alloc, "none")
        strats["fib_std_ratch_next"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, std_alloc, "next_level")
        strats["fib_std_ratch_half"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, std_alloc, "halfway")
        strats["fib_std_ratch_75pct"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, std_alloc, "pct", 0.75)
        strats["fib_std_ratch_lock"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, std_alloc, "lock_close")

        # === FIB RATCHETING — REVERSED ORDER (20/30/50 tight/mid/wide) ===
        rev_alloc = [0.20, 0.30, 0.50]

        strats["fib_rev_no_ratchet"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, rev_alloc, "none")
        strats["fib_rev_ratch_next"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, rev_alloc, "next_level")
        strats["fib_rev_ratch_half"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, rev_alloc, "halfway")
        strats["fib_rev_ratch_75pct"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, rev_alloc, "pct", 0.75)
        strats["fib_rev_ratch_lock"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, rev_alloc, "lock_close")

        # === FIB — EVEN SPLIT (33/33/33) ===
        even_alloc = [0.333, 0.333, 0.334]
        strats["fib_even_no_ratchet"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, even_alloc, "none")
        strats["fib_even_ratch_next"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, even_alloc, "next_level")
        strats["fib_even_ratch_half"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, std_fibs, even_alloc, "halfway")

        # === WIDER FIBS (0.15, 0.30, 0.50) — tighter top layer ===
        tight_fibs = [0.15, 0.30, 0.50]
        strats["fib_tight_rev_no_ratch"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, tight_fibs, rev_alloc, "none")
        strats["fib_tight_rev_ratch_next"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, tight_fibs, rev_alloc, "next_level")
        strats["fib_tight_rev_ratch_half"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, tight_fibs, rev_alloc, "halfway")
        strats["fib_tight_rev_ratch_lock"] = sim_ratchet_fib(
            rth, ei, entry, sl, ramp_low, tight_fibs, rev_alloc, "lock_close")

        # === % RATCHETING — STANDARD ORDER (50/30/20) ===
        std_pcts = [0.08, 0.15, 0.25]
        strats["pct_std_no_ratch"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, std_alloc, "none")
        strats["pct_std_ratch_next"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, std_alloc, "next_level")
        strats["pct_std_ratch_half"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, std_alloc, "halfway")

        # === % RATCHETING — REVERSED (20/30/50) ===
        strats["pct_rev_no_ratch"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, rev_alloc, "none")
        strats["pct_rev_ratch_next"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, rev_alloc, "next_level")
        strats["pct_rev_ratch_half"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, rev_alloc, "halfway")
        strats["pct_rev_ratch_75pct"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, rev_alloc, "pct", 0.75)
        strats["pct_rev_ratch_lock"] = sim_ratchet_pct(
            rth, ei, entry, sl, std_pcts, rev_alloc, "lock_close")

        # === WIDER % LAYERS (10/20/35) reversed ===
        wide_pcts = [0.10, 0.20, 0.35]
        strats["pct_wide_rev_no_ratch"] = sim_ratchet_pct(
            rth, ei, entry, sl, wide_pcts, rev_alloc, "none")
        strats["pct_wide_rev_ratch_next"] = sim_ratchet_pct(
            rth, ei, entry, sl, wide_pcts, rev_alloc, "next_level")
        strats["pct_wide_rev_ratch_half"] = sim_ratchet_pct(
            rth, ei, entry, sl, wide_pcts, rev_alloc, "halfway")
        strats["pct_wide_rev_ratch_lock"] = sim_ratchet_pct(
            rth, ei, entry, sl, wide_pcts, rev_alloc, "lock_close")

        for strat_name, pnl_r in strats.items():
            row = dict(base)
            row["strategy"] = strat_name
            row["pnl_r"] = pnl_r
            all_results.append(row)

        if api_calls % 20 == 0:
            print(f"  {api_calls}/{len(agg)} processed...")
        if api_calls % 5 == 0:
            tm.sleep(0.12)

    res_df = pd.DataFrame(all_results)
    n_trades = len(res_df[res_df["strategy"] == "REF_fixed_2R"])
    print(f"\nProcessed {api_calls} tickers, {n_trades} valid trades, {len(res_df)} sims\n")

    # =====================================================================
    # MAIN TABLE
    # =====================================================================
    categories = [
        ("REFERENCE", [s for s in res_df["strategy"].unique() if s.startswith("REF_")]),
        ("FIB STD ORDER (50/30/20)", [s for s in res_df["strategy"].unique()
                                       if s.startswith("fib_std_")]),
        ("FIB REVERSED (20/30/50)", [s for s in res_df["strategy"].unique()
                                      if s.startswith("fib_rev_")]),
        ("FIB EVEN (33/33/33)", [s for s in res_df["strategy"].unique()
                                  if s.startswith("fib_even_")]),
        ("FIB TIGHT REVERSED", [s for s in res_df["strategy"].unique()
                                 if s.startswith("fib_tight_")]),
        ("% STD ORDER (50/30/20)", [s for s in res_df["strategy"].unique()
                                     if s.startswith("pct_std_")]),
        ("% REVERSED (20/30/50)", [s for s in res_df["strategy"].unique()
                                    if s.startswith("pct_rev_")]),
        ("% WIDE REVERSED", [s for s in res_df["strategy"].unique()
                              if s.startswith("pct_wide_")]),
    ]

    all_stats = []
    for cat_name, strat_list in categories:
        print(f"\n  === {cat_name} ===")
        print(f"  {'Strategy':<32} {'N':>4} {'WR':>6} {'AvgR':>7} {'MedR':>7} "
              f"{'CumR':>8} {'Best':>7} {'P90':>7}")
        print("  " + "-" * 85)

        for strat in sorted(strat_list):
            sub = res_df[res_df["strategy"] == strat]["pnl_r"]
            if sub.empty:
                continue
            wr = (sub > 0).mean() * 100
            avg = sub.mean()
            med = sub.median()
            cum = sub.sum()
            best = sub.max()
            p90 = sub.quantile(0.90)
            all_stats.append({"strat": strat, "cat": cat_name, "wr": wr, "avg": avg,
                              "cum": cum, "best": best, "p90": p90})
            print(f"  {strat:<32} {len(sub):>4} {wr:>5.0f}% {avg:>+6.2f}R {med:>+6.2f}R "
                  f"{cum:>+7.1f}R {best:>+6.1f}R {p90:>+6.1f}R")

    # =====================================================================
    # TOP 15
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP 15 BY CUMULATIVE R")
    print(f"{'=' * 100}")
    top = sorted(all_stats, key=lambda x: x["cum"], reverse=True)[:15]
    print(f"\n  {'#':>2} {'Strategy':<32} {'Category':<25} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'Best':>7}")
    print("  " + "-" * 95)
    for i, s in enumerate(top):
        marker = " ***" if "ratch" in s["strat"] else ""
        print(f"  {i+1:>2} {s['strat']:<32} {s['cat']:<25} {s['wr']:>5.0f}% "
              f"{s['avg']:>+6.2f}R {s['cum']:>+7.1f}R {s['best']:>+6.1f}R{marker}")

    # =====================================================================
    # RATCHET EFFECT — SAME CONFIG, WITH VS WITHOUT
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  RATCHET EFFECT — NO RATCHET VS RATCHET (same layers)")
    print(f"{'=' * 100}")

    comparisons = [
        ("Fib std 50/30/20", "fib_std_no_ratchet", "fib_std_ratch_next", "fib_std_ratch_half"),
        ("Fib rev 20/30/50", "fib_rev_no_ratchet", "fib_rev_ratch_next", "fib_rev_ratch_half"),
        ("% std 50/30/20", "pct_std_no_ratch", "pct_std_ratch_next", "pct_std_ratch_half"),
        ("% rev 20/30/50", "pct_rev_no_ratch", "pct_rev_ratch_next", "pct_rev_ratch_half"),
        ("% wide rev", "pct_wide_rev_no_ratch", "pct_wide_rev_ratch_next", "pct_wide_rev_ratch_half"),
    ]

    print(f"\n  {'Config':<20} {'No Ratch':>10} {'Next Lvl':>10} {'Halfway':>10} {'Delta':>10}")
    print("  " + "-" * 65)
    for label, no_r, next_r, half_r in comparisons:
        s_no = [s for s in all_stats if s["strat"] == no_r]
        s_next = [s for s in all_stats if s["strat"] == next_r]
        s_half = [s for s in all_stats if s["strat"] == half_r]
        if s_no and s_next and s_half:
            no_cum = s_no[0]["cum"]
            next_cum = s_next[0]["cum"]
            half_cum = s_half[0]["cum"]
            best_ratch = max(next_cum, half_cum)
            delta = best_ratch - no_cum
            print(f"  {label:<20} {no_cum:>+9.1f}R {next_cum:>+9.1f}R {half_cum:>+9.1f}R {delta:>+9.1f}R")

    # =====================================================================
    # ALLOCATION EFFECT — STANDARD VS REVERSED VS EVEN
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  ALLOCATION EFFECT — STD vs REVERSED vs EVEN (fib, ratchet_next)")
    print(f"{'=' * 100}")

    for strat, label in [
        ("fib_std_ratch_next", "Std 50/30/20"),
        ("fib_rev_ratch_next", "Rev 20/30/50"),
        ("fib_even_ratch_next", "Even 33/33/33"),
    ]:
        s = [x for x in all_stats if x["strat"] == strat]
        if s:
            print(f"  {label:<20}: cum {s[0]['cum']:>+7.1f}R, avg {s[0]['avg']:>+6.2f}R, "
                  f"WR {s[0]['wr']:.0f}%, best {s[0]['best']:>+6.1f}R")

    # =====================================================================
    # VOL INCREASING FILTER
    # =====================================================================
    print(f"\n{'=' * 100}")
    print("  TOP STRATEGIES — VOL INCREASING FILTER")
    print(f"{'=' * 100}")

    top_names = [s["strat"] for s in top[:10]]

    for label, mask in [
        ("All trades", res_df["ticker"].notna()),
        ("Vol increasing", res_df["vol_increasing"] == True),
        ("Gap >= 100%", res_df["gap_pct"] >= 100),
    ]:
        filtered = res_df[mask]
        n = len(filtered[filtered["strategy"] == top_names[0]])
        if n < 5:
            continue
        print(f"\n  --- {label} ({n} trades) ---")
        print(f"  {'Strategy':<32} {'WR':>6} {'AvgR':>7} {'CumR':>8} {'Best':>7}")
        print("  " + "-" * 60)
        for strat in top_names:
            sub = filtered[filtered["strategy"] == strat]["pnl_r"]
            if sub.empty:
                continue
            wr = (sub > 0).mean() * 100
            avg = sub.mean()
            cum = sub.sum()
            best = sub.max()
            print(f"  {strat:<32} {wr:>5.0f}% {avg:>+6.2f}R {cum:>+7.1f}R {best:>+6.1f}R")

    # =====================================================================
    # CHARTS
    # =====================================================================
    out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Top 15 bar chart
    ax = axes[0, 0]
    names = [s["strat"].replace("REF_", "") for s in top[:15]]
    cums = [s["cum"] for s in top[:15]]
    colors = []
    for s in top[:15]:
        if "REF_" in s["strat"]:
            colors.append("#2196F3")
        elif "ratch" in s["strat"]:
            colors.append("#FF9800")
        else:
            colors.append("#26a69a")
    bars_plot = ax.barh(range(len(names)), cums, color=colors, edgecolor="white")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Cumulative R")
    ax.set_title("Top 15 (blue=ref, orange=ratchet, green=no ratchet)", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.invert_yaxis()

    # Ratchet effect
    ax = axes[0, 1]
    configs = []
    no_ratch_vals = []
    best_ratch_vals = []
    for label, no_r, next_r, half_r in comparisons:
        s_no = [s for s in all_stats if s["strat"] == no_r]
        s_next = [s for s in all_stats if s["strat"] == next_r]
        s_half = [s for s in all_stats if s["strat"] == half_r]
        if s_no and s_next and s_half:
            configs.append(label)
            no_ratch_vals.append(s_no[0]["cum"])
            best_ratch_vals.append(max(s_next[0]["cum"], s_half[0]["cum"]))
    x = np.arange(len(configs))
    ax.bar(x - 0.15, no_ratch_vals, 0.3, color="#ef5350", label="No ratchet", alpha=0.8)
    ax.bar(x + 0.15, best_ratch_vals, 0.3, color="#26a69a", label="Best ratchet", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Cumulative R")
    ax.set_title("Ratchet Effect by Configuration", fontweight="bold")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)

    # Equity curves
    ax = axes[1, 0]
    eq_strats = top_names[:5]
    colors_eq = ["#2196F3", "#FF9800", "#26a69a", "#ef5350", "#9C27B0"]
    for i, strat in enumerate(eq_strats):
        sub = res_df[res_df["strategy"] == strat].sort_values("date")
        eq = sub["pnl_r"].cumsum().values
        ax.plot(eq, label=f"{strat.replace('REF_', '')} ({eq[-1]:+.1f}R)",
                color=colors_eq[i % 5], linewidth=1.5)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative R")
    ax.set_title("Equity Curves — Top 5", fontweight="bold")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    # Distribution
    ax = axes[1, 1]
    for i, strat in enumerate(eq_strats[:3]):
        sub = res_df[res_df["strategy"] == strat]["pnl_r"]
        ax.hist(sub, bins=30, alpha=0.5, label=strat.replace("REF_", ""),
                color=colors_eq[i])
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("PnL (R)")
    ax.set_ylabel("Count")
    ax.set_title("Return Distribution — Top 3", fontweight="bold")
    ax.legend(fontsize=8)

    plt.suptitle("Penny Gapper — Ratcheting Exit Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "penny_ratchet_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    res_df.to_csv(os.path.join(out_dir, "penny_ratchet_results.csv"), index=False)
    print(f"\n  Saved: {out_dir}/penny_ratchet_comparison.png")
    print(f"  Saved: {out_dir}/penny_ratchet_results.csv")


if __name__ == "__main__":
    main()
