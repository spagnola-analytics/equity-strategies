"""
Penny fib-tight parity backtest
===============================

Compares the legacy optimistic simulation against a live-parity simulation.
Universe source: outputs/penny_grid_test/grid_results.parquet, combo=candle1+fib_tight.

Parity model changes:
- Detect latest valid 3-candle ramp (not first historical ramp)
- Entry at next bar open after ramp signal (adverse fill model)
- Fib trailing stop update uses conservative bar sequencing:
  stop check first, then ratchet high-watermark
- Fib levels aligned to live trader defaults: [0.03, 0.08, 0.38]
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

ET = "US/Eastern"
RTH_START = pd.Timestamp("09:30").time()
RTH_END = pd.Timestamp("16:00").time()

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"
CACHE_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "bar_cache")
OUT_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_fib_parity_backtest")

MIN_RAMP_CANDLES = 3
MAX_RISK_PCT = 0.30
FIB_LEVELS = [0.03, 0.08, 0.38]
FIB_ALLOCS = [0.25, 0.35, 0.40]

_session = requests.Session()


@dataclass
class Setup:
    entry_idx: int
    ramp_start_idx: int
    entry_price: float
    stop_loss: float
    risk: float
    risk_pct: float
    ramp_low: float
    entry_time: pd.Timestamp


def get_bars_1m_cached(ticker: str, trade_date: str) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{ticker}_{trade_date}.parquet")
    if os.path.exists(cache_file):
        try:
            return pd.read_parquet(cache_file)
        except Exception:
            pass

    if not POLYGON_API_KEY:
        return pd.DataFrame()

    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{trade_date}/{trade_date}"
    r = _session.get(
        url,
        params={
            "adjusted": "true",
            "sort": "asc",
            "limit": 50000,
            "apiKey": POLYGON_API_KEY,
        },
        timeout=30,
    )
    if r.status_code != 200:
        return pd.DataFrame()

    data = r.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        pd.DataFrame().to_parquet(cache_file, index=False)
        return pd.DataFrame()

    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz=ET)
        rows.append(
            {
                "timestamp": ts,
                "open": bar["o"],
                "high": bar["h"],
                "low": bar["l"],
                "close": bar["c"],
                "volume": bar.get("v", 0),
            }
        )
    df = pd.DataFrame(rows)
    df.to_parquet(cache_file, index=False)
    return df


def detect_latest_ramp(bars_rth: pd.DataFrame) -> Optional[Setup]:
    latest: Optional[Setup] = None
    for i in range(len(bars_rth) - MIN_RAMP_CANDLES + 1):
        ramp_ok = True
        for j in range(MIN_RAMP_CANDLES):
            bar = bars_rth.iloc[i + j]
            if bar["close"] <= bar["open"]:
                ramp_ok = False
                break
            if j > 0 and bar["close"] < bars_rth.iloc[i + j - 1]["close"]:
                ramp_ok = False
                break
        if not ramp_ok:
            continue

        entry_idx = i + MIN_RAMP_CANDLES - 1
        ramp_bars = bars_rth.iloc[i:entry_idx + 1]
        entry_price = float(bars_rth.iloc[entry_idx]["close"])
        sl = float(bars_rth.iloc[i]["low"])
        risk = entry_price - sl
        if risk <= 0 or (risk / entry_price) > MAX_RISK_PCT:
            continue

        latest = Setup(
            entry_idx=entry_idx,
            ramp_start_idx=i,
            entry_price=entry_price,
            stop_loss=sl,
            risk=risk,
            risk_pct=(risk / entry_price),
            ramp_low=float(ramp_bars["low"].min()),
            entry_time=bars_rth.iloc[entry_idx]["timestamp"],
        )

    return latest


def init_layers(sl: float) -> list[dict]:
    return [
        {"fib": f, "alloc": a, "sl": sl, "active": True, "pnl_r": 0.0, "exit_price": None}
        for f, a in zip(FIB_LEVELS, FIB_ALLOCS)
    ]


def apply_stop_hits(layers: list[dict], entry: float, risk: float, trigger_low: float) -> bool:
    """Close layers whose stop is touched; returns True if all layers are closed."""
    for i, layer in enumerate(layers):
        if not layer["active"]:
            continue
        if trigger_low <= layer["sl"]:
            layer["active"] = False
            layer["pnl_r"] = (layer["sl"] - entry) / risk
            layer["exit_price"] = layer["sl"]
            for rem in layers[i + 1:]:
                if rem["active"]:
                    rem["sl"] = max(rem["sl"], layer["sl"])
    return all(not l["active"] for l in layers)


def recompute_fib_stops(layers: list[dict], highest: float, ramp_low: float) -> None:
    for layer in layers:
        if not layer["active"]:
            continue
        fib_sl = highest - layer["fib"] * (highest - ramp_low)
        layer["sl"] = max(layer["sl"], fib_sl)


def close_at_eod(layers: list[dict], entry: float, risk: float, eod_price: float) -> None:
    for layer in layers:
        if layer["active"]:
            layer["active"] = False
            layer["pnl_r"] = (eod_price - entry) / risk
            layer["exit_price"] = eod_price


def weighted_pnl_r(layers: list[dict]) -> float:
    return float(sum(l["alloc"] * l["pnl_r"] for l in layers))


def simulate_legacy_optimistic(rth: pd.DataFrame, setup: Setup) -> Optional[dict]:
    """Old behavior: entry at signal close; ratchet high first, then stop checks."""
    entry = setup.entry_price
    sl = setup.stop_loss
    risk = entry - sl
    if risk <= 0:
        return None

    layers = init_layers(sl)
    highest = entry

    for j in range(setup.entry_idx + 1, len(rth)):
        bar = rth.iloc[j]
        bh = float(bar["high"])
        bl = float(bar["low"])

        if bh > highest:
            highest = bh
        recompute_fib_stops(layers, highest, setup.ramp_low)

        if apply_stop_hits(layers, entry, risk, bl):
            return {
                "entry_idx": setup.entry_idx,
                "entry_time": setup.entry_time,
                "entry_price": entry,
                "exit_time": bar["timestamp"],
                "exit_price": sum(l["alloc"] * (l["exit_price"] or entry) for l in layers),
                "pnl_r": weighted_pnl_r(layers),
                "risk_pct": risk / entry,
            }

    eod = float(rth.iloc[-1]["close"])
    close_at_eod(layers, entry, risk, eod)
    return {
        "entry_idx": setup.entry_idx,
        "entry_time": setup.entry_time,
        "entry_price": entry,
        "exit_time": rth.iloc[-1]["timestamp"],
        "exit_price": eod,
        "pnl_r": weighted_pnl_r(layers),
        "risk_pct": risk / entry,
    }


def simulate_live_parity(rth: pd.DataFrame, setup: Setup) -> Optional[dict]:
    """Parity behavior: next-bar-open fill; stop check before ratchet each bar."""
    fill_idx = setup.entry_idx + 1
    if fill_idx >= len(rth):
        return None

    signal_close = setup.entry_price
    fill_open = float(rth.iloc[fill_idx]["open"])
    entry = max(signal_close, fill_open)  # adverse fill model for long entries

    sl = setup.stop_loss
    risk = entry - sl
    if risk <= 0 or (risk / entry) > MAX_RISK_PCT:
        return None

    layers = init_layers(sl)
    highest = entry

    for j in range(fill_idx, len(rth)):
        bar = rth.iloc[j]
        bh = float(bar["high"])
        bl = float(bar["low"])

        # Conservative sequencing: stop on current SL, then ratchet.
        if apply_stop_hits(layers, entry, risk, bl):
            return {
                "entry_idx": fill_idx,
                "entry_time": rth.iloc[fill_idx]["timestamp"],
                "entry_price": entry,
                "exit_time": bar["timestamp"],
                "exit_price": sum(l["alloc"] * (l["exit_price"] or entry) for l in layers),
                "pnl_r": weighted_pnl_r(layers),
                "risk_pct": risk / entry,
            }

        if bh > highest:
            highest = bh
        recompute_fib_stops(layers, highest, setup.ramp_low)

    eod = float(rth.iloc[-1]["close"])
    close_at_eod(layers, entry, risk, eod)
    return {
        "entry_idx": fill_idx,
        "entry_time": rth.iloc[fill_idx]["timestamp"],
        "entry_price": entry,
        "exit_time": rth.iloc[-1]["timestamp"],
        "exit_price": eod,
        "pnl_r": weighted_pnl_r(layers),
        "risk_pct": risk / entry,
    }


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "trades": 0,
            "wr_pct": 0.0,
            "avg_r": 0.0,
            "cum_r": 0.0,
            "max_dd_r": 0.0,
            "pf": 0.0,
        }

    pnl = df["pnl_r"].astype(float)
    eq = pnl.cumsum()
    dd = eq.cummax() - eq
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum())
    gross_loss = float(losses.sum())
    pf = gross_win / abs(gross_loss) if gross_loss < 0 else np.inf

    return {
        "trades": int(len(df)),
        "wr_pct": float((pnl > 0).mean() * 100.0),
        "avg_r": float(pnl.mean()),
        "cum_r": float(pnl.sum()),
        "max_dd_r": float(dd.max()),
        "pf": float(pf),
    }


def bucket_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        empty = pd.DataFrame(columns=["bucket", "trades", "wr_pct", "avg_r", "cum_r"])
        return empty, empty

    work = df.copy()
    ts = pd.to_datetime(work["entry_time"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(ET)
    else:
        ts = ts.dt.tz_convert(ET)
    work["entry_time"] = ts

    mins = ts.dt.hour * 60 + ts.dt.minute
    floor_mins = (mins // 30) * 30
    work["time_bucket"] = (
        (floor_mins // 60).astype(int).astype(str).str.zfill(2) + ":" +
        (floor_mins % 60).astype(int).astype(str).str.zfill(2)
    )

    work["gap_bucket"] = pd.cut(
        work["gap_pct"],
        bins=[19.999, 50, 70, 100, 150, 250, 10000],
        labels=["20-50", "50-70", "70-100", "100-150", "150-250", "250+"],
        include_lowest=True,
    )

    def _agg(grp_col: str) -> pd.DataFrame:
        return (
            work.groupby(grp_col, dropna=False, observed=False)
            .agg(
                trades=("pnl_r", "size"),
                wr_pct=("pnl_r", lambda s: float((s > 0).mean() * 100.0)),
                avg_r=("pnl_r", "mean"),
                cum_r=("pnl_r", "sum"),
            )
            .reset_index()
            .rename(columns={grp_col: "bucket"})
        )

    return _agg("time_bucket"), _agg("gap_bucket")


def plot_equity(baseline: pd.DataFrame, parity: pd.DataFrame, out_path: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for label, df, color in [
        ("Legacy optimistic", baseline, "#1f77b4"),
        ("Live parity", parity, "#d62728"),
    ]:
        if df.empty:
            continue
        work = df.sort_values("entry_time").copy()
        work["eq_r"] = work["pnl_r"].cumsum()
        work["dd_r"] = work["eq_r"].cummax() - work["eq_r"]
        ax1.plot(pd.to_datetime(work["entry_time"]), work["eq_r"], label=label, color=color, linewidth=1.8)
        ax2.plot(pd.to_datetime(work["entry_time"]), -work["dd_r"], label=f"{label} DD", color=color, linewidth=1.4)

    ax1.axhline(0, color="black", linewidth=1, alpha=0.35)
    ax1.set_ylabel("Equity (R)")
    ax1.set_title("Penny fib-tight: legacy vs live-parity backtest")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.axhline(0, color="black", linewidth=1, alpha=0.35)
    ax2.set_ylabel("Drawdown (R)")
    ax2.set_xlabel("Entry Time (ET)")
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    grid_path = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_grid_test", "grid_results.parquet")
    grid = pd.read_parquet(grid_path)
    universe = (
        grid[grid["combo"] == "candle1+fib_tight"]
        [["ticker", "date", "gap_pct"]]
        .drop_duplicates()
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )

    rows_old = []
    rows_new = []

    missing_bars = 0
    no_setup = 0
    skipped_fill = 0

    for _, row in universe.iterrows():
        ticker = str(row["ticker"])
        trade_date = str(row["date"])
        gap_pct = float(row["gap_pct"])

        bars = get_bars_1m_cached(ticker, trade_date)
        if bars.empty:
            missing_bars += 1
            continue

        if bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize(ET)

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) & (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            missing_bars += 1
            continue

        setup = detect_latest_ramp(rth)
        if setup is None:
            no_setup += 1
            continue

        old = simulate_legacy_optimistic(rth, setup)
        new = simulate_live_parity(rth, setup)
        if new is None:
            skipped_fill += 1
            continue

        if old is not None:
            old.update({"ticker": ticker, "date": trade_date, "gap_pct": gap_pct, "model": "legacy"})
            rows_old.append(old)

        new.update({"ticker": ticker, "date": trade_date, "gap_pct": gap_pct, "model": "parity"})
        rows_new.append(new)

    old_df = pd.DataFrame(rows_old)
    new_df = pd.DataFrame(rows_new)

    sum_old = summarize(old_df)
    sum_new = summarize(new_df)

    summary_df = pd.DataFrame([
        {"variant": "legacy_optimistic", **sum_old},
        {"variant": "live_parity", **sum_new},
        {
            "variant": "coverage",
            "trades": len(universe),
            "wr_pct": np.nan,
            "avg_r": np.nan,
            "cum_r": np.nan,
            "max_dd_r": np.nan,
            "pf": np.nan,
            "missing_bars": missing_bars,
            "no_setup": no_setup,
            "skipped_fill": skipped_fill,
        },
    ])

    old_time, old_gap = bucket_stats(old_df)
    new_time, new_gap = bucket_stats(new_df)

    old_df.to_csv(os.path.join(OUT_DIR, "trades_legacy_optimistic.csv"), index=False)
    new_df.to_csv(os.path.join(OUT_DIR, "trades_live_parity.csv"), index=False)
    summary_df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    old_time.to_csv(os.path.join(OUT_DIR, "legacy_by_time_bucket.csv"), index=False)
    new_time.to_csv(os.path.join(OUT_DIR, "parity_by_time_bucket.csv"), index=False)
    old_gap.to_csv(os.path.join(OUT_DIR, "legacy_by_gap_bucket.csv"), index=False)
    new_gap.to_csv(os.path.join(OUT_DIR, "parity_by_gap_bucket.csv"), index=False)

    plot_equity(old_df, new_df, os.path.join(OUT_DIR, "equity_legacy_vs_parity.png"))

    print("Universe:", len(universe))
    print("Missing bars:", missing_bars, "| no setup:", no_setup, "| skipped fill:", skipped_fill)
    print("\nLegacy optimistic:", sum_old)
    print("Live parity:", sum_new)
    print("\nSaved outputs:", OUT_DIR)


if __name__ == "__main__":
    main()
