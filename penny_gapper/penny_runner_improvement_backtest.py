"""
Penny runner improvement backtest (live-parity execution)
=========================================================

Runs multiple parity-style variants on the candle1+fib_tight universe:
- next-bar-open adverse fill model
- conservative intra-bar sequencing (stop check before ratchet update)

Variants tested:
- parity_base
- delay_1r
- runner_overlay
- combo_delay_runner
- combo_delay_runner_time

Outputs:
  outputs/penny_runner_improvement_backtest/summary.csv
  outputs/penny_runner_improvement_backtest/trades_<variant>.csv
  outputs/penny_runner_improvement_backtest/equity_variants.png
  outputs/penny_runner_improvement_backtest/by_time_bucket.csv
  outputs/penny_runner_improvement_backtest/by_gap_bucket.csv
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
OUT_DIR = os.path.join(os.path.dirname(__file__) or ".", "outputs", "penny_runner_improvement_backtest")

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
    entry_minute: int
    vol_spike: float
    vol_increasing: bool


@dataclass
class VariantConfig:
    name: str
    ratchet_activation_r: float = 0.0
    use_runner: bool = False
    fib_alloc_scale: float = 1.0
    runner_alloc: float = 0.0
    runner_trail_risk_mult: float = 2.0
    max_entry_minute: Optional[int] = None  # ET minute-of-day filter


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

        vols = ramp_bars["volume"].values
        vol_increasing = bool(all(vols[k] >= vols[k - 1] for k in range(1, len(vols))))
        pre_vol = float(bars_rth.iloc[max(0, i - 1)]["volume"])
        ramp_vol = float(ramp_bars["volume"].sum())
        vol_spike = (ramp_vol / pre_vol) if pre_vol > 0 else 0.0

        et_ts = bars_rth.iloc[entry_idx]["timestamp"]
        entry_minute = int(et_ts.hour * 60 + et_ts.minute)

        latest = Setup(
            entry_idx=entry_idx,
            ramp_start_idx=i,
            entry_price=entry_price,
            stop_loss=sl,
            risk=risk,
            risk_pct=(risk / entry_price),
            ramp_low=float(ramp_bars["low"].min()),
            entry_time=et_ts,
            entry_minute=entry_minute,
            vol_spike=vol_spike,
            vol_increasing=vol_increasing,
        )

    return latest


def runner_signal(setup: Setup, gap_pct: float) -> bool:
    # Simple, intentionally strict runner classifier (rule-based baseline).
    return bool(
        (gap_pct >= 150.0)
        or (setup.vol_spike >= 5.0 and setup.entry_minute <= 630)
        or (setup.vol_increasing and gap_pct >= 100.0 and setup.entry_minute <= 630)
    )


def init_fib_layers(initial_sl: float, alloc_scale: float) -> list[dict]:
    return [
        {
            "fib": f,
            "alloc": a * alloc_scale,
            "sl": initial_sl,
            "active": True,
            "pnl_r": 0.0,
            "exit_price": None,
        }
        for f, a in zip(FIB_LEVELS, FIB_ALLOCS)
    ]


def apply_stop_hits(layers: list[dict], entry: float, risk: float, trigger_low: float) -> bool:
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


def close_open_layers_eod(layers: list[dict], entry: float, risk: float, eod_price: float) -> None:
    for layer in layers:
        if layer["active"]:
            layer["active"] = False
            layer["pnl_r"] = (eod_price - entry) / risk
            layer["exit_price"] = eod_price


def simulate_variant(rth: pd.DataFrame, setup: Setup, gap_pct: float, cfg: VariantConfig) -> Optional[dict]:
    # Optional entry-time filter for trade selection.
    if cfg.max_entry_minute is not None and setup.entry_minute > cfg.max_entry_minute:
        return None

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

    use_runner_now = cfg.use_runner and runner_signal(setup, gap_pct)
    fib_scale = cfg.fib_alloc_scale if use_runner_now else 1.0
    fib_layers = init_fib_layers(sl, fib_scale)

    runner_active = use_runner_now and cfg.runner_alloc > 0.0
    runner_alloc = cfg.runner_alloc if runner_active else 0.0
    runner_sl = sl
    runner_pnl = 0.0

    highest = entry
    fib_activation_price = entry + (cfg.ratchet_activation_r * risk)
    fib_ratchet_enabled = cfg.ratchet_activation_r <= 0.0

    exit_time = rth.iloc[-1]["timestamp"]
    exit_type = "EOD"

    for j in range(fill_idx, len(rth)):
        bar = rth.iloc[j]
        bh = float(bar["high"])
        bl = float(bar["low"])

        # 1) Conservative: stop checks on existing stops before ratchet update.
        fib_closed = apply_stop_hits(fib_layers, entry, risk, bl)

        if runner_active and bl <= runner_sl:
            runner_active = False
            runner_pnl = (runner_sl - entry) / risk

        if fib_closed and not runner_active:
            exit_time = bar["timestamp"]
            exit_type = "STOP"
            break

        # 2) Update watermark
        if bh > highest:
            highest = bh

        # 3) Enable/update fib ratchet only after activation threshold.
        if not fib_ratchet_enabled and highest >= fib_activation_price:
            fib_ratchet_enabled = True
        if fib_ratchet_enabled:
            recompute_fib_stops(fib_layers, highest, setup.ramp_low)

        # 4) Runner trailing stop update (if enabled)
        if runner_active:
            candidate_runner_sl = highest - (cfg.runner_trail_risk_mult * risk)
            runner_sl = max(runner_sl, candidate_runner_sl)

    else:
        # EOD close for any still-open pieces.
        eod_price = float(rth.iloc[-1]["close"])
        close_open_layers_eod(fib_layers, entry, risk, eod_price)
        if runner_active:
            runner_active = False
            runner_pnl = (eod_price - entry) / risk

    fib_pnl = float(sum(l["alloc"] * l["pnl_r"] for l in fib_layers))
    total_pnl = fib_pnl + (runner_alloc * runner_pnl)

    # Approx weighted exit price for diagnostics.
    fib_exit_price = float(sum(l["alloc"] * (l["exit_price"] or entry) for l in fib_layers))
    if runner_alloc > 0:
        if runner_pnl == 0.0 and not cfg.use_runner:
            runner_exit_price = entry
        else:
            runner_exit_price = entry + runner_pnl * risk
        exit_price = fib_exit_price + runner_alloc * runner_exit_price
    else:
        exit_price = fib_exit_price

    return {
        "entry_time": rth.iloc[fill_idx]["timestamp"],
        "exit_time": exit_time,
        "entry_price": entry,
        "exit_price": exit_price,
        "pnl_r": total_pnl,
        "risk_pct": risk / entry,
        "exit_type": exit_type,
        "runner_used": use_runner_now,
    }


def summarize(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {
            "trades": 0,
            "wr_pct": 0.0,
            "avg_r": 0.0,
            "cum_r": 0.0,
            "max_dd_r": 0.0,
            "pf": 0.0,
        }

    pnl = trades["pnl_r"].astype(float)
    eq = pnl.cumsum()
    dd = eq.cummax() - eq

    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gross_win = float(wins.sum())
    gross_loss = float(losses.sum())
    pf = gross_win / abs(gross_loss) if gross_loss < 0 else np.inf

    return {
        "trades": int(len(trades)),
        "wr_pct": float((pnl > 0).mean() * 100.0),
        "avg_r": float(pnl.mean()),
        "cum_r": float(pnl.sum()),
        "max_dd_r": float(dd.max()),
        "pf": float(pf),
        "runner_use_pct": float(trades["runner_used"].mean() * 100.0) if "runner_used" in trades else 0.0,
    }


def bucket_stats(all_trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if all_trades.empty:
        empty = pd.DataFrame(columns=["variant", "bucket", "trades", "wr_pct", "avg_r", "cum_r"])
        return empty, empty

    work = all_trades.copy()
    ts = pd.to_datetime(work["entry_time"])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(ET)
    else:
        ts = ts.dt.tz_convert(ET)
    work["entry_time"] = ts

    mins = ts.dt.hour * 60 + ts.dt.minute
    floor_mins = (mins // 30) * 30
    work["time_bucket"] = (
        (floor_mins // 60).astype(int).astype(str).str.zfill(2)
        + ":"
        + (floor_mins % 60).astype(int).astype(str).str.zfill(2)
    )

    work["gap_bucket"] = pd.cut(
        work["gap_pct"],
        bins=[19.999, 50, 70, 100, 150, 250, 10000],
        labels=["20-50", "50-70", "70-100", "100-150", "150-250", "250+"],
        include_lowest=True,
    )

    def _agg(grp_col: str) -> pd.DataFrame:
        return (
            work.groupby(["variant", grp_col], dropna=False, observed=False)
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


def plot_equity(variant_trades: dict[str, pd.DataFrame], out_path: str):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

    for i, (name, df) in enumerate(variant_trades.items()):
        if df.empty:
            continue
        d = df.sort_values("entry_time").copy()
        d["eq_r"] = d["pnl_r"].cumsum()
        d["dd_r"] = d["eq_r"].cummax() - d["eq_r"]
        c = colors[i % len(colors)]
        ax1.plot(pd.to_datetime(d["entry_time"]), d["eq_r"], label=name, color=c, linewidth=1.8)
        ax2.plot(pd.to_datetime(d["entry_time"]), -d["dd_r"], label=f"{name} DD", color=c, linewidth=1.4)

    ax1.axhline(0, color="black", linewidth=1, alpha=0.35)
    ax1.set_ylabel("Equity (R)")
    ax1.set_title("Penny runner improvement variants (live-parity execution)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.axhline(0, color="black", linewidth=1, alpha=0.35)
    ax2.set_ylabel("Drawdown (R)")
    ax2.set_xlabel("Entry Time (ET)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8)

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

    variants = [
        VariantConfig(name="parity_base"),
        VariantConfig(name="delay_1r", ratchet_activation_r=1.0),
        VariantConfig(name="runner_overlay", use_runner=True, fib_alloc_scale=0.60, runner_alloc=0.40, runner_trail_risk_mult=2.5),
        VariantConfig(name="combo_delay_runner", ratchet_activation_r=1.0, use_runner=True, fib_alloc_scale=0.60, runner_alloc=0.40, runner_trail_risk_mult=2.5),
        VariantConfig(name="combo_delay_runner_time", ratchet_activation_r=1.0, use_runner=True, fib_alloc_scale=0.60, runner_alloc=0.40, runner_trail_risk_mult=2.5, max_entry_minute=720),
    ]

    rows_by_variant: dict[str, list[dict]] = {v.name: [] for v in variants}

    skipped_missing = 0
    skipped_setup = 0

    for _, u in universe.iterrows():
        ticker = str(u["ticker"])
        trade_date = str(u["date"])
        gap_pct = float(u["gap_pct"])

        bars = get_bars_1m_cached(ticker, trade_date)
        if bars.empty:
            skipped_missing += 1
            continue

        if bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize(ET)

        rth = bars[(bars["timestamp"].dt.time >= RTH_START) & (bars["timestamp"].dt.time <= RTH_END)].reset_index(drop=True)
        if len(rth) < 10:
            skipped_missing += 1
            continue

        setup = detect_latest_ramp(rth)
        if setup is None:
            skipped_setup += 1
            continue

        for cfg in variants:
            sim = simulate_variant(rth, setup, gap_pct, cfg)
            if sim is None:
                continue
            sim.update(
                {
                    "variant": cfg.name,
                    "ticker": ticker,
                    "date": trade_date,
                    "gap_pct": gap_pct,
                    "entry_minute": setup.entry_minute,
                    "vol_spike": setup.vol_spike,
                    "vol_increasing": setup.vol_increasing,
                }
            )
            rows_by_variant[cfg.name].append(sim)

    variant_dfs = {name: pd.DataFrame(rows) for name, rows in rows_by_variant.items()}

    summary_rows = []
    for cfg in variants:
        df = variant_dfs[cfg.name]
        stats = summarize(df)
        summary_rows.append({"variant": cfg.name, **stats})

        df.to_csv(os.path.join(OUT_DIR, f"trades_{cfg.name}.csv"), index=False)

    summary = pd.DataFrame(summary_rows).sort_values("cum_r", ascending=False)
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

    all_trades = pd.concat([df for df in variant_dfs.values() if not df.empty], ignore_index=True)
    by_time, by_gap = bucket_stats(all_trades)
    by_time.to_csv(os.path.join(OUT_DIR, "by_time_bucket.csv"), index=False)
    by_gap.to_csv(os.path.join(OUT_DIR, "by_gap_bucket.csv"), index=False)

    plot_equity(variant_dfs, os.path.join(OUT_DIR, "equity_variants.png"))

    print("Universe:", len(universe))
    print("Skipped missing bars:", skipped_missing, "| skipped no setup:", skipped_setup)
    print("\nSummary:")
    print(summary.to_string(index=False))
    print("\nSaved outputs:", OUT_DIR)


if __name__ == "__main__":
    main()
