"""
Gap Fill V7+TSL Backtest — Multi-Ticker (1m bars)
==================================================
Tests the MES V7 gap fill strategy on equities/ETFs:
  - 85% gap fill entry (limit order)
  - SL at prior day HIGH/LOW
  - 2:1 R:R take profit
  - Immediate TSL: move SL to breakeven (entry) as soon as MFE > 0
  - Compare: 1:1 no-TSL baseline, 2:1 no-TSL, 2:1 + TSL (V7)

Uses 1-minute bars from Polygon for accurate intra-bar TSL simulation.

Run:  python3 swing_gap_fill/gap_fill_v7_tsl_backtest.py
"""

from __future__ import annotations

import os
import sys
import time as tm
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, time
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

CACHE_DIR = os.path.join(os.path.dirname(__file__), "bar_cache")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs_v7")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ET = "US/Eastern"
RTH_START = time(9, 30)
RTH_END = time(16, 0)

# ── Ticker Universe ──
# Phase 1: cached tickers (fast run)
# Phase 2: add remaining tickers
TICKERS = {
    "index_etf": ["QQQ", "SPY", "IWM", "TQQQ"],
    "mega": ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "GOOGL"],
    "large": ["AMD", "NFLX", "CRM", "COST"],
    "mid": ["SNAP", "ROKU", "SQ", "HOOD", "COIN"],
    "small": ["SOFI", "PLTR", "RIVN", "IONQ", "BB"],
}

START = "2024-01-01"
END = "2026-02-20"


# ── Config ──

@dataclass
class VariantConfig:
    name: str
    fill_pct: float = 0.85
    rr_target: float = 2.0
    min_gap_pct: float = 0.3
    max_gap_pct: float = 5.0
    tsl_enabled: bool = True       # V7: move SL to BE when MFE > 0
    tsl_buffer_pct: float = 0.0    # buffer past BE for TSL (% of entry)
    max_risk_pct: float = 3.0      # skip if risk > N% of entry price
    sl_buffer_pct: float = 0.0     # buffer past prior day extrema for SL
    max_hold_bars: int = 390       # max 1m bars to hold (1 full day)
    longs_only: bool = False
    shorts_only: bool = False


@dataclass
class DailyBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Trade:
    ticker: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: Optional[datetime] = None
    gap_size_pct: float = 0.0
    gap_ref_date: str = ""
    variant: str = ""
    risk_pct: float = 0.0
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl_pct: float = 0.0
    pnl_r: float = 0.0
    result: str = ""
    notes: str = ""
    mae_pct: float = 0.0
    mfe_pct: float = 0.0
    tsl_triggered: bool = False
    hold_minutes: float = 0.0


# ── Data Fetching ──

_session = requests.Session()


def fetch_daily_bars(ticker: str, start: str, end: str) -> list[DailyBar]:
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_daily_{start}_{end}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        return [DailyBar(r["date"], r["open"], r["high"], r["low"], r["close"], r["volume"])
                for _, r in df.iterrows()]

    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    resp = _session.get(url, params={"apiKey": POLYGON_API_KEY, "adjusted": "true",
                                      "sort": "asc", "limit": 5000}, timeout=30)
    data = resp.json()
    bars = []
    if data.get("results"):
        for b in data["results"]:
            ts = datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc)
            bars.append(DailyBar(ts.strftime("%Y-%m-%d"), b["o"], b["h"], b["l"], b["c"], b.get("v", 0)))
    if bars:
        pd.DataFrame([vars(b) for b in bars]).to_csv(cache_path, index=False)
    return bars


def fetch_1m_bars_day(ticker: str, trade_date: str) -> pd.DataFrame:
    """Fetch 1-minute bars for a single day. Cached as parquet."""
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_1m_{trade_date}.parquet")
    if os.path.exists(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                return df
        except Exception:
            pass

    url = f"{BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{trade_date}/{trade_date}"
    for attempt in range(3):
        try:
            resp = _session.get(url, params={"apiKey": POLYGON_API_KEY, "adjusted": "true",
                                              "sort": "asc", "limit": 50000}, timeout=30)
            break
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            if attempt < 2:
                tm.sleep(2 ** (attempt + 1))
                continue
            pd.DataFrame().to_parquet(cache_path)
            return pd.DataFrame()
    if resp.status_code != 200:
        pd.DataFrame().to_parquet(cache_path)
        return pd.DataFrame()

    data = resp.json()
    if data.get("resultsCount", 0) == 0 or "results" not in data:
        pd.DataFrame().to_parquet(cache_path)
        return pd.DataFrame()

    rows = []
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz=ET)
        rows.append({
            "timestamp": ts,
            "open": bar["o"], "high": bar["h"], "low": bar["l"],
            "close": bar["c"], "volume": bar.get("v", 0),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path)
    return df


# ── Trade Simulation (1m bars with TSL) ──

def simulate_trade_1m(trade: Trade, bars_1m: pd.DataFrame, cfg: VariantConfig) -> Trade:
    """Simulate a gap fill trade on 1-minute bars with optional TSL."""
    risk = abs(trade.entry_price - trade.stop_loss)
    if risk <= 0:
        trade.result = "skip"
        return trade

    current_sl = trade.stop_loss
    mae = 0.0
    mfe = 0.0

    for i in range(len(bars_1m)):
        bar = bars_1m.iloc[i]

        if i >= cfg.max_hold_bars:
            trade.exit_price = bar["close"]
            trade.exit_time = bar["timestamp"]
            trade.notes = "max hold"
            break

        bh = float(bar["high"])
        bl = float(bar["low"])

        if trade.direction == "long":
            # Track MAE/MFE
            bar_mfe = bh - trade.entry_price
            bar_mae = trade.entry_price - bl
            mfe = max(mfe, bar_mfe)
            mae = max(mae, bar_mae)

            # Check SL first (pessimistic: SL before TP on same bar)
            if bl <= current_sl:
                trade.exit_price = current_sl
                trade.exit_time = bar["timestamp"]
                trade.notes = "TSL-BE hit" if trade.tsl_triggered else "SL hit"
                break

            # Check TP
            if bh >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar["timestamp"]
                trade.notes = "TP hit"
                break

            # TSL: move SL to BE once price has moved favorably
            if cfg.tsl_enabled and not trade.tsl_triggered:
                if bh > trade.entry_price:
                    be_level = trade.entry_price + (trade.entry_price * cfg.tsl_buffer_pct / 100)
                    current_sl = max(current_sl, be_level)
                    trade.tsl_triggered = True

        else:  # short
            bar_mfe = trade.entry_price - bl
            bar_mae = bh - trade.entry_price
            mfe = max(mfe, bar_mfe)
            mae = max(mae, bar_mae)

            # Check SL first
            if bh >= current_sl:
                trade.exit_price = current_sl
                trade.exit_time = bar["timestamp"]
                trade.notes = "TSL-BE hit" if trade.tsl_triggered else "SL hit"
                break

            # Check TP
            if bl <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar["timestamp"]
                trade.notes = "TP hit"
                break

            # TSL: move SL to BE once price has moved favorably
            if cfg.tsl_enabled and not trade.tsl_triggered:
                if bl < trade.entry_price:
                    be_level = trade.entry_price - (trade.entry_price * cfg.tsl_buffer_pct / 100)
                    current_sl = min(current_sl, be_level)
                    trade.tsl_triggered = True

    # If no exit, close at last bar
    if trade.exit_price is None:
        if len(bars_1m) > 0:
            trade.exit_price = float(bars_1m.iloc[-1]["close"])
            trade.exit_time = bars_1m.iloc[-1]["timestamp"]
            trade.notes = "EOD close"
        else:
            trade.exit_price = trade.entry_price
            trade.notes = "no bars"

    # Compute P&L
    if trade.direction == "long":
        move = trade.exit_price - trade.entry_price
    else:
        move = trade.entry_price - trade.exit_price

    trade.pnl_pct = 100 * move / trade.entry_price
    trade.pnl_r = move / risk if risk > 0 else 0.0
    trade.result = "win" if move > 0 else "loss"
    trade.mae_pct = 100 * mae / trade.entry_price
    trade.mfe_pct = 100 * mfe / trade.entry_price

    if trade.entry_time and trade.exit_time:
        try:
            delta = trade.exit_time - trade.entry_time
            trade.hold_minutes = delta.total_seconds() / 60
        except Exception:
            pass

    return trade


# ── Main Backtest Loop ──

def run_variant_ticker(cfg: VariantConfig, ticker: str,
                       daily_bars: list[DailyBar]) -> list[Trade]:
    """Run one variant on one ticker. Fetches 1m bars per signal day."""
    trades = []
    api_calls = 0

    for i in range(1, len(daily_bars)):
        prev = daily_bars[i - 1]
        curr = daily_bars[i]

        gap = curr.open - prev.close
        gap_pct = 100 * gap / prev.close

        if abs(gap_pct) < cfg.min_gap_pct or abs(gap_pct) > cfg.max_gap_pct:
            continue

        # Determine direction
        if gap < 0:
            direction = "short"
            fill_level = curr.open + abs(gap) * cfg.fill_pct
            sl_level = prev.high
            if cfg.sl_buffer_pct > 0:
                sl_level *= (1 + cfg.sl_buffer_pct / 100)
        else:
            direction = "long"
            fill_level = curr.open - abs(gap) * cfg.fill_pct
            sl_level = prev.low
            if cfg.sl_buffer_pct > 0:
                sl_level *= (1 - cfg.sl_buffer_pct / 100)

        if cfg.longs_only and direction == "short":
            continue
        if cfg.shorts_only and direction == "long":
            continue

        entry_price = round(fill_level, 2)
        risk = abs(entry_price - sl_level)
        risk_pct = 100 * risk / entry_price

        if risk < 0.01 or risk_pct > cfg.max_risk_pct:
            continue

        # Validate SL direction
        if direction == "long" and sl_level >= entry_price:
            continue
        if direction == "short" and sl_level <= entry_price:
            continue

        # TP
        if direction == "long":
            tp_level = entry_price + risk * cfg.rr_target
        else:
            tp_level = entry_price - risk * cfg.rr_target

        # Fetch 1m bars for this day
        bars_1m = fetch_1m_bars_day(ticker, curr.date)
        api_calls += 1
        if bars_1m.empty:
            continue

        # Rate limit Polygon (paid plan)
        if api_calls % 50 == 0:
            tm.sleep(0.1)

        # Filter to RTH
        if bars_1m["timestamp"].dt.tz is None:
            bars_1m["timestamp"] = bars_1m["timestamp"].dt.tz_localize(ET)
        rth = bars_1m[
            (bars_1m["timestamp"].dt.time >= RTH_START) &
            (bars_1m["timestamp"].dt.time <= RTH_END)
        ].reset_index(drop=True)

        if len(rth) < 10:
            continue

        # Find fill bar — limit order, need price to reach our level
        fill_idx = None
        for j in range(len(rth)):
            bar = rth.iloc[j]
            if direction == "short" and bar["high"] >= entry_price:
                # Check SL wasn't hit first on same bar
                if bar["high"] >= sl_level and bar["open"] >= sl_level:
                    break  # SL hit before fill
                fill_idx = j
                break
            if direction == "long" and bar["low"] <= entry_price:
                if bar["low"] <= sl_level and bar["open"] <= sl_level:
                    break
                fill_idx = j
                break

        if fill_idx is None:
            continue

        trade = Trade(
            ticker=ticker,
            direction=direction,
            entry_price=entry_price,
            stop_loss=round(sl_level, 4),
            take_profit=round(tp_level, 4),
            entry_time=rth.iloc[fill_idx]["timestamp"],
            gap_size_pct=gap_pct,
            gap_ref_date=prev.date,
            variant=cfg.name,
            risk_pct=risk_pct,
        )

        # Simulate from the bar AFTER fill
        post_fill = rth.iloc[fill_idx + 1:].reset_index(drop=True)
        if len(post_fill) == 0:
            # Filled on last bar of day — close at fill price
            trade.exit_price = entry_price
            trade.exit_time = trade.entry_time
            trade.pnl_pct = 0.0
            trade.pnl_r = 0.0
            trade.result = "loss"
            trade.notes = "EOD fill"
        else:
            trade = simulate_trade_1m(trade, post_fill, cfg)

        trades.append(trade)

    return trades


# ── Reporting ──

def summarize(name: str, trades: list[Trade]) -> dict:
    if not trades:
        return {"name": name, "trades": 0}

    wins = sum(1 for t in trades if t.result == "win")
    wr = 100 * wins / len(trades)
    total_pnl_pct = sum(t.pnl_pct for t in trades)
    total_pnl_r = sum(t.pnl_r for t in trades)

    win_r = [t.pnl_r for t in trades if t.result == "win"]
    loss_r = [t.pnl_r for t in trades if t.result == "loss"]
    gross_win = sum(win_r)
    gross_loss = abs(sum(loss_r))
    pf = gross_win / gross_loss if gross_loss > 0 else 999

    # Drawdown in R
    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        eq += t.pnl_r
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

    avg_hold = np.mean([t.hold_minutes for t in trades if t.hold_minutes > 0])
    tsl_count = sum(1 for t in trades if t.tsl_triggered)
    tsl_be_exits = sum(1 for t in trades if "TSL-BE" in (t.notes or ""))

    longs = [t for t in trades if t.direction == "long"]
    shorts = [t for t in trades if t.direction == "short"]

    return {
        "name": name,
        "trades": len(trades),
        "wins": wins,
        "wr": wr,
        "cum_r": total_pnl_r,
        "cum_pct": total_pnl_pct,
        "pf": pf,
        "max_dd_r": max_dd,
        "avg_win_r": np.mean(win_r) if win_r else 0,
        "avg_loss_r": np.mean(loss_r) if loss_r else 0,
        "avg_hold_min": avg_hold,
        "tsl_triggered": tsl_count,
        "tsl_be_exits": tsl_be_exits,
        "long_count": len(longs),
        "short_count": len(shorts),
        "long_r": sum(t.pnl_r for t in longs),
        "short_r": sum(t.pnl_r for t in shorts),
        "avg_mae_pct": np.mean([t.mae_pct for t in trades]),
        "avg_mfe_pct": np.mean([t.mfe_pct for t in trades]),
    }


def print_summary(s: dict):
    if s.get("trades", 0) == 0:
        print(f"  {s['name']}: 0 trades")
        return
    print(f"\n  {'─'*65}")
    print(f"  {s['name']}")
    print(f"  {'─'*65}")
    print(f"    Trades: {s['trades']} ({s['wins']}W/{s['trades']-s['wins']}L) | WR: {s['wr']:.1f}%")
    print(f"    Cumulative: {s['cum_r']:+.1f}R ({s['cum_pct']:+.1f}%) | PF: {s['pf']:.2f} | Max DD: {s['max_dd_r']:.1f}R")
    print(f"    Avg Win: {s['avg_win_r']:+.2f}R | Avg Loss: {s['avg_loss_r']:+.2f}R")
    print(f"    Avg Hold: {s['avg_hold_min']:.0f}min | Avg MAE: {s['avg_mae_pct']:.2f}% | Avg MFE: {s['avg_mfe_pct']:.2f}%")
    print(f"    TSL triggered: {s['tsl_triggered']}/{s['trades']} | TSL-BE exits: {s['tsl_be_exits']}")
    print(f"    Longs: {s['long_count']} ({s['long_r']:+.1f}R) | Shorts: {s['short_count']} ({s['short_r']:+.1f}R)")


def plot_comparison(all_summaries: list[dict], all_trades: dict[str, list[Trade]]):
    """Plot P&L comparison across variants and equity curves for best."""
    # Bar chart comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    names = [s["name"] for s in all_summaries if s.get("trades", 0) > 0]
    cum_r = [s["cum_r"] for s in all_summaries if s.get("trades", 0) > 0]
    wrs = [s["wr"] for s in all_summaries if s.get("trades", 0) > 0]
    pfs = [s["pf"] for s in all_summaries if s.get("trades", 0) > 0]
    dds = [s["max_dd_r"] for s in all_summaries if s.get("trades", 0) > 0]

    colors = ["#3fb950" if r > 0 else "#f85149" for r in cum_r]

    ax = axes[0, 0]
    ax.barh(names, cum_r, color=colors, height=0.6)
    ax.axvline(0, color="#8b949e", linewidth=0.8)
    ax.set_xlabel("Cumulative R")
    ax.set_title("P&L by Variant")
    ax.grid(True, alpha=0.2, axis="x")

    ax = axes[0, 1]
    ax.barh(names, wrs, color="#58a6ff", height=0.6)
    ax.axvline(50, color="#f85149", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_xlabel("Win Rate %")
    ax.set_title("Win Rate by Variant")
    ax.grid(True, alpha=0.2, axis="x")

    ax = axes[1, 0]
    ax.barh(names, pfs, color="#d29922", height=0.6)
    ax.axvline(1, color="#f85149", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_xlabel("Profit Factor")
    ax.set_title("Profit Factor by Variant")
    ax.grid(True, alpha=0.2, axis="x")

    ax = axes[1, 1]
    ax.barh(names, dds, color="#f85149", height=0.6)
    ax.set_xlabel("Max Drawdown (R)")
    ax.set_title("Max Drawdown by Variant")
    ax.grid(True, alpha=0.2, axis="x")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "v7_tsl_variant_comparison.png"), dpi=180)
    plt.close(fig)

    # Equity curves for top variants
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    for vname, trades in all_trades.items():
        if not trades:
            continue
        sorted_trades = sorted(trades, key=lambda t: t.entry_time or datetime.min)
        eq = np.cumsum([t.pnl_r for t in sorted_trades])
        times = [t.entry_time for t in sorted_trades]
        ax1.plot(times, eq, label=vname, linewidth=1.5)
        dd = np.maximum.accumulate(eq) - eq
        ax2.plot(times, -dd, label=vname, linewidth=1.2)

    ax1.axhline(0, color="#8b949e", linewidth=0.8)
    ax1.set_ylabel("Equity (R)")
    ax1.set_title("V7+TSL Gap Fill — Equity Curves (all tickers combined)")
    ax1.grid(True, alpha=0.2)
    ax1.legend(fontsize=8)

    ax2.axhline(0, color="#8b949e", linewidth=0.8)
    ax2.set_ylabel("Drawdown (R)")
    ax2.grid(True, alpha=0.2)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "v7_tsl_equity_curves.png"), dpi=180)
    plt.close(fig)


def plot_by_cap_bin(results_by_variant: dict[str, list[dict]]):
    """Plot performance breakdown by market cap bin."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    bins = list(TICKERS.keys())
    variant_names = list(results_by_variant.keys())
    x = np.arange(len(bins))
    width = 0.8 / len(variant_names)

    for vi, vname in enumerate(variant_names):
        bin_r = []
        bin_wr = []
        bin_pf = []
        for cap_bin in bins:
            matches = [s for s in results_by_variant[vname] if s.get("cap_bin") == cap_bin]
            if matches:
                bin_r.append(sum(s.get("cum_r", 0) for s in matches))
                bin_wr.append(np.mean([s.get("wr", 0) for s in matches if s.get("trades", 0) > 0]))
                bin_pf.append(np.mean([s.get("pf", 0) for s in matches if s.get("trades", 0) > 0]))
            else:
                bin_r.append(0)
                bin_wr.append(0)
                bin_pf.append(0)

        offset = (vi - len(variant_names) / 2 + 0.5) * width
        axes[0].bar(x + offset, bin_r, width, label=vname, alpha=0.85)
        axes[1].bar(x + offset, bin_wr, width, label=vname, alpha=0.85)
        axes[2].bar(x + offset, bin_pf, width, label=vname, alpha=0.85)

    for ax, title, ylabel in zip(axes, ["Cumulative R", "Win Rate %", "Profit Factor"],
                                       ["R", "%", "PF"]):
        ax.set_xticks(x)
        ax.set_xticklabels(bins)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2, axis="y")

    axes[1].axhline(50, color="#f85149", linewidth=1, linestyle="--", alpha=0.5)
    axes[2].axhline(1, color="#f85149", linewidth=1, linestyle="--", alpha=0.5)

    fig.suptitle("V7+TSL Gap Fill — Performance by Market Cap Bin", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "v7_tsl_by_cap_bin.png"), dpi=180)
    plt.close(fig)


# ── Main ──

def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KY in .env")
        sys.exit(1)

    # Variant definitions
    variants = [
        # Baseline: 1:1, no TSL (what multi-ticker already tested)
        VariantConfig("1R_noTSL", fill_pct=0.85, rr_target=1.0, tsl_enabled=False),

        # 2:1, no TSL (test if higher RR alone helps)
        VariantConfig("2R_noTSL", fill_pct=0.85, rr_target=2.0, tsl_enabled=False),

        # V7: 2:1 + TSL to BE (the MES strategy)
        VariantConfig("V7_2R_TSL", fill_pct=0.85, rr_target=2.0, tsl_enabled=True),

        # V7 with 1.5:1 (compromise)
        VariantConfig("V7_1.5R_TSL", fill_pct=0.85, rr_target=1.5, tsl_enabled=True),

        # V7 with different fill levels
        VariantConfig("V7_90pct", fill_pct=0.90, rr_target=2.0, tsl_enabled=True),
        VariantConfig("V7_95pct", fill_pct=0.95, rr_target=2.0, tsl_enabled=True),

        # V7 with bigger gap filter
        VariantConfig("V7_gap05", fill_pct=0.85, rr_target=2.0, tsl_enabled=True, min_gap_pct=0.5),
    ]

    # Results storage
    all_trades_by_variant: dict[str, list[Trade]] = {v.name: [] for v in variants}
    results_by_variant: dict[str, list[dict]] = {v.name: [] for v in variants}

    total_tickers = sum(len(t) for t in TICKERS.values())
    processed = 0

    for cap_bin, tickers in TICKERS.items():
        print(f"\n{'='*70}")
        print(f"  {cap_bin.upper()} ({len(tickers)} tickers)")
        print(f"{'='*70}")

        for ticker in tickers:
            processed += 1
            print(f"\n  [{processed}/{total_tickers}] {ticker} ({cap_bin})")

            # Fetch daily bars
            daily = fetch_daily_bars(ticker, START, END)
            if len(daily) < 50:
                print(f"    Only {len(daily)} daily bars, skipping")
                continue
            print(f"    {len(daily)} daily bars ({daily[0].date} to {daily[-1].date})")

            # Pre-cache 1m bars for all signal days (fetch once, use for all variants)
            signal_dates = set()
            for i in range(1, len(daily)):
                prev = daily[i - 1]
                curr = daily[i]
                gap_pct = 100 * (curr.open - prev.close) / prev.close
                if abs(gap_pct) >= 0.3:  # min across all variants
                    signal_dates.add(curr.date)
            print(f"    {len(signal_dates)} signal days — pre-caching 1m bars...")
            cached = 0
            for sd in sorted(signal_dates):
                cache_path = os.path.join(CACHE_DIR, f"{ticker}_1m_{sd}.parquet")
                if not os.path.exists(cache_path):
                    fetch_1m_bars_day(ticker, sd)
                    cached += 1
                    if cached % 50 == 0:
                        tm.sleep(0.1)
            if cached > 0:
                print(f"    Fetched {cached} new 1m bar files")

            for cfg in variants:
                trades = run_variant_ticker(cfg, ticker, daily)
                all_trades_by_variant[cfg.name].extend(trades)

                s = summarize(f"{ticker} {cfg.name}", trades)
                s["ticker"] = ticker
                s["cap_bin"] = cap_bin
                results_by_variant[cfg.name].append(s)

                wins = sum(1 for t in trades if t.result == "win")
                cum_r = sum(t.pnl_r for t in trades)
                tsl_be = sum(1 for t in trades if "TSL-BE" in (t.notes or ""))
                wr = 100 * wins / len(trades) if trades else 0
                print(f"    {cfg.name:15s}: {len(trades):3d}t | {wr:5.1f}%WR | "
                      f"{cum_r:+7.1f}R | TSL-BE:{tsl_be}")

    # ── Aggregate Results ──
    print(f"\n\n{'='*70}")
    print("  AGGREGATE RESULTS (all tickers)")
    print(f"{'='*70}")

    all_summaries = []
    for cfg in variants:
        trades = all_trades_by_variant[cfg.name]
        s = summarize(cfg.name, trades)
        all_summaries.append(s)
        print_summary(s)

    # ── Per-Cap-Bin Breakdown ──
    print(f"\n\n{'='*70}")
    print("  BREAKDOWN BY MARKET CAP BIN")
    print(f"{'='*70}")

    header = f"{'Variant':20s} {'Bin':12s} {'Trades':>7s} {'WR':>7s} {'CumR':>8s} {'PF':>7s} {'DD':>7s} {'TSL-BE':>7s}"
    print(f"\n  {header}")
    print(f"  {'─'*len(header)}")

    for cfg in variants:
        for cap_bin in TICKERS.keys():
            tickers_in_bin = [s for s in results_by_variant[cfg.name]
                              if s.get("cap_bin") == cap_bin and s.get("trades", 0) > 0]
            if not tickers_in_bin:
                continue
            total_trades = sum(s["trades"] for s in tickers_in_bin)
            avg_wr = np.mean([s["wr"] for s in tickers_in_bin])
            total_r = sum(s.get("cum_r", 0) for s in tickers_in_bin)
            avg_pf = np.mean([s["pf"] for s in tickers_in_bin])
            avg_dd = np.mean([s.get("max_dd_r", 0) for s in tickers_in_bin])
            total_tsl_be = sum(s.get("tsl_be_exits", 0) for s in tickers_in_bin)

            print(f"  {cfg.name:20s} {cap_bin:12s} {total_trades:7d} {avg_wr:6.1f}% "
                  f"{total_r:+7.1f}R {avg_pf:7.2f} {avg_dd:6.1f}R {total_tsl_be:7d}")
        print()

    # ── Save Results ──
    # Trade-level CSV
    all_trade_rows = []
    for vname, trades in all_trades_by_variant.items():
        for t in trades:
            all_trade_rows.append({
                "variant": vname, "ticker": t.ticker, "direction": t.direction,
                "entry_price": t.entry_price, "stop_loss": t.stop_loss,
                "take_profit": t.take_profit, "exit_price": t.exit_price,
                "entry_time": t.entry_time, "exit_time": t.exit_time,
                "gap_pct": t.gap_size_pct, "risk_pct": t.risk_pct,
                "pnl_pct": t.pnl_pct, "pnl_r": t.pnl_r, "result": t.result,
                "notes": t.notes, "mae_pct": t.mae_pct, "mfe_pct": t.mfe_pct,
                "tsl_triggered": t.tsl_triggered, "hold_min": t.hold_minutes,
            })
    pd.DataFrame(all_trade_rows).to_csv(
        os.path.join(OUT_DIR, "v7_tsl_all_trades.csv"), index=False)

    # Summary CSV
    pd.DataFrame(all_summaries).to_csv(
        os.path.join(OUT_DIR, "v7_tsl_summary.csv"), index=False)

    # Per-ticker results
    all_ticker_results = []
    for vname, results in results_by_variant.items():
        for s in results:
            all_ticker_results.append(s)
    pd.DataFrame(all_ticker_results).to_csv(
        os.path.join(OUT_DIR, "v7_tsl_per_ticker.csv"), index=False)

    # Plots
    plot_comparison(all_summaries, all_trades_by_variant)
    plot_by_cap_bin(results_by_variant)

    print(f"\n  Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
