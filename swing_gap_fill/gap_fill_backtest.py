"""
Daily Gap Fill Fade Strategy — QQQ / Large Cap ETFs/Stocks
==========================================================
Thesis: ~90% of daily gaps fill. Price retraces to remove the inefficiency
(the gap), and once 90-95% filled, the gap is "closed" and price rebounds
the other direction — away from the gap. We enter at the fill level,
expecting the rebound after the inefficiency is removed.

Mechanic:
  Gap DOWN: prior close 596, open 592 → price rallies back up
    → SELL LIMIT at ~595 (90-95% fill toward prior close)
    → SL = prior day HIGH
    → TP = 1:1 R:R downward (or 1:2 / partials)

  Gap UP: prior close 600, open 605 → price pulls back down
    → BUY LIMIT at ~600.50 (90-95% fill toward prior close)
    → SL = prior day LOW
    → TP = 1:1 R:R upward

The "last candle extrema" is the prior day's close (daily bar close).
SL at the opposite extrema of that same prior day.

Run:  python3 swing_gap_fill/gap_fill_backtest.py
"""

from __future__ import annotations

import os
import sys
import time as tm
from collections import defaultdict
from dataclasses import dataclass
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

CACHE_DIR = os.path.join(os.path.dirname(__file__), "bar_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


@dataclass
class VariantConfig:
    name: str
    min_gap_pct: float = 0.3
    max_gap_pct: float = 5.0
    fill_pct: float = 0.95           # entry at this % of gap filled (0.90-0.95)
    rr_target: float = 1.0           # 1:1, 1.5:1, 2:1
    partial_tp: bool = False
    partial_pct: float = 0.75        # 75% at 1R
    skip_first_hour: bool = False    # don't enter during first RTH hour
    max_hold_days: int = 10
    longs_only: bool = False         # only fade gap-ups (buy)
    shorts_only: bool = False        # only fade gap-downs (sell)
    max_risk_pct: float = 3.0        # skip if risk > N% of price
    sl_buffer_pct: float = 0.0       # buffer past prior day extrema for SL


@dataclass
class DailyBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class HourlyBar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Trade:
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: datetime
    gap_size_pct: float
    gap_ref_date: str
    variant: str = ""
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl_pct: float = 0.0
    result: str = ""
    risk_pct: float = 0.0
    notes: str = ""
    partial_filled: bool = False
    partial_pnl: float = 0.0


# ── Data Fetching ──

def fetch_daily_bars(ticker: str, start: str, end: str) -> list[DailyBar]:
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_daily_{start}_{end}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        return [DailyBar(r["date"], r["open"], r["high"], r["low"], r["close"], r["volume"])
                for _, r in df.iterrows()]

    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}"
    resp = requests.get(url, params={"apiKey": POLYGON_API_KEY, "adjusted": "true", "sort": "asc", "limit": 5000})
    data = resp.json()
    bars = []
    if data.get("results"):
        for b in data["results"]:
            ts = datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc)
            bars.append(DailyBar(ts.strftime("%Y-%m-%d"), b["o"], b["h"], b["l"], b["c"], b.get("v", 0)))
    if bars:
        pd.DataFrame([vars(b) for b in bars]).to_csv(cache_path, index=False)
    return bars


def fetch_hourly_bars(ticker: str, start: str, end: str) -> list[HourlyBar]:
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_1h_{start}_{end}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        return [HourlyBar(pd.Timestamp(r["timestamp"]), r["open"], r["high"], r["low"],
                          r["close"], r["volume"]) for _, r in df.iterrows()]

    all_bars = []
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    while current < end_dt:
        chunk_end = min(current + timedelta(days=7), end_dt)
        url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/hour/{current.strftime('%Y-%m-%d')}/{chunk_end.strftime('%Y-%m-%d')}"
        resp = requests.get(url, params={"apiKey": POLYGON_API_KEY, "adjusted": "true", "sort": "asc", "limit": 50000})
        data = resp.json()
        if data.get("results"):
            for b in data["results"]:
                ts = datetime.fromtimestamp(b["t"] / 1000, tz=timezone.utc)
                all_bars.append(HourlyBar(ts, b["o"], b["h"], b["l"], b["c"], b.get("v", 0)))
        current = chunk_end + timedelta(days=1)
        tm.sleep(0.15)

    if all_bars:
        pd.DataFrame([{"timestamp": b.timestamp.isoformat(), "open": b.open, "high": b.high,
                        "low": b.low, "close": b.close, "volume": b.volume} for b in all_bars]
                     ).to_csv(cache_path, index=False)
    return all_bars


# ── Trade Simulation ──

def simulate_trade(trade: Trade, hourly_bars: list[HourlyBar], cfg: VariantConfig) -> Trade:
    entry_dt = trade.entry_time
    max_exit = entry_dt + timedelta(days=cfg.max_hold_days)

    partial_tp_level = None
    if cfg.partial_tp:
        risk = abs(trade.entry_price - trade.stop_loss)
        partial_tp_level = (trade.entry_price + risk) if trade.direction == "long" else (trade.entry_price - risk)

    for bar in hourly_bars:
        if bar.timestamp <= entry_dt:
            continue
        if bar.timestamp > max_exit:
            trade.exit_price = bar.close
            trade.exit_time = bar.timestamp
            trade.notes = "max hold"
            break

        if trade.direction == "long":
            if bar.low <= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.timestamp
                trade.notes = "SL hit"
                break
            if cfg.partial_tp and not trade.partial_filled and partial_tp_level and bar.high >= partial_tp_level:
                trade.partial_filled = True
                trade.partial_pnl = (partial_tp_level - trade.entry_price) * cfg.partial_pct
            if bar.high >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.timestamp
                trade.notes = "partial+TP" if trade.partial_filled else "TP hit"
                break
        else:
            if bar.high >= trade.stop_loss:
                trade.exit_price = trade.stop_loss
                trade.exit_time = bar.timestamp
                trade.notes = "SL hit"
                break
            if cfg.partial_tp and not trade.partial_filled and partial_tp_level and bar.low <= partial_tp_level:
                trade.partial_filled = True
                trade.partial_pnl = (trade.entry_price - partial_tp_level) * cfg.partial_pct
            if bar.low <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar.timestamp
                trade.notes = "partial+TP" if trade.partial_filled else "TP hit"
                break

    if trade.exit_price is None:
        relevant = [b for b in hourly_bars if b.timestamp > entry_dt]
        if relevant:
            trade.exit_price = relevant[-1].close
            trade.exit_time = relevant[-1].timestamp
            trade.notes = "data end"
        else:
            trade.exit_price = trade.entry_price
            trade.exit_time = entry_dt
            trade.notes = "no bars"

    move = (trade.exit_price - trade.entry_price) if trade.direction == "long" else (trade.entry_price - trade.exit_price)

    if cfg.partial_tp and trade.partial_filled:
        remaining = 1.0 - cfg.partial_pct
        if trade.notes == "SL hit":
            runner_move = -abs(trade.entry_price - trade.stop_loss)
            trade.pnl_pct = 100 * (trade.partial_pnl + runner_move * remaining) / trade.entry_price
        else:
            trade.pnl_pct = 100 * (trade.partial_pnl + move * remaining) / trade.entry_price
    else:
        trade.pnl_pct = 100 * move / trade.entry_price

    trade.result = "win" if trade.pnl_pct > 0 else "loss"
    return trade


# ── Main Backtest ──

def run_variant(cfg: VariantConfig, ticker: str, daily_bars: list[DailyBar],
                hourly_bars: list[HourlyBar]) -> list[Trade]:
    all_trades = []
    open_trade = None

    hourly_by_date: dict[str, list[HourlyBar]] = defaultdict(list)
    for bar in hourly_bars:
        hourly_by_date[bar.timestamp.strftime("%Y-%m-%d")].append(bar)

    for i in range(1, len(daily_bars)):
        prev = daily_bars[i - 1]
        curr = daily_bars[i]

        # Check if previous trade still open
        if open_trade and open_trade.exit_time:
            curr_dt = datetime.strptime(curr.date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if open_trade.exit_time > curr_dt:
                continue

        gap = curr.open - prev.close
        gap_pct = 100 * gap / prev.close

        if abs(gap_pct) < cfg.min_gap_pct or abs(gap_pct) > cfg.max_gap_pct:
            continue

        # Gap DOWN → SHORT the fill (price rallies back, we sell at 90-95% fill)
        # Gap UP → LONG the fill (price pulls back, we buy at 90-95% fill)
        if gap < 0:
            # Gap down: prior close was higher, we gapped down
            # Price should rally back toward prior close
            # Entry: SELL at fill_pct of gap filled (near prior close)
            direction = "short"
            fill_level = curr.open + abs(gap) * cfg.fill_pct  # price retraces UP
            sl_level = prev.high  # SL at prior day HIGH
            if cfg.sl_buffer_pct > 0:
                sl_level *= (1 + cfg.sl_buffer_pct / 100)
        else:
            # Gap up: prior close was lower, we gapped up
            # Price should pull back toward prior close
            # Entry: BUY at fill_pct of gap filled (near prior close)
            direction = "long"
            fill_level = curr.open - abs(gap) * cfg.fill_pct  # price retraces DOWN
            sl_level = prev.low  # SL at prior day LOW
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

        # Find fill in hourly bars — limit order, need price to reach our level
        day_bars = hourly_by_date.get(curr.date, [])
        filled_bar = None

        # Also check subsequent days (gap can fill days later)
        search_dates = [curr.date]
        curr_dt = datetime.strptime(curr.date, "%Y-%m-%d")
        for d_offset in range(1, min(cfg.max_hold_days, 6)):
            next_d = (curr_dt + timedelta(days=d_offset)).strftime("%Y-%m-%d")
            search_dates.append(next_d)

        first_rth_bar = None
        for search_date in search_dates:
            for bar in hourly_by_date.get(search_date, []):
                h = bar.timestamp.hour
                if not (13 <= h <= 20):
                    continue

                if first_rth_bar is None and search_date == curr.date:
                    first_rth_bar = bar

                # Skip first hour filter
                if cfg.skip_first_hour and first_rth_bar:
                    if search_date == curr.date and (bar.timestamp - first_rth_bar.timestamp).total_seconds() < 3600:
                        continue

                # Check if bar reaches our limit level
                if direction == "short" and bar.high >= entry_price:
                    filled_bar = bar
                    break
                if direction == "long" and bar.low <= entry_price:
                    filled_bar = bar
                    break

            if filled_bar:
                break

        if filled_bar is None:
            continue

        # Check SL wasn't already hit before fill
        # For shorts: if bar.high > SL in the same bar as fill, SL hit first
        if direction == "short" and filled_bar.high >= sl_level:
            # Both SL and entry could be hit in same bar — conservative: skip
            # unless the bar opened below SL (price came up through entry then SL)
            if filled_bar.open >= sl_level:
                continue
        if direction == "long" and filled_bar.low <= sl_level:
            if filled_bar.open <= sl_level:
                continue

        trade = Trade(
            direction=direction,
            entry_price=entry_price,
            stop_loss=round(sl_level, 2),
            take_profit=round(tp_level, 2),
            entry_time=filled_bar.timestamp,
            gap_size_pct=gap_pct,
            gap_ref_date=prev.date,
            variant=cfg.name,
            risk_pct=risk_pct,
        )

        trade = simulate_trade(trade, hourly_bars, cfg)
        all_trades.append(trade)
        open_trade = trade

    return all_trades


# ── Reporting ──

def summarize(name: str, trades: list[Trade]) -> dict:
    if not trades:
        print(f"  {name}: 0 trades")
        return {"name": name, "trades": 0, "total_return_pct": -999}

    wins = sum(1 for t in trades if t.result == "win")
    losses = len(trades) - wins
    wr = 100 * wins / len(trades)
    total_pnl = sum(t.pnl_pct for t in trades)

    win_pnl = [t.pnl_pct for t in trades if t.result == "win"]
    loss_pnl = [t.pnl_pct for t in trades if t.result == "loss"]
    avg_win = np.mean(win_pnl) if win_pnl else 0
    avg_loss = np.mean(loss_pnl) if loss_pnl else 0
    gross_win = sum(win_pnl)
    gross_loss = abs(sum(loss_pnl))
    pf = gross_win / gross_loss if gross_loss > 0 else 999

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        equity += t.pnl_pct
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    hold_hrs = [(t.exit_time - t.entry_time).total_seconds() / 3600
                for t in trades if t.exit_time]
    avg_hold = np.mean(hold_hrs) if hold_hrs else 0

    longs = [t for t in trades if t.direction == "long"]
    shorts = [t for t in trades if t.direction == "short"]

    print(f"\n  {'─'*60}")
    print(f"  {name}")
    print(f"  {'─'*60}")
    print(f"    Trades: {len(trades)} ({wins}W/{losses}L) | WR: {wr:.1f}%")
    print(f"    Total Return: {total_pnl:+.2f}% | PF: {pf:.2f} | Max DD: {max_dd:.2f}%")
    print(f"    Avg Win: {avg_win:+.2f}% | Avg Loss: {avg_loss:+.2f}%")
    print(f"    Avg Hold: {avg_hold:.1f}hrs | Avg Risk: {np.mean([t.risk_pct for t in trades]):.2f}%")
    print(f"    Longs: {len(longs)} ({sum(t.pnl_pct for t in longs):+.1f}%) | Shorts: {len(shorts)} ({sum(t.pnl_pct for t in shorts):+.1f}%)")

    return {
        "name": name, "trades": len(trades), "wins": wins, "wr": wr,
        "total_return_pct": total_pnl, "pf": pf, "max_dd_pct": max_dd,
        "avg_win": avg_win, "avg_loss": avg_loss, "avg_hold_hrs": avg_hold,
        "long_count": len(longs), "short_count": len(shorts),
        "long_ret": sum(t.pnl_pct for t in longs),
        "short_ret": sum(t.pnl_pct for t in shorts),
    }


def plot_results(name: str, trades: list[Trade], out_dir: str):
    if not trades:
        return
    rows = []
    equity = 0.0
    peak = 0.0
    for i, t in enumerate(trades):
        equity += t.pnl_pct
        peak = max(peak, equity)
        rows.append({
            "trade": i + 1, "time": t.exit_time or t.entry_time,
            "pnl_pct": t.pnl_pct, "equity_pct": equity, "dd_pct": peak - equity,
            "direction": t.direction, "result": t.result, "gap_pct": t.gap_size_pct,
            "hold_hrs": (t.exit_time - t.entry_time).total_seconds() / 3600 if t.exit_time else 0,
            "notes": t.notes, "entry": t.entry_price, "sl": t.stop_loss, "tp": t.take_profit,
        })
    df = pd.DataFrame(rows)
    safe = name.replace(" ", "_").replace("/", "_").replace("+", "_").replace(":", "").replace("%", "pct").replace(">=", "gte").replace("<=", "lte")
    df.to_csv(os.path.join(out_dir, f"trades_gap_{safe}.csv"), index=False)

    total_ret = equity
    wins = sum(1 for t in trades if t.result == "win")
    wr = 100 * wins / len(trades)
    gross_win = sum(t.pnl_pct for t in trades if t.result == "win")
    gross_loss = abs(sum(t.pnl_pct for t in trades if t.result == "loss"))
    pf = gross_win / gross_loss if gross_loss > 0 else 0

    # Monthly breakdown
    df["month"] = pd.to_datetime(df["time"], utc=True).dt.to_period("M")
    monthly = df.groupby("month").agg(trades=("pnl_pct", "count"), pnl=("pnl_pct", "sum"),
                                       wr=("result", lambda x: 100 * (x == "win").mean()))
    print(f"\n  Monthly ({name}):")
    for idx, row in monthly.iterrows():
        marker = "+" if row["pnl"] > 0 else " "
        print(f"    {idx}: {int(row['trades'])}t, {marker}{row['pnl']:+.2f}%, {row['wr']:.0f}%WR")

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1, 1]})
    ax = axes[0]
    ax.plot(pd.to_datetime(df["time"]), df["equity_pct"], linewidth=1.8, color="#58a6ff")
    ax.axhline(0, color="#8b949e", linewidth=0.8)
    ax.fill_between(pd.to_datetime(df["time"]), df["equity_pct"], 0,
                     where=df["equity_pct"] >= 0, alpha=0.15, color="#3fb950")
    ax.fill_between(pd.to_datetime(df["time"]), df["equity_pct"], 0,
                     where=df["equity_pct"] < 0, alpha=0.15, color="#f85149")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title(f"Gap Fill Fade: {name} | {len(trades)}t | {total_ret:+.1f}% | {wr:.0f}%WR | PF {pf:.2f}")
    ax.grid(True, alpha=0.2)
    ax = axes[1]
    ax.fill_between(pd.to_datetime(df["time"]), -df["dd_pct"], 0, alpha=0.5, color="#f85149")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.2)
    ax = axes[2]
    colors = ["#3fb950" if r == "win" else "#f85149" for r in df["result"]]
    ax.bar(range(len(df)), df["pnl_pct"], color=colors, width=1, alpha=0.7)
    ax.axhline(0, color="#8b949e", linewidth=0.8)
    ax.set_ylabel("Trade Return (%)")
    ax.set_xlabel("Trade #")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"equity_gap_{safe}.png"), dpi=180)
    plt.close(fig)


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KY in .env"); sys.exit(1)

    ticker = "QQQ"
    start_date = "2024-01-01"
    end_date = "2026-02-22"

    print(f"Fetching {ticker} daily bars...")
    daily_bars = fetch_daily_bars(ticker, start_date, end_date)
    print(f"  {len(daily_bars)} daily bars ({daily_bars[0].date} to {daily_bars[-1].date})")

    print(f"Fetching {ticker} 1h bars...")
    hourly_bars = fetch_hourly_bars(ticker, start_date, end_date)
    print(f"  {len(hourly_bars)} hourly bars")

    # ── Variants ──
    variants = [
        # A: Fill % sweep at 1:1
        VariantConfig("A1: 95% fill, 1:1, gap>=0.3%", fill_pct=0.95, rr_target=1.0, min_gap_pct=0.3),
        VariantConfig("A2: 90% fill, 1:1, gap>=0.3%", fill_pct=0.90, rr_target=1.0, min_gap_pct=0.3),
        VariantConfig("A3: 85% fill, 1:1, gap>=0.3%", fill_pct=0.85, rr_target=1.0, min_gap_pct=0.3),
        VariantConfig("A4: 95% fill, 1:1, gap>=0.5%", fill_pct=0.95, rr_target=1.0, min_gap_pct=0.5),
        VariantConfig("A5: 90% fill, 1:1, gap>=0.5%", fill_pct=0.90, rr_target=1.0, min_gap_pct=0.5),

        # B: R:R sweep
        VariantConfig("B1: 95% fill, 1.5:1, gap>=0.3%", fill_pct=0.95, rr_target=1.5, min_gap_pct=0.3),
        VariantConfig("B2: 95% fill, 2:1, gap>=0.3%", fill_pct=0.95, rr_target=2.0, min_gap_pct=0.3),
        VariantConfig("B3: 90% fill, 1.5:1, gap>=0.5%", fill_pct=0.90, rr_target=1.5, min_gap_pct=0.5),
        VariantConfig("B4: 90% fill, 2:1, gap>=0.5%", fill_pct=0.90, rr_target=2.0, min_gap_pct=0.5),

        # C: Partial TP (75% at 1R, 25% at 2R)
        VariantConfig("C1: 95% fill, 75/25 partial, gap>=0.3%", fill_pct=0.95, rr_target=2.0,
                      partial_tp=True, partial_pct=0.75, min_gap_pct=0.3),
        VariantConfig("C2: 90% fill, 75/25 partial, gap>=0.5%", fill_pct=0.90, rr_target=2.0,
                      partial_tp=True, partial_pct=0.75, min_gap_pct=0.5),

        # D: Skip first hour
        VariantConfig("D1: 95% fill, skip 1hr, 1:1, gap>=0.3%", fill_pct=0.95, rr_target=1.0,
                      skip_first_hour=True, min_gap_pct=0.3),
        VariantConfig("D2: 90% fill, skip 1hr, 1:1, gap>=0.5%", fill_pct=0.90, rr_target=1.0,
                      skip_first_hour=True, min_gap_pct=0.5),

        # E: Direction
        VariantConfig("E1: Shorts only (fade gap-down fills), 95%, 1:1", fill_pct=0.95,
                      rr_target=1.0, min_gap_pct=0.3, shorts_only=True),
        VariantConfig("E2: Longs only (fade gap-up fills), 95%, 1:1", fill_pct=0.95,
                      rr_target=1.0, min_gap_pct=0.3, longs_only=True),

        # F: Larger gaps only
        VariantConfig("F1: 95% fill, 1:1, gap>=0.7%", fill_pct=0.95, rr_target=1.0, min_gap_pct=0.7),
        VariantConfig("F2: 90% fill, 1:1, gap>=1.0%", fill_pct=0.90, rr_target=1.0, min_gap_pct=1.0),

        # G: SL buffer
        VariantConfig("G1: 95% fill, 1:1, SL+0.1% buffer", fill_pct=0.95, rr_target=1.0,
                      min_gap_pct=0.3, sl_buffer_pct=0.1),
    ]

    print(f"\nRunning {len(variants)} variants on {ticker}...")
    results = []
    all_trades = {}
    best_ret = -999
    best_name = ""
    best_trades_list = []

    for cfg in variants:
        trades = run_variant(cfg, ticker, daily_bars, hourly_bars)
        stats = summarize(cfg.name, trades)
        results.append(stats)
        all_trades[cfg.name] = trades
        ret = stats.get("total_return_pct", -999)
        if ret > best_ret and stats.get("trades", 0) >= 5:
            best_ret = ret
            best_name = cfg.name
            best_trades_list = trades

    # Summary table
    print(f"\n{'='*110}")
    print(f"GAP FILL FADE — {ticker} — VARIANT COMPARISON")
    print(f"{'='*110}")
    print(f"{'Variant':<42} {'Trades':>6} {'WR':>6} {'Return':>10} {'PF':>6} {'MaxDD':>8} {'Hold':>7} {'L/S':>10}")
    print(f"{'─'*42} {'─'*6} {'─'*6} {'─'*10} {'─'*6} {'─'*8} {'─'*7} {'─'*10}")
    for r in results:
        if r["trades"] == 0:
            print(f"  {r['name']:<40} {'0':>6}")
            continue
        marker = "+" if r["total_return_pct"] > 0 else " "
        ls = f"{r.get('long_count', 0)}L/{r.get('short_count', 0)}S"
        print(f"  {r['name']:<40} {r['trades']:>6} {r['wr']:>5.1f}% {marker}{r['total_return_pct']:>8.2f}% {r['pf']:>6.2f} {r['max_dd_pct']:>7.2f}% {r['avg_hold_hrs']:>5.1f}hr {ls:>10}")

    if best_trades_list:
        print(f"\n{'='*60}")
        print(f"BEST: {best_name} ({best_ret:+.2f}%)")
        print(f"{'='*60}")
        plot_results(best_name, best_trades_list, out_dir)

        print(f"\n  Trade log:")
        print(f"  {'#':>3} {'Dir':>5} {'Entry':>9} {'SL':>9} {'TP':>9} {'Exit':>9} {'P&L':>7} {'Gap':>6} {'Hold':>7} Notes")
        for i, t in enumerate(best_trades_list):
            hold = (t.exit_time - t.entry_time).total_seconds() / 3600 if t.exit_time else 0
            print(f"  {i+1:>3} {t.direction:>5} {t.entry_price:>9.2f} {t.stop_loss:>9.2f} {t.take_profit:>9.2f} {t.exit_price:>9.2f} {t.pnl_pct:>+6.2f}% {t.gap_size_pct:>+5.1f}% {hold:>5.0f}hr {t.notes}")

    # Plot top 3
    sorted_r = sorted([r for r in results if r["trades"] >= 5], key=lambda r: r["total_return_pct"], reverse=True)
    for r in sorted_r[:3]:
        if r["name"] != best_name:
            plot_results(r["name"], all_trades[r["name"]], out_dir)

    # Comparison chart
    fig, ax = plt.subplots(figsize=(16, 10))
    valid = [r for r in results if r["trades"] > 0]
    names = [r["name"] for r in valid]
    rets = [r["total_return_pct"] for r in valid]
    colors = ["#3fb950" if p > 0 else "#f85149" for p in rets]
    bars_plt = ax.barh(range(len(names)), rets, color=colors, alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, color="#8b949e", linewidth=1)
    ax.set_xlabel("Total Return (%)")
    ax.set_title(f"Gap Fill Fade — {ticker} — Variant Comparison")
    for i, (b, ret) in enumerate(zip(bars_plt, rets)):
        ax.text(ret + (0.1 if ret >= 0 else -0.1), i, f"{ret:+.1f}%",
                va="center", ha="left" if ret >= 0 else "right", fontsize=7)
    ax.grid(True, alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gap_fill_fade_comparison.png"), dpi=180)
    plt.close(fig)

    print(f"\n  All outputs: {out_dir}/")


if __name__ == "__main__":
    main()
