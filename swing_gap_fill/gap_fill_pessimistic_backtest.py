"""
Equity Gap Fill — Pessimistic Parity Backtest
==============================================
Tests the daily gap fill fade strategy on equities with realistic assumptions.
Uses 1-minute Polygon bars (cached per-day parquet files).

Runs two variants side-by-side per ticker:
  legacy   — perfect fills at limit price, no costs, SL before TP
  parity   — adverse fills, spread cost, commission, same-bar guard

Tests multiple R:R targets (0.5, 1.0, 1.5, 2.0) with NO TSL,
since we proved on MES that TSL just creates breakeven churn.

Usage:  python3 swing_gap_fill/gap_fill_pessimistic_backtest.py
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
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs_pessimistic")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ET = "US/Eastern"
RTH_START = time(9, 30)
RTH_END = time(16, 0)

# ── Ticker Universe (grouped by market cap tier) ──
TICKERS = {
    "index_etf": ["QQQ", "SPY", "IWM"],
    "mega": ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "GOOGL"],
    "large": ["AMD", "NFLX", "CRM", "COST"],
    "mid": ["SNAP", "ROKU", "SQ", "HOOD", "COIN"],
    "small": ["SOFI", "PLTR", "RIVN", "IONQ", "BB"],
}

START = "2024-01-01"
END = "2026-02-20"

# ── Strategy Constants ──
MIN_GAP_PCT = 0.3
MAX_GAP_PCT = 5.0
MAX_RISK_PCT = 3.0           # skip if SL distance > 3% of price
SL_BUFFER_PCT = 0.15         # 0.15% buffer past prior day H/L (matches live trader)
FILL_PCT = 0.85              # 85% gap fill entry level

# Pessimistic constants
SPREAD_COST_BPS = 5           # 5bps spread cost (entry + exit)
COMMISSION_PER_SHARE = 0.005  # $0.005/share typical
SLIPPAGE_PCT = 0.02           # 2bps adverse fill slippage on limit order

_session = requests.Session()


# ── Data Classes ──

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
    tier: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    gap_size_pct: float = 0.0
    gap_ref_date: str = ""
    risk_pct: float = 0.0
    pnl_pct: float = 0.0
    pnl_r: float = 0.0
    result: str = ""
    notes: str = ""
    rr_target: float = 1.0
    variant: str = ""


# ── Data Fetching ──

def fetch_daily_bars(ticker: str, start: str, end: str) -> list[DailyBar]:
    cache_path = os.path.join(CACHE_DIR, f"{ticker}_daily_{start}_{end}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path)
        return [DailyBar(r["date"], r["open"], r["high"], r["low"], r["close"], r.get("volume", 0))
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
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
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
    from zoneinfo import ZoneInfo
    etz = ZoneInfo(ET)
    for bar in data["results"]:
        ts = pd.Timestamp(bar["t"], unit="ms", tz=etz)
        rows.append({
            "timestamp": ts,
            "open": bar["o"], "high": bar["h"], "low": bar["l"],
            "close": bar["c"], "volume": bar.get("v", 0),
        })
    df = pd.DataFrame(rows)
    df.to_parquet(cache_path)
    return df


# ── Trade Simulation ──

def simulate_gap_trade(
    ticker: str, tier: str, direction: str, entry_price: float,
    sl_price: float, rr_target: float, gap_pct: float, gap_ref: str,
    rth_bars: pd.DataFrame, pessimistic: bool = False,
) -> Optional[Trade]:
    """Simulate a single gap fill trade on 1m RTH bars.

    pessimistic=False: perfect fill at entry_price, no costs
    pessimistic=True: adverse fill, spread, commission, same-bar guard
    """
    risk = abs(entry_price - sl_price)
    risk_pct = 100 * risk / entry_price

    if direction == "long":
        tp_price = entry_price + risk * rr_target
    else:
        tp_price = entry_price - risk * rr_target

    variant = "parity" if pessimistic else "legacy"

    # Find fill bar
    fill_idx = None
    for j in range(len(rth_bars)):
        bar = rth_bars.iloc[j]
        if direction == "short" and bar["high"] >= entry_price:
            fill_idx = j
            break
        if direction == "long" and bar["low"] <= entry_price:
            fill_idx = j
            break

    if fill_idx is None:
        return Trade(
            ticker=ticker, tier=tier, direction=direction,
            entry_price=entry_price, stop_loss=sl_price,
            take_profit=tp_price, gap_size_pct=gap_pct,
            gap_ref_date=gap_ref, risk_pct=risk_pct,
            result="no_fill", notes="no_fill",
            rr_target=rr_target, variant=variant,
        )

    fill_bar = rth_bars.iloc[fill_idx]

    # Same-bar guard (parity): if fill bar also reaches SL, skip
    if pessimistic:
        if direction == "long" and fill_bar["low"] <= sl_price:
            return Trade(
                ticker=ticker, tier=tier, direction=direction,
                entry_price=entry_price, stop_loss=sl_price,
                take_profit=tp_price, gap_size_pct=gap_pct,
                gap_ref_date=gap_ref, risk_pct=risk_pct,
                result="no_fill", notes="same_bar_guard",
                entry_time=fill_bar["timestamp"],
                rr_target=rr_target, variant=variant,
            )
        if direction == "short" and fill_bar["high"] >= sl_price:
            return Trade(
                ticker=ticker, tier=tier, direction=direction,
                entry_price=entry_price, stop_loss=sl_price,
                take_profit=tp_price, gap_size_pct=gap_pct,
                gap_ref_date=gap_ref, risk_pct=risk_pct,
                result="no_fill", notes="same_bar_guard",
                entry_time=fill_bar["timestamp"],
                rr_target=rr_target, variant=variant,
            )

    # Compute actual fill price
    if pessimistic:
        # Adverse slippage on limit fill
        slip = entry_price * SLIPPAGE_PCT / 100
        if direction == "long":
            actual_fill = entry_price + slip
        else:
            actual_fill = entry_price - slip
    else:
        actual_fill = entry_price

    # Recompute TP based on actual fill
    actual_risk = abs(actual_fill - sl_price)
    if actual_risk < 0.01:
        return None
    if direction == "long":
        actual_tp = actual_fill + actual_risk * rr_target
    else:
        actual_tp = actual_fill - actual_risk * rr_target

    # Simulate forward
    exit_price = None
    exit_time = None
    exit_notes = ""

    for j in range(fill_idx + 1, len(rth_bars)):
        bar = rth_bars.iloc[j]
        bh = float(bar["high"])
        bl = float(bar["low"])

        if direction == "long":
            # SL first
            if bl <= sl_price:
                exit_price = sl_price
                exit_time = bar["timestamp"]
                exit_notes = "SL hit"
                break
            if bh >= actual_tp:
                exit_price = actual_tp
                exit_time = bar["timestamp"]
                exit_notes = "TP hit"
                break
        else:
            if bh >= sl_price:
                exit_price = sl_price
                exit_time = bar["timestamp"]
                exit_notes = "SL hit"
                break
            if bl <= actual_tp:
                exit_price = actual_tp
                exit_time = bar["timestamp"]
                exit_notes = "TP hit"
                break

    # EOD exit
    if exit_price is None:
        if len(rth_bars) > 0:
            last = rth_bars.iloc[-1]
            exit_price = float(last["close"])
            exit_time = last["timestamp"]
            exit_notes = "EOD"
        else:
            return None

    # P&L
    if direction == "long":
        move = exit_price - actual_fill
    else:
        move = actual_fill - exit_price

    pnl_pct = 100 * move / actual_fill

    # Deduct costs (parity only)
    if pessimistic:
        spread_cost_pct = SPREAD_COST_BPS / 100  # 5bps = 0.05%
        comm_cost_pct = 100 * COMMISSION_PER_SHARE / actual_fill  # tiny for stocks
        pnl_pct -= spread_cost_pct
        pnl_pct -= comm_cost_pct

    pnl_r = move / actual_risk if actual_risk > 0 else 0.0

    return Trade(
        ticker=ticker, tier=tier, direction=direction,
        entry_price=actual_fill, stop_loss=sl_price,
        take_profit=actual_tp, gap_size_pct=gap_pct,
        gap_ref_date=gap_ref, risk_pct=risk_pct,
        pnl_pct=pnl_pct, pnl_r=pnl_r,
        result="win" if pnl_pct > 0 else "loss",
        notes=exit_notes, entry_time=fill_bar["timestamp"],
        exit_time=exit_time, exit_price=exit_price,
        rr_target=rr_target, variant=variant,
    )


# ── Main ──

def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KEY in .env")
        sys.exit(1)

    all_tickers = []
    ticker_tiers = {}
    for tier, ticks in TICKERS.items():
        for t in ticks:
            all_tickers.append(t)
            ticker_tiers[t] = tier

    rr_targets = [0.5, 1.0, 1.5, 2.0]
    results = {}  # (variant, rr) -> list of trades

    for var in ["legacy", "parity"]:
        for rr in rr_targets:
            results[(var, rr)] = []

    api_calls = 0

    for ticker in all_tickers:
        tier = ticker_tiers[ticker]
        print(f"\n  Processing {ticker} ({tier})...")

        daily_bars = fetch_daily_bars(ticker, START, END)
        if len(daily_bars) < 10:
            print(f"    Skipping {ticker}: only {len(daily_bars)} daily bars")
            continue

        signals = 0
        for i in range(1, len(daily_bars)):
            prev = daily_bars[i - 1]
            curr = daily_bars[i]

            gap = curr.open - prev.close
            gap_pct = 100 * gap / prev.close

            if abs(gap_pct) < MIN_GAP_PCT or abs(gap_pct) > MAX_GAP_PCT:
                continue

            if gap < 0:
                direction = "short"
                fill_level = curr.open + abs(gap) * FILL_PCT
                sl_level = prev.high * (1 + SL_BUFFER_PCT / 100)
            else:
                direction = "long"
                fill_level = curr.open - abs(gap) * FILL_PCT
                sl_level = prev.low * (1 - SL_BUFFER_PCT / 100)

            entry_price = round(fill_level, 2)
            risk = abs(entry_price - sl_level)
            risk_pct = 100 * risk / entry_price

            if risk < 0.01 or risk_pct > MAX_RISK_PCT:
                continue
            if direction == "long" and sl_level >= entry_price:
                continue
            if direction == "short" and sl_level <= entry_price:
                continue

            sl_price = round(sl_level, 2)

            # Fetch 1m bars
            bars_1m = fetch_1m_bars_day(ticker, curr.date)
            api_calls += 1
            if api_calls % 100 == 0:
                tm.sleep(0.1)  # light rate limit

            if bars_1m.empty:
                continue

            # Filter to RTH
            if bars_1m["timestamp"].dt.tz is None:
                from zoneinfo import ZoneInfo
                bars_1m["timestamp"] = bars_1m["timestamp"].dt.tz_localize(ZoneInfo(ET))

            rth = bars_1m[
                (bars_1m["timestamp"].dt.time >= RTH_START) &
                (bars_1m["timestamp"].dt.time <= RTH_END)
            ].reset_index(drop=True)

            if len(rth) < 10:
                continue

            signals += 1

            # Simulate for each R:R and both variants
            for rr in rr_targets:
                for pessimistic in [False, True]:
                    var = "parity" if pessimistic else "legacy"
                    trade = simulate_gap_trade(
                        ticker, tier, direction, entry_price, sl_price,
                        rr, abs(gap_pct), prev.date, rth, pessimistic,
                    )
                    if trade:
                        results[(var, rr)].append(trade)

        print(f"    {ticker}: {len(daily_bars)} days, {signals} gap signals")

    # ── Reporting ──
    print(f"\n{'='*120}")
    print("EQUITY GAP FILL — PESSIMISTIC PARITY COMPARISON")
    print(f"Period: {START} to {END} | Fill: {FILL_PCT:.0%} | SL buffer: {SL_BUFFER_PCT}%")
    print(f"Tickers: {len(all_tickers)} | Tiers: {list(TICKERS.keys())}")
    print(f"{'='*120}")

    print(f"\n{'Variant':<10} {'R:R':>4} {'Filled':>6} {'W':>5} {'L':>5} {'WR':>6} "
          f"{'Tot Ret%':>10} {'PF':>6} {'AvgW%':>7} {'AvgL%':>7} {'NoFill':>6}")
    print("-" * 100)

    summary_rows = []

    for var in ["legacy", "parity"]:
        for rr in rr_targets:
            trades = results[(var, rr)]
            filled = [t for t in trades if t.result != "no_fill"]
            no_fills = len(trades) - len(filled)

            if not filled:
                print(f"  {var:<10} {rr:>4.1f}   0 filled")
                continue

            wins = sum(1 for t in filled if t.result == "win")
            losses = len(filled) - wins
            wr = 100 * wins / len(filled)
            total_ret = sum(t.pnl_pct for t in filled)

            win_pcts = [t.pnl_pct for t in filled if t.result == "win"]
            loss_pcts = [t.pnl_pct for t in filled if t.result == "loss"]
            avg_win = np.mean(win_pcts) if win_pcts else 0
            avg_loss = np.mean(loss_pcts) if loss_pcts else 0
            gross_win = sum(win_pcts)
            gross_loss = abs(sum(loss_pcts))
            pf = gross_win / gross_loss if gross_loss > 0 else 999

            print(f"  {var:<10} {rr:>4.1f} {len(filled):>6} {wins:>5} {losses:>5} {wr:>5.1f}% "
                  f"{total_ret:>+9.2f}% {pf:>6.2f} {avg_win:>+6.2f}% {avg_loss:>+6.2f}% {no_fills:>6}")

            summary_rows.append({
                "variant": var, "rr": rr, "filled": len(filled),
                "wins": wins, "losses": losses, "wr": round(wr, 2),
                "total_return_pct": round(total_ret, 2), "pf": round(pf, 2),
                "avg_win_pct": round(avg_win, 3), "avg_loss_pct": round(avg_loss, 3),
                "no_fills": no_fills,
            })

    # ── Per-Tier Breakdown (parity, 1:1 R:R) ──
    print(f"\n{'='*100}")
    print("PER-TIER BREAKDOWN (Parity, 1:1 R:R)")
    print(f"{'='*100}")

    parity_1r = [t for t in results[("parity", 1.0)] if t.result != "no_fill"]
    for tier_name in TICKERS.keys():
        tier_trades = [t for t in parity_1r if t.tier == tier_name]
        if not tier_trades:
            continue
        wins = sum(1 for t in tier_trades if t.result == "win")
        wr = 100 * wins / len(tier_trades) if tier_trades else 0
        total_ret = sum(t.pnl_pct for t in tier_trades)
        gross_w = sum(t.pnl_pct for t in tier_trades if t.result == "win")
        gross_l = abs(sum(t.pnl_pct for t in tier_trades if t.result == "loss"))
        pf = gross_w / gross_l if gross_l > 0 else 999
        print(f"  {tier_name:<12}: {len(tier_trades):>4} trades | WR={wr:>5.1f}% | "
              f"Ret={total_ret:>+8.2f}% | PF={pf:.2f}")

    # ── Per-Ticker Breakdown (parity, 1:1 R:R) ──
    print(f"\n{'='*100}")
    print("PER-TICKER BREAKDOWN (Parity, 1:1 R:R)")
    print(f"{'='*100}")
    print(f"  {'Ticker':<8} {'Tier':<12} {'Trades':>6} {'W':>4} {'L':>4} {'WR':>6} {'Ret%':>9} {'PF':>6}")

    ticker_stats = []
    for ticker in all_tickers:
        tt = [t for t in parity_1r if t.ticker == ticker]
        if not tt:
            continue
        w = sum(1 for t in tt if t.result == "win")
        l = len(tt) - w
        wr = 100 * w / len(tt)
        ret = sum(t.pnl_pct for t in tt)
        gw = sum(t.pnl_pct for t in tt if t.result == "win")
        gl = abs(sum(t.pnl_pct for t in tt if t.result == "loss"))
        pf = gw / gl if gl > 0 else 999
        print(f"  {ticker:<8} {ticker_tiers[ticker]:<12} {len(tt):>6} {w:>4} {l:>4} "
              f"{wr:>5.1f}% {ret:>+8.2f}% {pf:>6.2f}")
        ticker_stats.append({"ticker": ticker, "tier": ticker_tiers[ticker],
                             "trades": len(tt), "wr": wr, "ret_pct": ret, "pf": pf})

    # ── Direction Breakdown ──
    print(f"\n{'='*100}")
    print("DIRECTION BREAKDOWN (Parity, 1:1 R:R)")
    print(f"{'='*100}")
    for d in ["long", "short"]:
        dt = [t for t in parity_1r if t.direction == d]
        if not dt:
            continue
        w = sum(1 for t in dt if t.result == "win")
        wr = 100 * w / len(dt)
        ret = sum(t.pnl_pct for t in dt)
        print(f"  {d.upper()}: {len(dt)} trades | WR={wr:.1f}% | Ret={ret:+.2f}%")

    # ── Save outputs ──
    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

    # Save all parity 1:1 trades
    trade_rows = []
    for t in parity_1r:
        trade_rows.append({
            "ticker": t.ticker, "tier": t.tier, "direction": t.direction,
            "gap_pct": t.gap_size_pct, "entry_price": t.entry_price,
            "stop_loss": t.stop_loss, "take_profit": t.take_profit,
            "exit_price": t.exit_price, "pnl_pct": t.pnl_pct,
            "pnl_r": t.pnl_r, "result": t.result, "notes": t.notes,
            "entry_time": t.entry_time, "exit_time": t.exit_time,
            "gap_ref_date": t.gap_ref_date, "risk_pct": t.risk_pct,
        })
    pd.DataFrame(trade_rows).to_csv(os.path.join(OUT_DIR, "trades_parity_1r.csv"), index=False)

    # Equity curve chart — parity across R:R targets
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    colors = ["#4FC3F7", "#FF7043", "#66BB6A", "#AB47BC"]

    for idx, rr in enumerate(rr_targets):
        ax = axes[idx // 2][idx % 2]
        for var, color, ls in [("legacy", "#4FC3F7", "-"), ("parity", "#FF7043", "-")]:
            filled = [t for t in results[(var, rr)] if t.result != "no_fill"]
            if not filled:
                continue
            cum = np.cumsum([t.pnl_pct for t in filled])
            ax.plot(range(len(cum)), cum, color=color, linewidth=1.2, label=var, linestyle=ls)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_title(f"R:R = {rr:.1f}:1")
        ax.set_ylabel("Cumulative Return (%)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"Equity Gap Fill — Legacy vs Parity | {len(all_tickers)} tickers | {START} to {END}",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "equity_gapfill_pessimistic.png"), dpi=180)
    plt.close(fig)

    print(f"\n  All outputs: {OUT_DIR}/")


if __name__ == "__main__":
    main()
