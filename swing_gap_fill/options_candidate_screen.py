"""
Options Candidate Screen — V7+TSL on Low-Premium, Options-Liquid ETFs
=====================================================================
Tests which ETFs have enough gap frequency + V7 edge for options trading.
Key criteria: price <$120 (cheap premiums), liquid options, frequent gaps.

Reuses all infrastructure from gap_fill_v7_tsl_backtest.py.

Run:  python3 swing_gap_fill/options_candidate_screen.py
"""

from __future__ import annotations

import os
import sys
import time as tm
from dataclasses import dataclass
from datetime import datetime, timezone, time
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# Load from project root .env
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

POLYGON_API_KEY = os.getenv("POLYGON_API_KY") or os.getenv("POLYGON_API_KEY")
BASE_URL = "https://api.polygon.io"

CACHE_DIR = os.path.join(os.path.dirname(__file__), "bar_cache")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs_options_screen")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ET = "US/Eastern"
RTH_START = time(9, 30)
RTH_END = time(16, 0)

START = "2024-01-01"
END = "2026-02-20"

# ── Candidates: low-premium, options-liquid ETFs ──
# Goal: find ones that gap enough for V7+TSL AND have cheap enough ATM options
CANDIDATES = {
    # Bond ETFs (low vol, tight spreads)
    "bond_etf": ["TLT", "HYG", "LQD", "TBT"],
    # Leveraged index (cheap premium, high gap frequency)
    "leveraged": ["TQQQ", "SQQQ", "UPRO", "SPXS", "SOXL", "SOXS"],
    # Sector ETFs (moderate price, liquid options)
    "sector_etf": ["XLF", "XLE", "XLK", "XBI", "GDX", "ARKK"],
    # Commodity/Other (cheap, gaps often)
    "commodity": ["GLD", "SLV", "USO", "UNG"],
    # Already proven winners from V7 backtest (reference)
    "reference": ["QQQ", "SPY", "IWM"],
}


# ── Reuse data fetching from v7 backtest ──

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


# ── Sim: V7+TSL only (the one config we care about) ──

def simulate_trade_1m(trade: Trade, bars_1m: pd.DataFrame) -> Trade:
    """Simulate V7: 2:1 R:R + immediate TSL to BE."""
    risk = abs(trade.entry_price - trade.stop_loss)
    if risk <= 0:
        trade.result = "skip"
        return trade

    current_sl = trade.stop_loss
    mae = 0.0
    mfe = 0.0

    for i in range(len(bars_1m)):
        bar = bars_1m.iloc[i]
        if i >= 390:  # max 1 full day
            trade.exit_price = bar["close"]
            trade.exit_time = bar["timestamp"]
            trade.notes = "max hold"
            break

        bh = float(bar["high"])
        bl = float(bar["low"])

        if trade.direction == "long":
            bar_mfe = bh - trade.entry_price
            bar_mae = trade.entry_price - bl
            mfe = max(mfe, bar_mfe)
            mae = max(mae, bar_mae)

            if bl <= current_sl:
                trade.exit_price = current_sl
                trade.exit_time = bar["timestamp"]
                trade.notes = "TSL-BE hit" if trade.tsl_triggered else "SL hit"
                break
            if bh >= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar["timestamp"]
                trade.notes = "TP hit"
                break
            if not trade.tsl_triggered and bh > trade.entry_price:
                current_sl = max(current_sl, trade.entry_price)
                trade.tsl_triggered = True

        else:  # short
            bar_mfe = trade.entry_price - bl
            bar_mae = bh - trade.entry_price
            mfe = max(mfe, bar_mfe)
            mae = max(mae, bar_mae)

            if bh >= current_sl:
                trade.exit_price = current_sl
                trade.exit_time = bar["timestamp"]
                trade.notes = "TSL-BE hit" if trade.tsl_triggered else "SL hit"
                break
            if bl <= trade.take_profit:
                trade.exit_price = trade.take_profit
                trade.exit_time = bar["timestamp"]
                trade.notes = "TP hit"
                break
            if not trade.tsl_triggered and bl < trade.entry_price:
                current_sl = min(current_sl, trade.entry_price)
                trade.tsl_triggered = True

    if trade.exit_price is None:
        if len(bars_1m) > 0:
            trade.exit_price = float(bars_1m.iloc[-1]["close"])
            trade.exit_time = bars_1m.iloc[-1]["timestamp"]
            trade.notes = "EOD close"
        else:
            trade.exit_price = trade.entry_price
            trade.notes = "no bars"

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


def run_ticker(ticker: str, daily_bars: list[DailyBar]) -> list[Trade]:
    """Run V7+TSL on one ticker."""
    trades = []
    api_calls = 0

    for i in range(1, len(daily_bars)):
        prev = daily_bars[i - 1]
        curr = daily_bars[i]

        gap = curr.open - prev.close
        gap_pct = 100 * gap / prev.close

        if abs(gap_pct) < 0.3 or abs(gap_pct) > 5.0:
            continue

        if gap < 0:
            direction = "short"
            fill_level = curr.open + abs(gap) * 0.85
            sl_level = prev.high
        else:
            direction = "long"
            fill_level = curr.open - abs(gap) * 0.85
            sl_level = prev.low

        entry_price = round(fill_level, 2)
        risk = abs(entry_price - sl_level)
        risk_pct = 100 * risk / entry_price

        if risk < 0.01 or risk_pct > 3.0:
            continue
        if direction == "long" and sl_level >= entry_price:
            continue
        if direction == "short" and sl_level <= entry_price:
            continue

        if direction == "long":
            tp_level = entry_price + risk * 2.0
        else:
            tp_level = entry_price - risk * 2.0

        bars_1m = fetch_1m_bars_day(ticker, curr.date)
        api_calls += 1
        if bars_1m.empty:
            continue
        if api_calls % 50 == 0:
            tm.sleep(0.1)

        if bars_1m["timestamp"].dt.tz is None:
            bars_1m["timestamp"] = bars_1m["timestamp"].dt.tz_localize(ET)
        rth = bars_1m[
            (bars_1m["timestamp"].dt.time >= RTH_START) &
            (bars_1m["timestamp"].dt.time <= RTH_END)
        ].reset_index(drop=True)

        if len(rth) < 10:
            continue

        fill_idx = None
        for j in range(len(rth)):
            bar = rth.iloc[j]
            if direction == "short" and bar["high"] >= entry_price:
                if bar["high"] >= sl_level and bar["open"] >= sl_level:
                    break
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
            variant="V7_2R_TSL",
            risk_pct=risk_pct,
        )

        post_fill = rth.iloc[fill_idx + 1:].reset_index(drop=True)
        if len(post_fill) == 0:
            trade.exit_price = entry_price
            trade.exit_time = trade.entry_time
            trade.pnl_pct = 0.0
            trade.pnl_r = 0.0
            trade.result = "loss"
            trade.notes = "EOD fill"
        else:
            trade = simulate_trade_1m(trade, post_fill)

        trades.append(trade)

    return trades


def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KY or POLYGON_API_KEY in .env")
        sys.exit(1)

    print("=" * 75)
    print("  OPTIONS CANDIDATE SCREEN — V7+TSL on Low-Premium ETFs")
    print("=" * 75)
    print(f"  Period: {START} to {END}")
    print(f"  Config: 85% fill, 2:1 R:R, TSL to BE")
    print()

    all_results = []
    total_tickers = sum(len(t) for t in CANDIDATES.values())
    processed = 0

    for group, tickers in CANDIDATES.items():
        print(f"\n{'─' * 70}")
        print(f"  {group.upper()} ({len(tickers)} tickers)")
        print(f"{'─' * 70}")

        for ticker in tickers:
            processed += 1
            sys.stdout.write(f"\r  [{processed}/{total_tickers}] {ticker:6s} ({group}) — fetching daily bars...")
            sys.stdout.flush()

            daily = fetch_daily_bars(ticker, START, END)
            if len(daily) < 50:
                print(f"\r  [{processed}/{total_tickers}] {ticker:6s} ({group}) — only {len(daily)} bars, SKIPPED")
                continue

            avg_price = np.mean([b.close for b in daily[-60:]])  # recent avg price

            # Count gap days
            gap_days = 0
            for i in range(1, len(daily)):
                gp = 100 * (daily[i].open - daily[i-1].close) / daily[i-1].close
                if abs(gp) >= 0.3:
                    gap_days += 1
            gap_freq = 100 * gap_days / (len(daily) - 1) if len(daily) > 1 else 0

            # Pre-cache signal days
            signal_dates = set()
            for i in range(1, len(daily)):
                gp = 100 * (daily[i].open - daily[i-1].close) / daily[i-1].close
                if abs(gp) >= 0.3:
                    signal_dates.add(daily[i].date)

            cached = 0
            for sd in sorted(signal_dates):
                cache_path = os.path.join(CACHE_DIR, f"{ticker}_1m_{sd}.parquet")
                if not os.path.exists(cache_path):
                    fetch_1m_bars_day(ticker, sd)
                    cached += 1
                    if cached % 50 == 0:
                        tm.sleep(0.1)

            sys.stdout.write(f"\r  [{processed}/{total_tickers}] {ticker:6s} ({group}) — running V7+TSL...          ")
            sys.stdout.flush()

            trades = run_ticker(ticker, daily)

            if not trades:
                print(f"\r  [{processed}/{total_tickers}] {ticker:6s} ({group}) — 0 trades (${avg_price:.0f}, {gap_freq:.0f}% gap days)")
                all_results.append({
                    "ticker": ticker, "group": group, "avg_price": avg_price,
                    "gap_days": gap_days, "gap_freq_pct": gap_freq,
                    "trades": 0, "wins": 0, "wr": 0, "cum_r": 0, "pf": 0,
                    "max_dd_r": 0, "avg_hold_min": 0, "tsl_be_exits": 0,
                    "avg_risk_dollars": 0, "avg_tp_dollars": 0,
                })
                continue

            wins = sum(1 for t in trades if t.result == "win")
            wr = 100 * wins / len(trades)
            cum_r = sum(t.pnl_r for t in trades)
            win_r = [t.pnl_r for t in trades if t.result == "win"]
            loss_r = [t.pnl_r for t in trades if t.result == "loss"]
            gross_win = sum(win_r)
            gross_loss = abs(sum(loss_r))
            pf = gross_win / gross_loss if gross_loss > 0 else 999

            eq = 0.0
            peak = 0.0
            max_dd = 0.0
            for t in trades:
                eq += t.pnl_r
                peak = max(peak, eq)
                max_dd = max(max_dd, peak - eq)

            avg_hold = np.mean([t.hold_minutes for t in trades if t.hold_minutes > 0])
            tsl_be = sum(1 for t in trades if "TSL-BE" in (t.notes or ""))

            # Dollar risk/reward per trade (for options feasibility)
            avg_risk_dollars = np.mean([abs(t.entry_price - t.stop_loss) for t in trades])
            avg_tp_dollars = np.mean([abs(t.take_profit - t.entry_price) for t in trades])

            result = {
                "ticker": ticker, "group": group, "avg_price": avg_price,
                "gap_days": gap_days, "gap_freq_pct": gap_freq,
                "trades": len(trades), "wins": wins, "wr": wr,
                "cum_r": cum_r, "pf": pf, "max_dd_r": max_dd,
                "avg_hold_min": avg_hold, "tsl_be_exits": tsl_be,
                "avg_risk_dollars": avg_risk_dollars,
                "avg_tp_dollars": avg_tp_dollars,
            }
            all_results.append(result)

            tag = "***" if pf > 1.5 and cum_r > 5 else "   "
            print(f"\r  [{processed}/{total_tickers}] {ticker:6s} ({group}) | "
                  f"${avg_price:6.0f} | {gap_days:3d} gap days ({gap_freq:4.1f}%) | "
                  f"{len(trades):3d}t {wr:5.1f}%WR | {cum_r:+7.1f}R PF:{pf:5.2f} DD:{max_dd:4.1f}R | "
                  f"risk ${avg_risk_dollars:.2f} TP ${avg_tp_dollars:.2f} | "
                  f"hold {avg_hold:4.0f}min {tag}")

    # ── Summary Table ──
    print(f"\n\n{'=' * 90}")
    print("  OPTIONS CANDIDATE RANKING (sorted by Profit Factor)")
    print(f"{'=' * 90}")

    # Filter to those with trades
    with_trades = [r for r in all_results if r["trades"] > 0]
    with_trades.sort(key=lambda x: x["pf"], reverse=True)

    header = (f"  {'Ticker':7s} {'Group':12s} {'Price':>7s} {'Gaps%':>6s} {'Trades':>7s} "
              f"{'WR':>6s} {'CumR':>8s} {'PF':>7s} {'DD':>6s} {'AvgHold':>8s} "
              f"{'Risk$':>7s} {'TP$':>7s} {'OptOK':>6s}")
    print(header)
    print(f"  {'─' * (len(header) - 2)}")

    for r in with_trades:
        # Options feasibility: need TP$ > $1.50 for spreads + theta to be manageable
        # and price < $150 for affordable premiums
        options_ok = "YES" if r["avg_tp_dollars"] > 1.50 and r["avg_price"] < 150 and r["pf"] > 1.0 else "no"
        if r["pf"] > 1.5 and r["cum_r"] > 5:
            options_ok = "BEST" if options_ok == "YES" else options_ok

        print(f"  {r['ticker']:7s} {r['group']:12s} ${r['avg_price']:6.0f} {r['gap_freq_pct']:5.1f}% "
              f"{r['trades']:7d} {r['wr']:5.1f}% {r['cum_r']:+7.1f}R {r['pf']:7.2f} "
              f"{r['max_dd_r']:5.1f}R {r['avg_hold_min']:7.0f}m "
              f"${r['avg_risk_dollars']:6.2f} ${r['avg_tp_dollars']:6.2f} {options_ok:>6s}")

    # ── No-trade tickers ──
    no_trades = [r for r in all_results if r["trades"] == 0]
    if no_trades:
        print(f"\n  No trades: {', '.join(r['ticker'] for r in no_trades)}")

    # ── Save CSV ──
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(OUT_DIR, "options_candidate_screen.csv"), index=False)
    print(f"\n  Saved to {OUT_DIR}/options_candidate_screen.csv")

    # ── Plot top candidates ──
    if with_trades:
        fig, axes = plt.subplots(1, 3, figsize=(18, 7))

        tickers_sorted = [r["ticker"] for r in with_trades[:20]]
        cum_r = [r["cum_r"] for r in with_trades[:20]]
        pfs = [r["pf"] for r in with_trades[:20]]
        tp_dollars = [r["avg_tp_dollars"] for r in with_trades[:20]]

        colors = ["#3fb950" if r > 0 else "#f85149" for r in cum_r]

        ax = axes[0]
        ax.barh(tickers_sorted, cum_r, color=colors, height=0.6)
        ax.axvline(0, color="#8b949e", linewidth=0.8)
        ax.set_xlabel("Cumulative R")
        ax.set_title("V7+TSL Cumulative R")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.2, axis="x")

        ax = axes[1]
        ax.barh(tickers_sorted, pfs, color="#d29922", height=0.6)
        ax.axvline(1, color="#f85149", linewidth=1, linestyle="--")
        ax.set_xlabel("Profit Factor")
        ax.set_title("V7+TSL Profit Factor")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.2, axis="x")

        ax = axes[2]
        ax.barh(tickers_sorted, tp_dollars, color="#58a6ff", height=0.6)
        ax.axvline(1.50, color="#f85149", linewidth=1, linestyle="--", label="$1.50 min for options")
        ax.set_xlabel("Avg TP Move ($)")
        ax.set_title("Avg Dollar Move to TP (2R)")
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2, axis="x")

        fig.suptitle("Options Candidate Screen — V7+TSL Gap Fill", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "options_candidate_screen.png"), dpi=180)
        plt.close(fig)
        print(f"  Saved chart to {OUT_DIR}/options_candidate_screen.png")


if __name__ == "__main__":
    main()
