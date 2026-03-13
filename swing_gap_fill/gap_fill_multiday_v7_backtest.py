"""
Multi-Day Gap Tracking V7+TSL Backtest
=======================================
Instead of only trading today's overnight gap, maintain a rolling list of
unfilled gaps from the past N days. On each trading day, scan all pending
gaps and enter if price reaches the 85% fill level.

This tests whether stale gaps still have fill-reversion edge with V7 TSL.

Variants:
  A: today-only (baseline — same as existing V7)
  B: gaps up to 1 day old
  C: gaps up to 2 days old
  D: gaps up to 3 days old
  E: gaps up to 5 days old

Run:  python3 swing_gap_fill/gap_fill_multiday_v7_backtest.py
"""

from __future__ import annotations

import os
import sys
import time as tm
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
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs_multiday")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ET = "US/Eastern"
RTH_START = time(9, 30)
RTH_END = time(16, 0)

START = "2024-01-01"
END = "2026-02-20"

TICKERS = ["QQQ", "SPY", "SOXL", "XLE", "ARKK", "IWM"]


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
class PendingGap:
    """An unfilled gap waiting for price to reach its fill level."""
    gap_date: str           # the day the gap occurred
    prev_date: str          # the day before (for H/L reference)
    direction: str          # "long" or "short"
    gap_pct: float
    prev_close: float
    today_open: float
    prev_high: float
    prev_low: float
    entry_price: float      # 85% fill level
    stop_loss: float        # prior day H/L
    take_profit: float      # 2:1 R:R
    risk: float             # |entry - SL|
    age_days: int = 0       # how many trading days since gap formed
    filled: bool = False
    expired: bool = False


@dataclass
class Trade:
    ticker: str
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_time: Optional[datetime] = None
    gap_size_pct: float = 0.0
    gap_age_days: int = 0
    gap_date: str = ""
    fill_date: str = ""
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


# ── V7 Trade Simulation ──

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
        if i >= 390:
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

        else:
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


# ── Multi-Day Gap Backtest ──

def run_multiday(ticker: str, daily_bars: list[DailyBar],
                 max_gap_age: int, variant_name: str) -> list[Trade]:
    """
    Run V7+TSL with multi-day gap tracking.

    max_gap_age=0: today-only (baseline)
    max_gap_age=1: gaps from today + yesterday
    max_gap_age=N: gaps from today + past N days
    """
    trades = []
    pending_gaps: list[PendingGap] = []

    for i in range(1, len(daily_bars)):
        prev = daily_bars[i - 1]
        curr = daily_bars[i]

        # Age all pending gaps by 1 day
        for g in pending_gaps:
            g.age_days += 1

        # Expire old gaps
        pending_gaps = [g for g in pending_gaps if g.age_days <= max_gap_age and not g.filled]

        # Check for today's new gap
        gap = curr.open - prev.close
        gap_pct = 100 * gap / prev.close

        if 0.3 <= abs(gap_pct) <= 5.0:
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

            valid = True
            if risk < 0.01 or risk_pct > 3.0:
                valid = False
            if direction == "long" and sl_level >= entry_price:
                valid = False
            if direction == "short" and sl_level <= entry_price:
                valid = False

            if valid:
                if direction == "long":
                    tp_level = entry_price + risk * 2.0
                else:
                    tp_level = entry_price - risk * 2.0

                new_gap = PendingGap(
                    gap_date=curr.date,
                    prev_date=prev.date,
                    direction=direction,
                    gap_pct=gap_pct,
                    prev_close=prev.close,
                    today_open=curr.open,
                    prev_high=prev.high,
                    prev_low=prev.low,
                    entry_price=entry_price,
                    stop_loss=round(sl_level, 4),
                    take_profit=round(tp_level, 4),
                    risk=risk,
                    age_days=0,
                )
                pending_gaps.append(new_gap)

        # Now check all pending gaps against today's price action
        active_gaps = [g for g in pending_gaps if not g.filled and not g.expired]
        if not active_gaps:
            continue

        # Fetch 1m bars for today
        bars_1m = fetch_1m_bars_day(ticker, curr.date)
        if bars_1m.empty:
            continue

        if bars_1m["timestamp"].dt.tz is None:
            bars_1m["timestamp"] = bars_1m["timestamp"].dt.tz_localize(ET)
        rth = bars_1m[
            (bars_1m["timestamp"].dt.time >= RTH_START) &
            (bars_1m["timestamp"].dt.time <= RTH_END)
        ].reset_index(drop=True)

        if len(rth) < 10:
            continue

        # Try to fill each pending gap (first come first served — only 1 trade per day)
        # Sort by age (newest first — same-day gaps get priority)
        active_gaps.sort(key=lambda g: g.age_days)

        filled_today = False
        for gap in active_gaps:
            if filled_today:
                break

            # Check if today's price invalidated this gap's SL
            # (e.g., if price already blew past the SL level on open)
            day_open = float(rth.iloc[0]["open"])
            if gap.direction == "long" and day_open <= gap.stop_loss:
                gap.expired = True
                continue
            if gap.direction == "short" and day_open >= gap.stop_loss:
                gap.expired = True
                continue

            # Scan for fill
            fill_idx = None
            for j in range(len(rth)):
                bar = rth.iloc[j]
                if gap.direction == "short" and bar["high"] >= gap.entry_price:
                    if bar["high"] >= gap.stop_loss and bar["open"] >= gap.stop_loss:
                        gap.expired = True
                        break
                    fill_idx = j
                    break
                if gap.direction == "long" and bar["low"] <= gap.entry_price:
                    if bar["low"] <= gap.stop_loss and bar["open"] <= gap.stop_loss:
                        gap.expired = True
                        break
                    fill_idx = j
                    break

            if fill_idx is None:
                continue

            # Build trade
            trade = Trade(
                ticker=ticker,
                direction=gap.direction,
                entry_price=gap.entry_price,
                stop_loss=gap.stop_loss,
                take_profit=gap.take_profit,
                entry_time=rth.iloc[fill_idx]["timestamp"],
                gap_size_pct=gap.gap_pct,
                gap_age_days=gap.age_days,
                gap_date=gap.gap_date,
                fill_date=curr.date,
                variant=variant_name,
                risk_pct=100 * gap.risk / gap.entry_price,
            )

            post_fill = rth.iloc[fill_idx + 1:].reset_index(drop=True)
            if len(post_fill) == 0:
                trade.exit_price = gap.entry_price
                trade.exit_time = trade.entry_time
                trade.pnl_pct = 0.0
                trade.pnl_r = 0.0
                trade.result = "loss"
                trade.notes = "EOD fill"
            else:
                trade = simulate_trade_1m(trade, post_fill)

            trades.append(trade)
            gap.filled = True
            filled_today = True

    return trades


# ── Reporting ──

def summarize(name: str, trades: list[Trade]) -> dict:
    if not trades:
        return {"name": name, "trades": 0}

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

    hold_mins = [t.hold_minutes for t in trades if t.hold_minutes > 0]
    avg_hold = np.mean(hold_mins) if hold_mins else 0
    tsl_be = sum(1 for t in trades if "TSL-BE" in (t.notes or ""))

    # Age breakdown
    age_0 = [t for t in trades if t.gap_age_days == 0]
    age_1 = [t for t in trades if t.gap_age_days == 1]
    age_2p = [t for t in trades if t.gap_age_days >= 2]

    return {
        "name": name,
        "trades": len(trades),
        "wins": wins,
        "wr": wr,
        "cum_r": cum_r,
        "pf": pf,
        "max_dd_r": max_dd,
        "avg_hold_min": avg_hold,
        "tsl_be_exits": tsl_be,
        "age0_trades": len(age_0),
        "age0_r": sum(t.pnl_r for t in age_0),
        "age1_trades": len(age_1),
        "age1_r": sum(t.pnl_r for t in age_1),
        "age2p_trades": len(age_2p),
        "age2p_r": sum(t.pnl_r for t in age_2p),
    }


def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KY or POLYGON_API_KEY in .env")
        sys.exit(1)

    variants = [
        (0, "today_only"),
        (1, "age_1d"),
        (2, "age_2d"),
        (3, "age_3d"),
        (5, "age_5d"),
    ]

    print("=" * 80)
    print("  MULTI-DAY GAP TRACKING V7+TSL BACKTEST")
    print("=" * 80)
    print(f"  Period: {START} to {END}")
    print(f"  Tickers: {', '.join(TICKERS)}")
    print(f"  Variants: {', '.join(v[1] for v in variants)}")
    print()

    all_results: dict[str, list[Trade]] = {v[1]: [] for v in variants}
    all_summaries: dict[str, list[dict]] = {v[1]: [] for v in variants}

    for ticker in TICKERS:
        print(f"\n{'─' * 70}")
        print(f"  {ticker}")
        print(f"{'─' * 70}")

        daily = fetch_daily_bars(ticker, START, END)
        if len(daily) < 50:
            print(f"  Only {len(daily)} bars, skipping")
            continue
        print(f"  {len(daily)} daily bars")

        # Pre-cache ALL 1m bar files for this ticker
        all_dates = set()
        for i in range(1, len(daily)):
            # Any day could have a fill from a prior gap, so cache all trading days
            all_dates.add(daily[i].date)

        cached = 0
        total = len(all_dates)
        for sd in sorted(all_dates):
            cache_path = os.path.join(CACHE_DIR, f"{ticker}_1m_{sd}.parquet")
            if not os.path.exists(cache_path):
                fetch_1m_bars_day(ticker, sd)
                cached += 1
                if cached % 50 == 0:
                    tm.sleep(0.1)
                    sys.stdout.write(f"\r  Pre-caching: {cached}/{total}...")
                    sys.stdout.flush()
        if cached > 0:
            print(f"\r  Pre-cached {cached} new 1m bar files     ")

        for max_age, vname in variants:
            trades = run_multiday(ticker, daily, max_age, vname)
            all_results[vname].extend(trades)

            s = summarize(f"{ticker}_{vname}", trades)
            s["ticker"] = ticker
            all_summaries[vname].append(s)

            age_detail = ""
            if max_age > 0:
                age_detail = (f" | age0:{s['age0_trades']}t({s['age0_r']:+.1f}R) "
                              f"age1:{s['age1_trades']}t({s['age1_r']:+.1f}R) "
                              f"age2+:{s['age2p_trades']}t({s['age2p_r']:+.1f}R)")

            cum_r = s.get("cum_r", 0)
            pf_val = s.get("pf", 0)
            wr_val = s.get("wr", 0)
            n = s.get("trades", 0)
            dd = s.get("max_dd_r", 0)
            print(f"  {vname:12s}: {n:4d}t | {wr_val:5.1f}%WR | {cum_r:+7.1f}R | "
                  f"PF:{pf_val:5.2f} | DD:{dd:4.1f}R{age_detail}")

    # ── Aggregate ──
    print(f"\n\n{'=' * 80}")
    print("  AGGREGATE RESULTS (all tickers combined)")
    print(f"{'=' * 80}\n")

    header = (f"  {'Variant':15s} {'Trades':>7s} {'WR':>7s} {'CumR':>8s} {'PF':>7s} "
              f"{'DD':>6s} {'Age0':>12s} {'Age1':>12s} {'Age2+':>12s}")
    print(header)
    print(f"  {'─' * (len(header) - 2)}")

    agg_summaries = []
    for max_age, vname in variants:
        trades = all_results[vname]
        s = summarize(vname, trades)
        agg_summaries.append(s)

        age0_str = f"{s['age0_trades']}t/{s['age0_r']:+.1f}R"
        age1_str = f"{s['age1_trades']}t/{s['age1_r']:+.1f}R"
        age2p_str = f"{s['age2p_trades']}t/{s['age2p_r']:+.1f}R"

        print(f"  {vname:15s} {s['trades']:7d} {s['wr']:6.1f}% {s['cum_r']:+7.1f}R "
              f"{s['pf']:7.2f} {s['max_dd_r']:5.1f}R {age0_str:>12s} {age1_str:>12s} {age2p_str:>12s}")

    # ── Per-age breakdown for best multi-day variant ──
    print(f"\n\n{'=' * 80}")
    print("  GAP AGE BREAKDOWN (age_3d variant)")
    print(f"{'=' * 80}\n")

    age3_trades = all_results.get("age_3d", [])
    if age3_trades:
        for age in range(4):
            aged = [t for t in age3_trades if t.gap_age_days == age]
            if not aged:
                continue
            wins = sum(1 for t in aged if t.result == "win")
            cum_r = sum(t.pnl_r for t in aged)
            wr = 100 * wins / len(aged) if aged else 0
            win_r = sum(t.pnl_r for t in aged if t.result == "win")
            loss_r = abs(sum(t.pnl_r for t in aged if t.result == "loss"))
            pf = win_r / loss_r if loss_r > 0 else 999
            tsl_be = sum(1 for t in aged if "TSL-BE" in (t.notes or ""))
            print(f"  Age {age}d: {len(aged):4d} trades | {wr:5.1f}%WR | {cum_r:+7.1f}R | "
                  f"PF:{pf:5.2f} | TSL-BE:{tsl_be}")

    # ── Save ──
    all_trade_rows = []
    for vname, trades in all_results.items():
        for t in trades:
            all_trade_rows.append({
                "variant": t.variant, "ticker": t.ticker,
                "direction": t.direction, "gap_date": t.gap_date,
                "fill_date": t.fill_date, "gap_age_days": t.gap_age_days,
                "gap_pct": t.gap_size_pct, "entry": t.entry_price,
                "sl": t.stop_loss, "tp": t.take_profit,
                "exit": t.exit_price, "pnl_r": t.pnl_r,
                "result": t.result, "notes": t.notes,
                "hold_min": t.hold_minutes, "tsl": t.tsl_triggered,
            })
    if all_trade_rows:
        df = pd.DataFrame(all_trade_rows)
        df.to_csv(os.path.join(OUT_DIR, "multiday_all_trades.csv"), index=False)

    # ── Plot ──
    if agg_summaries:
        fig, axes = plt.subplots(1, 3, figsize=(16, 6))

        names = [s["name"] for s in agg_summaries if s.get("trades", 0) > 0]
        cum_r = [s["cum_r"] for s in agg_summaries if s.get("trades", 0) > 0]
        trade_counts = [s["trades"] for s in agg_summaries if s.get("trades", 0) > 0]
        pfs = [s["pf"] for s in agg_summaries if s.get("trades", 0) > 0]

        colors = ["#3fb950" if r > 0 else "#f85149" for r in cum_r]

        ax = axes[0]
        ax.bar(names, cum_r, color=colors)
        ax.axhline(0, color="#8b949e", linewidth=0.8)
        ax.set_ylabel("Cumulative R")
        ax.set_title("Total P&L by Gap Age Window")
        ax.grid(True, alpha=0.2, axis="y")

        ax = axes[1]
        ax.bar(names, trade_counts, color="#58a6ff")
        ax.set_ylabel("Trade Count")
        ax.set_title("Trade Frequency")
        ax.grid(True, alpha=0.2, axis="y")

        ax = axes[2]
        ax.bar(names, pfs, color="#d29922")
        ax.axhline(1, color="#f85149", linewidth=1, linestyle="--")
        ax.set_ylabel("Profit Factor")
        ax.set_title("Profit Factor")
        ax.grid(True, alpha=0.2, axis="y")

        fig.suptitle("Multi-Day Gap Tracking — V7+TSL", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "multiday_comparison.png"), dpi=180)
        plt.close(fig)

        # Equity curves
        fig, ax = plt.subplots(figsize=(14, 6))
        for vname in [v[1] for v in variants]:
            trades = sorted(all_results[vname], key=lambda t: t.entry_time or datetime.min)
            if not trades:
                continue
            eq = np.cumsum([t.pnl_r for t in trades])
            times = list(range(len(eq)))
            ax.plot(times, eq, label=f"{vname} ({len(trades)}t)", linewidth=1.5)

        ax.axhline(0, color="#8b949e", linewidth=0.8)
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Equity (R)")
        ax.set_title("Multi-Day Gap Tracking — Equity Curves")
        ax.legend()
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "multiday_equity_curves.png"), dpi=180)
        plt.close(fig)

        print(f"\n  Saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
