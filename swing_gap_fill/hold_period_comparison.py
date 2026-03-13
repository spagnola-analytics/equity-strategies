"""
Hold Period Comparison — V7+TSL Gap Fill Strategy
==================================================
Compares max_hold_bars = 390 (1 day), 780 (2 days), 1170 (3 days).

Multi-day holds require concatenating 1m RTH bars from subsequent trading days.
Uses fill_pct=0.60 (new optimal) for all variants.
"""

from __future__ import annotations

import os
import sys
import time as tm
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, time as dt_time
from typing import Optional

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
RTH_START = dt_time(9, 30)
RTH_END = dt_time(16, 0)

TICKERS = {
    "index_etf": ["QQQ", "SPY", "IWM", "TQQQ"],
    "mega": ["AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "GOOGL"],
    "large": ["AMD", "NFLX", "CRM", "COST"],
    "mid": ["SNAP", "ROKU", "SQ", "HOOD", "COIN"],
    "small": ["SOFI", "PLTR", "RIVN", "IONQ", "BB"],
}

START = "2024-01-01"
END = "2026-02-20"


# ── Data Classes ──

@dataclass
class VariantConfig:
    name: str
    fill_pct: float = 0.60
    rr_target: float = 2.0
    min_gap_pct: float = 0.3
    max_gap_pct: float = 5.0
    tsl_enabled: bool = True
    tsl_buffer_pct: float = 0.0
    max_risk_pct: float = 3.0
    sl_buffer_pct: float = 0.0
    max_hold_bars: int = 390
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


def get_trading_dates(daily_bars: list[DailyBar]) -> list[str]:
    """Extract sorted trading dates from daily bars."""
    return [b.date for b in daily_bars]


def fetch_multiday_rth_bars(ticker: str, signal_date: str,
                            trading_dates: list[str], num_days: int) -> pd.DataFrame:
    """
    Fetch and concatenate RTH 1m bars for `num_days` trading days
    starting from signal_date.
    """
    try:
        start_idx = trading_dates.index(signal_date)
    except ValueError:
        return pd.DataFrame()

    all_rth = []
    api_fetches = 0
    for d in range(num_days):
        idx = start_idx + d
        if idx >= len(trading_dates):
            break
        td = trading_dates[idx]

        bars = fetch_1m_bars_day(ticker, td)
        if bars.empty:
            continue

        # Check if we had to fetch from API (not cached)
        cache_path = os.path.join(CACHE_DIR, f"{ticker}_1m_{td}.parquet")
        # We count fetches for rate limiting
        api_fetches += 1

        # Filter to RTH
        if bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize(ET)
        rth = bars[
            (bars["timestamp"].dt.time >= RTH_START) &
            (bars["timestamp"].dt.time <= RTH_END)
        ]
        if not rth.empty:
            all_rth.append(rth)

        if api_fetches % 50 == 0:
            tm.sleep(0.1)

    if not all_rth:
        return pd.DataFrame()

    return pd.concat(all_rth, ignore_index=True)


# ── Trade Simulation ──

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
            trade.exit_price = float(bar["close"])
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
    """Run one variant on one ticker. Supports multi-day holds."""
    trades = []
    trading_dates = get_trading_dates(daily_bars)
    num_hold_days = max(1, (cfg.max_hold_bars + 389) // 390)  # ceiling division

    for i in range(1, len(daily_bars)):
        prev = daily_bars[i - 1]
        curr = daily_bars[i]

        gap = curr.open - prev.close
        gap_pct = 100 * gap / prev.close

        if abs(gap_pct) < cfg.min_gap_pct or abs(gap_pct) > cfg.max_gap_pct:
            continue

        # Determine direction (gap down = short fill up, gap up = long fill down)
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

        if direction == "long" and sl_level >= entry_price:
            continue
        if direction == "short" and sl_level <= entry_price:
            continue

        if direction == "long":
            tp_level = entry_price + risk * cfg.rr_target
        else:
            tp_level = entry_price - risk * cfg.rr_target

        # Fetch 1m bars (multi-day for holds > 1 day)
        if num_hold_days > 1:
            rth = fetch_multiday_rth_bars(ticker, curr.date, trading_dates, num_hold_days)
        else:
            bars_1m = fetch_1m_bars_day(ticker, curr.date)
            if bars_1m.empty:
                continue
            if bars_1m["timestamp"].dt.tz is None:
                bars_1m["timestamp"] = bars_1m["timestamp"].dt.tz_localize(ET)
            rth = bars_1m[
                (bars_1m["timestamp"].dt.time >= RTH_START) &
                (bars_1m["timestamp"].dt.time <= RTH_END)
            ].reset_index(drop=True)

        if rth is None or rth.empty or len(rth) < 10:
            continue

        rth = rth.reset_index(drop=True)

        # Find fill bar
        fill_idx = None
        for j in range(min(len(rth), 390)):  # Only check day 1 for fills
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
            gap_ref_date=prev.date,
            variant=cfg.name,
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
            trade = simulate_trade_1m(trade, post_fill, cfg)

        trades.append(trade)

    return trades


# ── Reporting ──

def summarize(name: str, trades: list[Trade]) -> dict:
    if not trades:
        return {"name": name, "trades": 0}

    wins = sum(1 for t in trades if t.result == "win")
    wr = 100 * wins / len(trades)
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

    recovery = total_pnl_r / max_dd if max_dd > 0 else 999

    avg_hold = np.mean([t.hold_minutes for t in trades if t.hold_minutes > 0])
    tsl_count = sum(1 for t in trades if t.tsl_triggered)
    tsl_be_exits = sum(1 for t in trades if "TSL-BE" in (t.notes or ""))
    tp_exits = sum(1 for t in trades if "TP" in (t.notes or ""))
    sl_exits = sum(1 for t in trades if t.notes == "SL hit")
    eod_exits = sum(1 for t in trades if t.notes in ("EOD close", "max hold"))

    return {
        "name": name,
        "trades": len(trades),
        "wins": wins,
        "wr": wr,
        "cum_r": total_pnl_r,
        "pf": pf,
        "max_dd_r": max_dd,
        "recovery_factor": recovery,
        "avg_win_r": np.mean(win_r) if win_r else 0,
        "avg_loss_r": np.mean(loss_r) if loss_r else 0,
        "avg_hold_min": avg_hold,
        "tsl_triggered": tsl_count,
        "tsl_be_exits": tsl_be_exits,
        "tp_exits": tp_exits,
        "sl_exits": sl_exits,
        "eod_maxhold_exits": eod_exits,
        "tp_pct": 100 * tp_exits / len(trades),
        "sl_tsl_pct": 100 * (sl_exits + tsl_be_exits) / len(trades),
        "eod_pct": 100 * eod_exits / len(trades),
    }


def main():
    if not POLYGON_API_KEY:
        print("ERROR: Set POLYGON_API_KEY in .env")
        sys.exit(1)

    print("=" * 80)
    print("  V7+TSL Gap Fill — Hold Period Comparison")
    print("  fill_pct=0.60, rr_target=2.0, TSL to BE")
    print("=" * 80)

    variants = [
        VariantConfig("1day_390bars", fill_pct=0.60, max_hold_bars=390),
        VariantConfig("2day_780bars", fill_pct=0.60, max_hold_bars=780),
        VariantConfig("3day_1170bars", fill_pct=0.60, max_hold_bars=1170),
    ]

    all_trades_by_variant: dict[str, list[Trade]] = {v.name: [] for v in variants}

    total_tickers = sum(len(t) for t in TICKERS.values())
    processed = 0

    for cap_bin, tickers in TICKERS.items():
        print(f"\n{'='*70}")
        print(f"  {cap_bin.upper()} ({len(tickers)} tickers)")
        print(f"{'='*70}")

        for ticker in tickers:
            processed += 1
            print(f"\n  [{processed}/{total_tickers}] {ticker} ({cap_bin})")

            daily = fetch_daily_bars(ticker, START, END)
            if len(daily) < 50:
                print(f"    Only {len(daily)} daily bars, skipping")
                continue
            print(f"    {len(daily)} daily bars ({daily[0].date} to {daily[-1].date})")

            for cfg in variants:
                trades = run_variant_ticker(cfg, ticker, daily)
                all_trades_by_variant[cfg.name].extend(trades)

                wins = sum(1 for t in trades if t.result == "win")
                cum_r = sum(t.pnl_r for t in trades)
                eod = sum(1 for t in trades if t.notes in ("EOD close", "max hold"))
                tp = sum(1 for t in trades if "TP" in (t.notes or ""))
                wr = 100 * wins / len(trades) if trades else 0
                print(f"    {cfg.name:18s}: {len(trades):3d}t | {wr:5.1f}%WR | "
                      f"{cum_r:+7.1f}R | TP:{tp} EOD/MH:{eod}")

    # ── Comparison Table ──
    print(f"\n\n{'='*80}")
    print("  COMPARISON TABLE — All Tickers Aggregated")
    print(f"{'='*80}")

    summaries = []
    for cfg in variants:
        trades = all_trades_by_variant[cfg.name]
        s = summarize(cfg.name, trades)
        summaries.append(s)

    # Print detailed comparison
    header_fmt = "{:<20s} {:>8s} {:>8s} {:>8s} {:>9s} {:>8s} {:>8s} {:>8s} {:>9s} {:>9s}"
    row_fmt = "{:<20s} {:>8d} {:>7.1f}% {:>8.2f} {:>+8.1f}R {:>7.1f}R {:>8.2f} {:>7.1f}% {:>7.1f}% {:>7.1f}%"

    print()
    print(header_fmt.format(
        "Variant", "Trades", "WinRate", "PF", "TotalR",
        "MaxDD", "Recovery", "%TP", "%SL/TSL", "%EOD/MH"
    ))
    print("-" * 110)

    for s in summaries:
        if s["trades"] == 0:
            print(f"  {s['name']}: 0 trades")
            continue
        print(row_fmt.format(
            s["name"], s["trades"], s["wr"], s["pf"], s["cum_r"],
            s["max_dd_r"], s["recovery_factor"],
            s["tp_pct"], s["sl_tsl_pct"], s["eod_pct"]
        ))

    # Detailed breakdown
    print(f"\n\n{'='*80}")
    print("  DETAILED BREAKDOWN")
    print(f"{'='*80}")

    for s in summaries:
        if s["trades"] == 0:
            continue
        print(f"\n  --- {s['name']} ---")
        print(f"    Total Trades: {s['trades']} ({s['wins']}W / {s['trades']-s['wins']}L)")
        print(f"    Win Rate:     {s['wr']:.1f}%")
        print(f"    Profit Factor:{s['pf']:.3f}")
        print(f"    Total R:      {s['cum_r']:+.1f}")
        print(f"    Max Drawdown: {s['max_dd_r']:.1f}R")
        print(f"    Recovery:     {s['recovery_factor']:.2f}")
        print(f"    Avg Win:      {s['avg_win_r']:+.2f}R")
        print(f"    Avg Loss:     {s['avg_loss_r']:+.2f}R")
        print(f"    Avg Hold:     {s['avg_hold_min']:.0f} min")
        print(f"    Exits:")
        print(f"      TP hit:      {s['tp_exits']:>5d} ({s['tp_pct']:.1f}%)")
        print(f"      SL hit:      {s['sl_exits']:>5d}")
        print(f"      TSL-BE hit:  {s['tsl_be_exits']:>5d} (SL+TSL: {s['sl_tsl_pct']:.1f}%)")
        print(f"      EOD/MaxHold: {s['eod_maxhold_exits']:>5d} ({s['eod_pct']:.1f}%)")
        print(f"      TSL triggered:{s['tsl_triggered']:>4d}/{s['trades']}")

    # Delta analysis: what changes from 1-day to 2-day to 3-day
    print(f"\n\n{'='*80}")
    print("  DELTA ANALYSIS (vs 1-day baseline)")
    print(f"{'='*80}")

    base = summaries[0]
    if base["trades"] > 0:
        for s in summaries[1:]:
            if s["trades"] == 0:
                continue
            print(f"\n  {s['name']} vs {base['name']}:")
            print(f"    Total R delta:  {s['cum_r'] - base['cum_r']:+.1f}R")
            print(f"    WR delta:       {s['wr'] - base['wr']:+.1f}pp")
            print(f"    PF delta:       {s['pf'] - base['pf']:+.3f}")
            print(f"    Max DD delta:   {s['max_dd_r'] - base['max_dd_r']:+.1f}R")
            print(f"    TP% delta:      {s['tp_pct'] - base['tp_pct']:+.1f}pp")
            print(f"    EOD/MH% delta:  {s['eod_pct'] - base['eod_pct']:+.1f}pp")
            # How many EOD trades converted to TP/SL
            more_tp = s['tp_exits'] - base['tp_exits']
            more_sl = s['sl_exits'] - base['sl_exits']
            more_tsl = s['tsl_be_exits'] - base['tsl_be_exits']
            fewer_eod = base['eod_maxhold_exits'] - s['eod_maxhold_exits']
            print(f"    EOD trades resolved: {fewer_eod} fewer EOD/MH exits")
            print(f"    Converted to: TP {more_tp:+d}, SL {more_sl:+d}, TSL-BE {more_tsl:+d}")

    # Save trade-level data
    all_rows = []
    for vname, trades in all_trades_by_variant.items():
        for t in trades:
            all_rows.append({
                "variant": vname, "ticker": t.ticker, "direction": t.direction,
                "entry_price": t.entry_price, "stop_loss": t.stop_loss,
                "take_profit": t.take_profit, "exit_price": t.exit_price,
                "entry_time": t.entry_time, "exit_time": t.exit_time,
                "gap_pct": t.gap_size_pct, "risk_pct": t.risk_pct,
                "pnl_pct": t.pnl_pct, "pnl_r": t.pnl_r, "result": t.result,
                "notes": t.notes, "mae_pct": t.mae_pct, "mfe_pct": t.mfe_pct,
                "tsl_triggered": t.tsl_triggered, "hold_min": t.hold_minutes,
            })

    out_path = os.path.join(OUT_DIR, "hold_period_comparison_trades.csv")
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    print(f"\n  Trade-level data saved to: {out_path}")

    # Summary CSV
    sum_path = os.path.join(OUT_DIR, "hold_period_comparison_summary.csv")
    pd.DataFrame(summaries).to_csv(sum_path, index=False)
    print(f"  Summary saved to: {sum_path}")

    print(f"\n{'='*80}")
    print("  DONE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
