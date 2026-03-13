"""
Penny Gapper Live Trader — candle1+fib_tight (ultra-tight) strategy
=====================================================================
Scans for overnight gappers via Polygon, enters on 3-candle ramp,
exits via ultra-tight fib ratchet [0.03, 0.08, 0.38].

Executes equity orders on Tradier. Designed to run on Render alongside
the existing MES/XSP traders.

Environment variables:
  TRADIER_API_KEY          - Tradier production bearer token
  TRADIER_ACCOUNT_ID       - Tradier account ID
  POLYGON_API_KEY          - Polygon.io API key
  PENNY_RISK_PCT           - fraction of equity to risk per trade (default: 0.05)
  PENNY_VOL_CAP_PCT        - max position as % of entry candle volume (default: 0.10)
  PENNY_MIN_GAP_PCT        - minimum overnight gap % (default: 50)
  PENNY_MAX_PRICE           - max previous close price (default: 5.00)
  PENNY_MIN_PRICE           - min previous close price (default: 0.01)
  PENNY_MAX_RISK_PCT        - max risk as % of entry price (default: 30)
  PENNY_DRY_RUN             - true = log signals only (default: false)
  PENNY_ENABLED             - false = skip penny trader entirely (default: true)
  PENNY_MAX_POSITIONS        - max simultaneous positions (default: 1)
  PENNY_ENTRY_FILL_TIMEOUT   - seconds to wait for limit fill (default: 10)
  PENNY_DISCORD_WEBHOOK     - Discord webhook URL for notifications (optional)
  TRADER_DATA_DIR           - persistent state directory (default: script dir)

Usage:
  python3 penny_live_trader.py              # Live trading
  python3 penny_live_trader.py --dry-run    # Log signals without orders
"""

import os
import json
import asyncio
import logging
import argparse
import time as time_module
from collections import deque
from datetime import datetime, timedelta, time, date
from dataclasses import dataclass, field, asdict
from typing import Optional, Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
load_dotenv()

import requests
import pandas as pd
import numpy as np

ET = ZoneInfo("US/Eastern")

# ─── Logging ────────────────────────────────────────────────────────────────

logger = logging.getLogger("penny")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s:%(funcName)s:%(lineno)d - %(message)s"
    ))
    logger.addHandler(ch)


# ─── Config ─────────────────────────────────────────────────────────────────

RISK_PCT = float(os.environ.get("PENNY_RISK_PCT", "0.05"))
VOL_CAP_PCT = float(os.environ.get("PENNY_VOL_CAP_PCT", "0.10"))
MIN_GAP_PCT = float(os.environ.get("PENNY_MIN_GAP_PCT", "50"))
MAX_PRICE = float(os.environ.get("PENNY_MAX_PRICE", "10.00"))
MIN_PRICE = float(os.environ.get("PENNY_MIN_PRICE", "0.01"))
MAX_RISK_PCT = float(os.environ.get("PENNY_MAX_RISK_PCT", "20"))
MAX_POSITIONS = int(os.environ.get("PENNY_MAX_POSITIONS", "1"))
ENTRY_FILL_TIMEOUT = float(os.environ.get("PENNY_ENTRY_FILL_TIMEOUT", "10"))
DAILY_LOSS_LIMIT_PCT = float(os.environ.get("PENNY_DAILY_LOSS_LIMIT_PCT", "0.20"))
MAX_TRADES_PER_DAY = int(os.environ.get("PENNY_MAX_TRADES_PER_DAY", "5"))
DISCORD_WEBHOOK = os.environ.get("PENNY_DISCORD_WEBHOOK", "")
ENABLED = os.environ.get("PENNY_ENABLED", "true").lower() != "false"
MIN_RAMP_CANDLES = 3

# Fib ratchet config (ultra-tight)
FIB_LEVELS = [0.03, 0.08, 0.38]
FIB_ALLOCS = [0.25, 0.35, 0.40]


# ─── Discord Notifications ──────────────────────────────────────────────────

def _send_discord(title: str, description: str, color: int = 0x26a69a,
                  fields: list[dict] = None):
    """Send a Discord webhook notification. Non-blocking, never raises."""
    if not DISCORD_WEBHOOK:
        return
    embed = {"title": title, "description": description, "color": color,
             "timestamp": datetime.now(ET).isoformat()}
    if fields:
        embed["fields"] = fields
    try:
        requests.post(DISCORD_WEBHOOK, json={"embeds": [embed]}, timeout=5)
    except Exception as e:
        logger.debug(f"Discord webhook failed: {e}")


# ─── Exceptions ─────────────────────────────────────────────────────────────

class TradierAPIError(Exception):
    def __init__(self, status_code, message, endpoint=""):
        self.status_code = status_code
        self.message = message
        self.endpoint = endpoint
        super().__init__(f"Tradier API {status_code} @ {endpoint}: {message}")


# ─── Data Classes ───────────────────────────────────────────────────────────

@dataclass
class GapperCandidate:
    ticker: str
    prev_close: float
    today_open: float
    gap_pct: float
    premarket_volume: int = 0


@dataclass
class RampDetection:
    ticker: str
    entry_idx: int
    ramp_start_idx: int
    entry_price: float
    stop_loss: float
    risk: float
    risk_pct: float
    ramp_low: float
    entry_volume: int
    entry_time: datetime


@dataclass
class FibLayer:
    fib: float
    alloc: float
    sl: float
    active: bool = True
    pnl_r: float = 0.0
    exit_price: Optional[float] = None


@dataclass
class ActiveTrade:
    ticker: str
    entry_price: float
    stop_loss: float
    risk: float
    ramp_low: float
    shares: int
    order_id: str
    entry_time: datetime
    layers: list = field(default_factory=list)
    highest: float = 0.0
    status: str = "open"  # open, closing, closed
    exit_price: Optional[float] = None
    pnl_r: Optional[float] = None
    pnl_dollars: Optional[float] = None
    exit_time: Optional[datetime] = None
    sl_order_id: Optional[str] = None
    last_fib_bar_time: Optional[datetime] = None


# ─── Tradier Client (equity-focused) ────────────────────────────────────────

class TradierEquityClient:
    BASE_URL = "https://api.tradier.com"

    def __init__(self, api_key: str, account_id: str):
        self.api_key = api_key
        self.account_id = account_id
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        })
        self._market_calls: deque = deque()
        self._trade_calls: deque = deque()

    def _rate_limit(self, call_type: str) -> None:
        calls = self._market_calls if call_type == "market" else self._trade_calls
        limit = 120 if call_type == "market" else 60
        now = time_module.time()
        while calls and calls[0] < now - 60:
            calls.popleft()
        if len(calls) >= limit:
            wait = 60 - (now - calls[0]) + 0.5
            logger.debug(f"Rate limit: waiting {wait:.1f}s ({call_type})")
            time_module.sleep(max(0, wait))
        calls.append(time_module.time())

    def _request(self, method: str, path: str, call_type: str = "market",
                 params: dict = None, data: dict = None) -> dict:
        self._rate_limit(call_type)
        url = f"{self.BASE_URL}{path}"
        for attempt in range(3):
            try:
                resp = self.session.request(method, url, params=params, data=data, timeout=15)
            except requests.RequestException as e:
                logger.warning(f"Request failed (attempt {attempt+1}): {e}")
                if attempt < 2:
                    time_module.sleep(2 ** (attempt + 1))
                    continue
                raise
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 10))
                logger.warning(f"Rate limited, waiting {wait}s")
                time_module.sleep(wait)
                continue
            if resp.status_code >= 500:
                logger.warning(f"Server error {resp.status_code}, retrying...")
                time_module.sleep(2 ** (attempt + 1))
                continue
            raise TradierAPIError(resp.status_code, resp.text[:300], path)
        raise TradierAPIError(0, "Max retries exceeded", path)

    def get_quote(self, symbol: str) -> dict:
        data = self._request("GET", "/v1/markets/quotes", params={"symbols": symbol})
        quote = data.get("quotes", {}).get("quote", {})
        if isinstance(quote, list):
            quote = quote[0]
        return quote

    def get_quotes_batch(self, symbols: list[str]) -> dict:
        """Get quotes for multiple symbols at once."""
        if not symbols:
            return {}
        data = self._request("GET", "/v1/markets/quotes",
                             params={"symbols": ",".join(symbols)})
        quotes = data.get("quotes", {}).get("quote", [])
        if isinstance(quotes, dict):
            quotes = [quotes]
        return {q["symbol"]: q for q in (quotes or []) if isinstance(q, dict)}

    def get_account_balance(self) -> float:
        data = self._request("GET", f"/v1/accounts/{self.account_id}/balances")
        balances = data.get("balances", {})
        return float(balances.get("total_equity", 0))

    def place_buy(self, symbol: str, quantity: int,
                  order_type: str = "market", price: float = None,
                  duration: str = "day") -> str:
        form = {
            "class": "equity",
            "symbol": symbol,
            "side": "buy",
            "quantity": str(quantity),
            "type": order_type,
            "duration": duration,
        }
        if price is not None:
            form["price"] = f"{price:.4f}"
        data = self._request("POST", f"/v1/accounts/{self.account_id}/orders",
                             call_type="trade", data=form)
        order = data.get("order", {})
        order_id = str(order.get("id", ""))
        if not order_id:
            raise TradierAPIError(0, f"No order ID returned: {data}", "place_buy")
        logger.info(f"BUY order placed: {order_id} for {quantity} {symbol} @ "
                    f"{'market' if price is None else f'${price:.4f}'}")
        return order_id

    def place_sell(self, symbol: str, quantity: int,
                   order_type: str = "market", price: float = None,
                   stop: float = None, duration: str = "day") -> str:
        form = {
            "class": "equity",
            "symbol": symbol,
            "side": "sell",
            "quantity": str(quantity),
            "type": order_type,
            "duration": duration,
        }
        if price is not None:
            form["price"] = f"{price:.4f}"
        if stop is not None:
            form["stop"] = f"{stop:.4f}"
        data = self._request("POST", f"/v1/accounts/{self.account_id}/orders",
                             call_type="trade", data=form)
        order = data.get("order", {})
        order_id = str(order.get("id", ""))
        logger.info(f"SELL order placed: {order_id} for {quantity} {symbol}")
        return order_id

    def cancel_order(self, order_id: str) -> bool:
        try:
            self._request("DELETE", f"/v1/accounts/{self.account_id}/orders/{order_id}",
                          call_type="trade")
            logger.info(f"Order {order_id} cancelled")
            return True
        except TradierAPIError as e:
            logger.warning(f"Cancel failed for {order_id}: {e}")
            return False

    def get_order(self, order_id: str) -> dict:
        data = self._request("GET", f"/v1/accounts/{self.account_id}/orders/{order_id}")
        return data.get("order", {})

    def get_orders(self) -> list[dict]:
        data = self._request("GET", f"/v1/accounts/{self.account_id}/orders")
        orders = data.get("orders", {}).get("order", [])
        if isinstance(orders, dict):
            orders = [orders]
        return orders or []

    def get_positions(self) -> list[dict]:
        data = self._request("GET", f"/v1/accounts/{self.account_id}/positions")
        positions = data.get("positions", {})
        if positions == "null" or not positions:
            return []
        pos_list = positions.get("position", [])
        if isinstance(pos_list, dict):
            pos_list = [pos_list]
        return pos_list or []


# ─── Polygon Scanner ───────────────────────────────────────────────────────

class PolygonScanner:
    BASE_URL = "https://api.polygon.io"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()

    def get_previous_close(self, ticker: str) -> Optional[float]:
        """Get previous trading day close for a single ticker."""
        r = self.session.get(
            f"{self.BASE_URL}/v2/aggs/prev/{ticker}",
            params={"adjusted": "true", "apiKey": self.api_key},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        results = data.get("results", [])
        if not results:
            return None
        return results[0].get("c")

    def get_grouped_daily(self, trade_date: str) -> list[dict]:
        """Get grouped daily bars for all tickers on a given date."""
        r = self.session.get(
            f"{self.BASE_URL}/v2/aggs/grouped/locale/us/market/stocks/{trade_date}",
            params={"adjusted": "true", "apiKey": self.api_key},
            timeout=30,
        )
        if r.status_code != 200:
            logger.warning(f"Grouped daily failed: {r.status_code}")
            return []
        return r.json().get("results", [])

    def get_snapshot_gainers(self, direction: str = "gainers") -> list[dict]:
        """Get top gainers/losers snapshot — useful for premarket scanning."""
        r = self.session.get(
            f"{self.BASE_URL}/v2/snapshot/locale/us/markets/stocks/{direction}",
            params={"apiKey": self.api_key},
            timeout=15,
        )
        if r.status_code != 200:
            logger.warning(f"Snapshot {direction} failed: {r.status_code}")
            return []
        return r.json().get("tickers", [])

    def get_bars_1m(self, ticker: str, trade_date: str) -> pd.DataFrame:
        """Fetch 1-minute bars for a ticker on a specific date."""
        r = self.session.get(
            f"{self.BASE_URL}/v2/aggs/ticker/{ticker}/range/1/minute/{trade_date}/{trade_date}",
            params={"adjusted": "true", "sort": "asc", "limit": 50000,
                    "apiKey": self.api_key},
            timeout=30,
        )
        if r.status_code != 200:
            return pd.DataFrame()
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

    def scan_premarket_gappers(self) -> list[GapperCandidate]:
        """
        Scan for overnight gappers using Polygon snapshots.
        Call this between 7:00-9:25 ET to find stocks gapping up 50%+ from prev close.
        """
        candidates = []

        # Use gainers snapshot for premarket movers
        gainers = self.get_snapshot_gainers("gainers")
        logger.info(f"Polygon snapshot: {len(gainers)} gainers returned")

        for item in gainers:
            ticker = item.get("ticker", "")
            day = item.get("day", {})
            prev_day = item.get("prevDay", {})

            if not prev_day or not day:
                continue

            prev_close = prev_day.get("c", 0)
            today_open = day.get("o", 0)

            if prev_close <= 0 or today_open <= 0:
                continue

            # Price filter
            if prev_close < MIN_PRICE or prev_close > MAX_PRICE:
                continue

            gap_pct = ((today_open - prev_close) / prev_close) * 100
            if gap_pct < MIN_GAP_PCT:
                continue

            # Skip warrants, units, rights (common suffixes)
            if any(ticker.endswith(s) for s in ["W", "WS", "U", "R"]):
                continue

            candidates.append(GapperCandidate(
                ticker=ticker,
                prev_close=prev_close,
                today_open=today_open,
                gap_pct=gap_pct,
                premarket_volume=day.get("v", 0),
            ))

        # Sort by gap size descending
        candidates.sort(key=lambda c: c.gap_pct, reverse=True)
        return candidates


# ─── TradingView Scanner ──────────────────────────────────────────────────────

def scan_premarket_gappers_tv() -> list[GapperCandidate]:
    """
    Scan for overnight gappers using TradingView screener.
    Covers OTC/pink sheet stocks that Polygon misses.
    Uses 'premarket_change' before open, 'change' during market hours.
    """
    try:
        from tradingview_screener import Query, col
    except ImportError:
        logger.error("tradingview-screener not installed: pip install tradingview-screener")
        return []

    candidates = []
    now = datetime.now(ET)
    use_premarket = now.time() < time(9, 30)

    change_field = "premarket_change" if use_premarket else "change"

    try:
        count, df = (Query()
            .select("name", "close", "volume", change_field,
                    "market_cap_basic", "exchange", "average_volume_10d_calc")
            .where(
                col(change_field) > MIN_GAP_PCT,
                col("close") > MIN_PRICE,
                col("close") < MAX_PRICE,
                col("volume") > 5000,
                col("market_cap_basic") > 500000,
            )
            .order_by(change_field, ascending=False)
            .limit(50)
            .get_scanner_data())

        logger.info(f"TradingView scan: {count} total matches, {len(df)} returned")

        for _, row in df.iterrows():
            ticker_raw = row.get("name", "")
            gap_pct = row.get(change_field, 0) or 0
            close_price = row.get("close", 0) or 0

            if not ticker_raw or gap_pct < MIN_GAP_PCT:
                continue

            # Skip warrants, units, rights
            if any(ticker_raw.endswith(s) for s in ["W", "WS", "U", "R"]):
                continue

            candidates.append(GapperCandidate(
                ticker=ticker_raw,
                prev_close=close_price / (1 + gap_pct / 100) if gap_pct != -100 else close_price,
                today_open=close_price,  # best approximation from screener
                gap_pct=gap_pct,
                premarket_volume=int(row.get("volume", 0) or 0),
            ))

    except Exception as e:
        logger.error(f"TradingView scan failed: {e}")

    candidates.sort(key=lambda c: c.gap_pct, reverse=True)
    return candidates


# ─── Live Penny Trader ──────────────────────────────────────────────────────

class PennyLiveTrader:
    PREMARKET_SCAN_START = time(9, 30, 30)
    PREMARKET_SCAN_END = time(9, 45)
    MARKET_OPEN = time(9, 30)
    TRADE_WINDOW_END = time(15, 30)
    EOD_EXIT_TIME = time(15, 55)
    MARKET_CLOSE = time(16, 0)

    SCAN_INTERVAL = 5.0        # seconds between entry scans (no active trade)
    TRADE_POLL_INTERVAL = 1.0  # seconds between quote checks (active trade)

    _DATA_DIR = os.environ.get("TRADER_DATA_DIR", os.path.dirname(__file__) or ".")
    STATE_FILE = os.path.join(_DATA_DIR, "penny_trader_state.json")
    TRADE_LOG_FILE = os.path.join(_DATA_DIR, "penny_trade_log.jsonl")
    EVENT_LOG_FILE = os.path.join(_DATA_DIR, "penny_event_log.jsonl")
    TICK_LOG_FILE = os.path.join(_DATA_DIR, "penny_tick_log.jsonl")

    def __init__(self, tradier_api_key: str, tradier_account_id: str,
                 polygon_api_key: str, dry_run: bool = False):
        self.dry_run = dry_run
        self.polygon = PolygonScanner(polygon_api_key)

        if not dry_run:
            self.tradier = TradierEquityClient(tradier_api_key, tradier_account_id)
        else:
            self.tradier = None

        self._candidates: list[GapperCandidate] = []
        self._active_trades: list[ActiveTrade] = []
        self._bars_cache: dict[str, pd.DataFrame] = {}  # ticker -> bars today
        self._traded_today: set[str] = set()
        self._last_scan_date: Optional[date] = None
        self._equity: float = 0.0
        self._day_start_equity: float = 0.0
        self._daily_loss_halt: bool = False
        self._last_equity_snapshot: Optional[datetime] = None

    # ── Event Logging ────────────────────────────────────────────

    def log_event(self, event_type: str, **payload: Any):
        try:
            os.makedirs(os.path.dirname(self.EVENT_LOG_FILE) or ".", exist_ok=True)
            entry = {
                "ts": datetime.now(ET).isoformat(),
                "service": "penny",
                "event_type": event_type,
                "dry_run": self.dry_run,
            }
            entry.update(payload)
            with open(self.EVENT_LOG_FILE, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write event log ({event_type}): {e}")

    def log_trade(self, trade: ActiveTrade):
        try:
            os.makedirs(os.path.dirname(self.TRADE_LOG_FILE) or ".", exist_ok=True)
            with open(self.TRADE_LOG_FILE, "a") as f:
                f.write(json.dumps(asdict(trade), default=str) + "\n")
        except Exception as e:
            logger.debug(f"Failed to write trade log: {e}")

    def log_tick(self, trade: ActiveTrade, last: float, bid: float, ask: float,
                 high: float, low: float):
        """Log a tick snapshot during an active trade for post-hoc replay."""
        try:
            os.makedirs(os.path.dirname(self.TICK_LOG_FILE) or ".", exist_ok=True)
            layer_states = [{"fib": l.fib, "sl": l.sl, "active": l.active,
                             "pnl_r": l.pnl_r} for l in trade.layers]
            tick = {
                "ts": datetime.now(ET).isoformat(),
                "ticker": trade.ticker,
                "order_id": trade.order_id,
                "last": last, "bid": bid, "ask": ask,
                "high": high, "low": low,
                "highest": trade.highest,
                "entry": trade.entry_price, "sl": trade.stop_loss,
                "risk": trade.risk, "shares": trade.shares,
                "layers": layer_states,
            }
            with open(self.TICK_LOG_FILE, "a") as f:
                f.write(json.dumps(tick, default=str) + "\n")
        except Exception:
            pass  # never block trading for logging

    # ── State Persistence ────────────────────────────────────────

    def save_state(self):
        state = {
            "last_scan_date": str(self._last_scan_date) if self._last_scan_date else None,
            "traded_today": list(self._traded_today),
            "equity": self._equity,
            "active_trades": [asdict(t) for t in self._active_trades],
            "candidates": [asdict(c) for c in self._candidates],
        }
        try:
            os.makedirs(os.path.dirname(self.STATE_FILE) or ".", exist_ok=True)
            with open(self.STATE_FILE, "w") as f:
                json.dump(state, f, default=str, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save state: {e}")

    @staticmethod
    def _parse_dt(value) -> Optional[datetime]:
        if value in (None, "", "None"):
            return None
        try:
            ts = pd.Timestamp(value)
            if ts.tzinfo is None:
                ts = ts.tz_localize("US/Eastern")
            else:
                ts = ts.tz_convert("US/Eastern")
            return ts.to_pydatetime()
        except Exception:
            return None

    @staticmethod
    def _to_float(value, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _to_int(value, default: int = 0) -> int:
        try:
            return int(value)
        except Exception:
            return default

    def load_state(self):
        if not os.path.exists(self.STATE_FILE):
            return
        try:
            with open(self.STATE_FILE) as f:
                state = json.load(f)
            if state.get("last_scan_date"):
                self._last_scan_date = date.fromisoformat(state["last_scan_date"])
            self._traded_today = set(state.get("traded_today", []))
            self._equity = state.get("equity", 0)

            restored_trades: list[ActiveTrade] = []
            for td in state.get("active_trades", []):
                try:
                    layers: list[FibLayer] = []
                    for ld in td.get("layers", []):
                        if not isinstance(ld, dict):
                            continue
                        exit_price = ld.get("exit_price")
                        layers.append(
                            FibLayer(
                                fib=self._to_float(ld.get("fib")),
                                alloc=self._to_float(ld.get("alloc")),
                                sl=self._to_float(ld.get("sl")),
                                active=bool(ld.get("active", True)),
                                pnl_r=self._to_float(ld.get("pnl_r")),
                                exit_price=self._to_float(exit_price) if exit_price not in (None, "", "None") else None,
                            )
                        )

                    trade = ActiveTrade(
                        ticker=str(td.get("ticker", "")),
                        entry_price=self._to_float(td.get("entry_price")),
                        stop_loss=self._to_float(td.get("stop_loss")),
                        risk=self._to_float(td.get("risk")),
                        ramp_low=self._to_float(td.get("ramp_low")),
                        shares=self._to_int(td.get("shares"), 0),
                        order_id=str(td.get("order_id", "")),
                        entry_time=self._parse_dt(td.get("entry_time")) or datetime.now(ET),
                        layers=layers,
                        highest=self._to_float(td.get("highest"), self._to_float(td.get("entry_price"))),
                        status=str(td.get("status", "open")),
                        exit_price=self._to_float(td.get("exit_price")) if td.get("exit_price") not in (None, "", "None") else None,
                        pnl_r=self._to_float(td.get("pnl_r")) if td.get("pnl_r") not in (None, "", "None") else None,
                        pnl_dollars=self._to_float(td.get("pnl_dollars")) if td.get("pnl_dollars") not in (None, "", "None") else None,
                        exit_time=self._parse_dt(td.get("exit_time")),
                        sl_order_id=str(td.get("sl_order_id")) if td.get("sl_order_id") not in (None, "", "None") else None,
                        last_fib_bar_time=self._parse_dt(td.get("last_fib_bar_time")) or self._parse_dt(td.get("entry_time")),
                    )
                    if trade.status == "open" and trade.ticker:
                        restored_trades.append(trade)
                except Exception as e:
                    logger.debug(f"Skipping malformed active trade in state: {e}")

            self._active_trades = restored_trades

            logger.info(
                f"Loaded state: {len(self._traded_today)} traded today, "
                f"{len(self._active_trades)} active trades, "
                f"equity=${self._equity:,.2f}"
            )
        except Exception as e:
            logger.warning(f"Failed to load state: {e}")

    # ── Ramp Detection ───────────────────────────────────────────

    def detect_ramp(self, bars_rth: pd.DataFrame, ticker: str) -> Optional[RampDetection]:
        """Detect most recent valid 3-candle ramp pattern in RTH bars."""
        best = None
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
            if ramp_ok:
                entry_idx = i + MIN_RAMP_CANDLES - 1
                ramp_bars = bars_rth.iloc[i:entry_idx + 1]
                entry_price = bars_rth.iloc[entry_idx]["close"]
                sl = bars_rth.iloc[i]["low"]
                risk = entry_price - sl
                if risk <= 0 or (risk / entry_price) > (MAX_RISK_PCT / 100):
                    continue
                best = RampDetection(
                    ticker=ticker,
                    entry_idx=entry_idx,
                    ramp_start_idx=i,
                    entry_price=entry_price,
                    stop_loss=sl,
                    risk=risk,
                    risk_pct=(risk / entry_price) * 100,
                    ramp_low=ramp_bars["low"].min(),
                    entry_volume=int(bars_rth.iloc[entry_idx]["volume"]),
                    entry_time=bars_rth.iloc[entry_idx]["timestamp"].to_pydatetime()
                        if hasattr(bars_rth.iloc[entry_idx]["timestamp"], "to_pydatetime")
                        else bars_rth.iloc[entry_idx]["timestamp"],
                )
        return best

    # ── Fib Ratchet Exit Logic ───────────────────────────────────

    def _apply_stop_hits(self, trade: ActiveTrade, trigger_low: float) -> Optional[float]:
        """Apply stop hits at a given price and return avg exit if fully closed."""
        for i, layer in enumerate(trade.layers):
            if not layer.active:
                continue
            if trigger_low <= layer.sl:
                layer.active = False
                layer.pnl_r = (layer.sl - trade.entry_price) / trade.risk
                layer.exit_price = layer.sl
                # Cascade: push remaining layers up
                for rem in trade.layers[i + 1:]:
                    if rem.active:
                        rem.sl = max(rem.sl, layer.sl)

        if all(not l.active for l in trade.layers):
            return sum(l.alloc * (l.exit_price or trade.entry_price) for l in trade.layers)
        return None

    def _recompute_layer_stops(self, trade: ActiveTrade):
        """Recompute fib trailing stops from current highest watermark."""
        for layer in trade.layers:
            if not layer.active:
                continue
            fib_sl = trade.highest - layer.fib * (trade.highest - trade.ramp_low)
            layer.sl = max(layer.sl, fib_sl)

    def update_fib_layers(self, trade: ActiveTrade, current_high: float,
                          current_low: float) -> Optional[float]:
        """
        Update fib ratchet layers with current bar data.
        Returns exit price if all layers are stopped out, else None.
        """
        # Conservative bar sequencing:
        # 1) Stops are evaluated on existing SLs first.
        # 2) Ratchet update is applied after stop checks.
        exit_price = self._apply_stop_hits(trade, current_low)
        if exit_price is not None:
            return exit_price

        if current_high > trade.highest:
            trade.highest = current_high
        self._recompute_layer_stops(trade)
        return None

    def _get_closed_rth_bars(self, bars: pd.DataFrame, now: datetime) -> pd.DataFrame:
        """Return only fully closed RTH 1m bars."""
        if bars.empty:
            return bars
        cutoff = (now.replace(second=0, microsecond=0) - timedelta(minutes=1))
        rth = bars[(bars["timestamp"].dt.time >= time(9, 30)) &
                   (bars["timestamp"].dt.time <= time(16, 0)) &
                   (bars["timestamp"] <= cutoff)].copy()
        return rth.reset_index(drop=True)

    # ── Position Sizing ──────────────────────────────────────────

    def compute_shares(self, ramp: RampDetection) -> int:
        """Compute position size with risk budget and volume cap."""
        if self._equity <= 0:
            return 0

        risk_dollars = self._equity * RISK_PCT
        shares_from_risk = risk_dollars / ramp.risk

        # Volume cap: 10% of entry candle volume
        max_shares_vol = ramp.entry_volume * VOL_CAP_PCT

        # Can't spend more than our equity
        max_shares_equity = self._equity / ramp.entry_price

        shares = int(min(shares_from_risk, max_shares_vol, max_shares_equity))
        shares = max(1, shares)

        if shares < shares_from_risk:
            logger.info(f"Position capped: wanted {int(shares_from_risk)} shares, "
                        f"limited to {shares} (vol_cap={int(max_shares_vol)}, "
                        f"eq_cap={int(max_shares_equity)})")

        return shares

    # ── Order Execution ──────────────────────────────────────────

    async def execute_entry(self, ramp: RampDetection) -> Optional[ActiveTrade]:
        """Place limit-at-ask buy order with fill timeout."""
        shares = self.compute_shares(ramp)
        if shares <= 0:
            logger.warning(f"Skipping {ramp.ticker}: 0 shares computed")
            return None

        position_value = shares * ramp.entry_price
        risk_dollars = shares * ramp.risk

        logger.info(f"ENTRY SIGNAL: {ramp.ticker} @ ${ramp.entry_price:.4f} | "
                    f"SL=${ramp.stop_loss:.4f} | risk={ramp.risk_pct:.1f}% | "
                    f"{shares} shares (${position_value:,.0f}) | "
                    f"risk=${risk_dollars:,.2f}")

        self.log_event("entry_signal",
                       ticker=ramp.ticker,
                       entry_price=ramp.entry_price,
                       stop_loss=ramp.stop_loss,
                       risk=ramp.risk,
                       risk_pct=ramp.risk_pct,
                       shares=shares,
                       position_value=position_value,
                       entry_volume=ramp.entry_volume)

        _send_discord(
            f"Entry Signal: {ramp.ticker}",
            f"Ramp detected — placing limit buy",
            color=0x2196f3,
            fields=[
                {"name": "Entry", "value": f"${ramp.entry_price:.4f}", "inline": True},
                {"name": "SL", "value": f"${ramp.stop_loss:.4f}", "inline": True},
                {"name": "Shares", "value": f"{shares}", "inline": True},
                {"name": "Risk", "value": f"${risk_dollars:,.2f} ({ramp.risk_pct:.1f}%)", "inline": True},
                {"name": "Gap", "value": f"{ramp.ticker}", "inline": True},
                {"name": "Volume", "value": f"{ramp.entry_volume:,}", "inline": True},
            ],
        )

        order_id = ""
        fill_price = ramp.entry_price
        if not self.dry_run:
            try:
                # Get current ask to use as limit price
                quote = self.tradier.get_quote(ramp.ticker)
                ask_price = float(quote.get("ask", 0) or quote.get("last", ramp.entry_price))
                if ask_price <= 0:
                    ask_price = ramp.entry_price

                # Place limit buy at the current ask
                order_id = self.tradier.place_buy(ramp.ticker, shares,
                                                  order_type="limit",
                                                  price=ask_price)
                logger.info(f"Limit buy placed at ask=${ask_price:.4f}, "
                            f"waiting {ENTRY_FILL_TIMEOUT:.0f}s for fill...")

                # Poll for fill with timeout
                filled = False
                deadline = time_module.time() + ENTRY_FILL_TIMEOUT
                while time_module.time() < deadline:
                    await asyncio.sleep(1)
                    order_info = self.tradier.get_order(order_id)
                    status = order_info.get("status", "")
                    if status == "filled":
                        fill_price = float(order_info.get("avg_fill_price",
                                           ask_price))
                        filled = True
                        logger.info(f"Order filled @ ${fill_price:.4f}")
                        break
                    elif status in ("rejected", "expired", "canceled"):
                        logger.warning(f"Order {status}: {order_info}")
                        self.log_event("entry_failed", ticker=ramp.ticker,
                                       error=f"order {status}")
                        return None

                if not filled:
                    # Timeout — cancel unfilled order
                    logger.warning(f"Fill timeout ({ENTRY_FILL_TIMEOUT:.0f}s) — "
                                   f"cancelling order {order_id}")
                    self.tradier.cancel_order(order_id)
                    self.log_event("entry_timeout", ticker=ramp.ticker,
                                   ask_price=ask_price)
                    _send_discord(
                        f"Entry Cancelled: {ramp.ticker}",
                        f"Limit order not filled within {ENTRY_FILL_TIMEOUT:.0f}s — cancelled",
                        color=0xff9800,
                    )
                    return None

            except Exception as e:
                logger.error(f"Failed to place buy for {ramp.ticker}: {e}")
                self.log_event("entry_failed", ticker=ramp.ticker, error=str(e))
                _send_discord(
                    f"Entry Failed: {ramp.ticker}",
                    f"Order error: {e}",
                    color=0xf44336,
                )
                return None
        else:
            order_id = f"DRY-{ramp.ticker}-{datetime.now(ET).strftime('%H%M%S')}"

        # Create trade with fib layers
        layers = [FibLayer(fib=f, alloc=a, sl=ramp.stop_loss)
                  for f, a in zip(FIB_LEVELS, FIB_ALLOCS)]

        trade = ActiveTrade(
            ticker=ramp.ticker,
            entry_price=fill_price,
            stop_loss=ramp.stop_loss,
            risk=fill_price - ramp.stop_loss,
            ramp_low=ramp.ramp_low,
            shares=shares,
            order_id=order_id,
            entry_time=ramp.entry_time,
            layers=layers,
            highest=fill_price,
            last_fib_bar_time=ramp.entry_time,
        )

        self._active_trades.append(trade)
        self._traded_today.add(ramp.ticker)
        self.save_state()

        logger.info(f"Trade opened: {ramp.ticker} | {shares} shares @ ${fill_price:.4f} "
                    f"| order={order_id}")

        _send_discord(
            f"Trade Opened: {ramp.ticker}",
            f"{'DRY RUN — ' if self.dry_run else ''}Filled {shares} shares",
            color=0x26a69a,
            fields=[
                {"name": "Fill Price", "value": f"${fill_price:.4f}", "inline": True},
                {"name": "SL", "value": f"${ramp.stop_loss:.4f}", "inline": True},
                {"name": "Risk", "value": f"${risk_dollars:,.2f}", "inline": True},
            ],
        )

        # Place initial stop loss order as safety net
        if not self.dry_run:
            try:
                sl_order_id = self.tradier.place_sell(
                    ramp.ticker, shares,
                    order_type="stop", stop=ramp.stop_loss,
                    duration="day")
                trade.sl_order_id = sl_order_id
                logger.info(f"Initial SL order placed: {sl_order_id} @ ${ramp.stop_loss:.4f}")
            except Exception as e:
                logger.warning(f"Failed to place SL order for {ramp.ticker}: {e}")

        return trade

    async def execute_exit(self, trade: ActiveTrade, exit_price: float):
        """Close a position — cancel SL order and market sell."""
        trade.status = "closing"
        pnl_r = sum(l.alloc * l.pnl_r for l in trade.layers)
        pnl_dollars = pnl_r * trade.risk * trade.shares
        trade.pnl_r = pnl_r
        trade.pnl_dollars = pnl_dollars
        trade.exit_price = exit_price
        trade.exit_time = datetime.now(ET)

        logger.info(f"EXIT: {trade.ticker} | pnl={pnl_r:+.3f}R (${pnl_dollars:+.2f}) | "
                    f"entry=${trade.entry_price:.4f} exit=${exit_price:.4f}")

        if not self.dry_run:
            # Cancel the stop loss order first
            if trade.sl_order_id:
                self.tradier.cancel_order(trade.sl_order_id)

            # Market sell
            try:
                self.tradier.place_sell(trade.ticker, trade.shares,
                                        order_type="market")
            except Exception as e:
                logger.error(f"Failed to sell {trade.ticker}: {e}")
                self.log_event("exit_failed", ticker=trade.ticker, error=str(e))
                return

        trade.status = "closed"
        self._equity += pnl_dollars
        self._active_trades.remove(trade)
        self.log_trade(trade)
        self.log_event("trade_closed",
                       ticker=trade.ticker,
                       pnl_r=pnl_r,
                       pnl_dollars=pnl_dollars,
                       entry_price=trade.entry_price,
                       exit_price=exit_price,
                       shares=trade.shares,
                       equity=self._equity)
        self.save_state()

        _send_discord(
            f"Trade Closed: {trade.ticker}",
            f"{'DRY RUN — ' if self.dry_run else ''}{'+' if pnl_r >= 0 else ''}{pnl_r:.2f}R",
            color=0x26a69a if pnl_r >= 0 else 0xf44336,
            fields=[
                {"name": "PnL", "value": f"${pnl_dollars:+,.2f} ({pnl_r:+.2f}R)", "inline": True},
                {"name": "Entry", "value": f"${trade.entry_price:.4f}", "inline": True},
                {"name": "Exit", "value": f"${exit_price:.4f}", "inline": True},
                {"name": "Equity", "value": f"${self._equity:,.2f}", "inline": True},
            ],
        )

    # ── Main Loop ────────────────────────────────────────────────

    async def run_forever(self):
        """Main trading loop."""
        self.load_state()

        # Get initial equity
        if not self.dry_run:
            try:
                self._equity = self.tradier.get_account_balance()
                logger.info(f"Account equity: ${self._equity:,.2f}")
            except Exception as e:
                logger.error(f"Failed to get account balance: {e}")
                self._equity = float(os.environ.get("PENNY_STARTING_EQUITY", "2000"))
        else:
            self._equity = float(os.environ.get("PENNY_STARTING_EQUITY", "2000"))
            logger.info(f"Dry run equity: ${self._equity:,.2f}")

        logger.info(f"Penny Gapper Trader started | dry_run={self.dry_run} | "
                    f"risk={RISK_PCT*100:.0f}% | vol_cap={VOL_CAP_PCT*100:.0f}% | "
                    f"min_gap={MIN_GAP_PCT:.0f}% | fib={FIB_LEVELS}")

        while True:
            now = datetime.now(ET)
            current_time = now.time()
            today = now.date()

            # Reset daily state at midnight
            if self._last_scan_date != today:
                self._traded_today.clear()
                self._candidates.clear()
                self._bars_cache.clear()
                self._last_scan_date = today
                self._day_start_equity = self._equity
                self._daily_loss_halt = False
                self._last_equity_snapshot = now
                self.save_state()
                self.log_event("day_start", equity=self._equity)
                logger.info(f"New trading day: {today} | "
                            f"start equity: ${self._day_start_equity:,.2f}")

            # Skip weekends
            if today.weekday() >= 5:
                await asyncio.sleep(60)
                continue

            # ── Phase 1: Scan for gappers (9:30:30-9:45 ET) ──
            if (self.PREMARKET_SCAN_START <= current_time <= self.PREMARKET_SCAN_END
                    and not self._candidates):
                logger.info("Pre-market scan starting...")
                try:
                    self._candidates = scan_premarket_gappers_tv()
                    logger.info(f"Found {len(self._candidates)} gapper candidates:")
                    for c in self._candidates[:20]:
                        logger.info(f"  {c.ticker:>6} gap={c.gap_pct:+.0f}% "
                                    f"prev=${c.prev_close:.3f} open=${c.today_open:.3f}")
                    self.log_event("premarket_scan",
                                   n_candidates=len(self._candidates),
                                   top_10=[asdict(c) for c in self._candidates[:10]])
                    self.save_state()

                    if self._candidates:
                        top_list = "\n".join(
                            f"**{c.ticker}** gap={c.gap_pct:+.0f}% prev=${c.prev_close:.3f}"
                            for c in self._candidates[:8]
                        )
                        _send_discord(
                            f"Premarket Scan: {len(self._candidates)} gappers",
                            top_list,
                            color=0x2196f3,
                        )
                except Exception as e:
                    logger.error(f"Pre-market scan failed: {e}")

                # Re-scan every 60s until candidates found
                await asyncio.sleep(60)
                continue

            # ── Phase 2: Market hours — scan for ramps and manage positions ──
            if self.MARKET_OPEN <= current_time <= self.TRADE_WINDOW_END:
                if self._active_trades:
                    # TIGHT POLL: 1s loop when holding a position
                    for trade in list(self._active_trades):
                        await self._monitor_trade(trade, today)
                    await asyncio.sleep(self.TRADE_POLL_INTERVAL)
                    continue  # skip entry scan and outer sleep

                # Check daily loss limit
                if (not self._daily_loss_halt
                        and self._day_start_equity > 0
                        and self._equity < self._day_start_equity * (1 - DAILY_LOSS_LIMIT_PCT)):
                    self._daily_loss_halt = True
                    loss_pct = (1 - self._equity / self._day_start_equity) * 100
                    logger.warning(f"DAILY LOSS LIMIT HIT: down {loss_pct:.1f}% "
                                   f"(${self._day_start_equity:,.2f} → ${self._equity:,.2f})")
                    self.log_event("daily_loss_halt",
                                   start_equity=self._day_start_equity,
                                   current_equity=self._equity,
                                   loss_pct=loss_pct)
                    _send_discord(
                        "Daily Loss Limit Hit",
                        f"Down {loss_pct:.1f}% — no new entries today",
                        color=0xf44336,
                        fields=[
                            {"name": "Start", "value": f"${self._day_start_equity:,.2f}", "inline": True},
                            {"name": "Current", "value": f"${self._equity:,.2f}", "inline": True},
                        ],
                    )

                # Look for new entries (if room and not halted)
                if (not self._daily_loss_halt
                        and len(self._active_trades) < MAX_POSITIONS
                        and len(self._traded_today) < MAX_TRADES_PER_DAY
                        and current_time <= self.TRADE_WINDOW_END):
                    await self._scan_for_entries(today)

                # Periodic equity snapshot (every 5 min)
                if (self._last_equity_snapshot is None
                        or (now - self._last_equity_snapshot).total_seconds() >= 300):
                    self._last_equity_snapshot = now
                    self.log_event("equity_snapshot", equity=self._equity,
                                   trades_today=len(self._traded_today))

            # ── Phase 3: EOD exit ──
            if current_time >= self.EOD_EXIT_TIME and self._active_trades:
                logger.info("EOD exit: closing all positions")
                for trade in list(self._active_trades):
                    # Force close with current price
                    try:
                        if not self.dry_run:
                            quote = self.tradier.get_quote(trade.ticker)
                            exit_price = float(quote.get("last", trade.entry_price))
                        else:
                            exit_price = trade.entry_price  # approximate
                        # Mark all layers as exited at current price
                        for layer in trade.layers:
                            if layer.active:
                                layer.active = False
                                layer.pnl_r = (exit_price - trade.entry_price) / trade.risk
                                layer.exit_price = exit_price
                        await self.execute_exit(trade, exit_price)
                    except Exception as e:
                        logger.error(f"EOD exit failed for {trade.ticker}: {e}")

            # ── Phase 4: After hours — sleep until next day ──
            if current_time >= self.MARKET_CLOSE:
                # Log daily summary
                logger.info(f"Market closed. Equity: ${self._equity:,.2f} | "
                            f"Trades today: {len(self._traded_today)}")
                self.log_event("day_summary",
                               equity=self._equity,
                               trades_today=len(self._traded_today))
                _send_discord(
                    f"Day Summary — {today}",
                    f"{'DRY RUN' if self.dry_run else 'LIVE'}",
                    color=0x9c27b0,
                    fields=[
                        {"name": "Equity", "value": f"${self._equity:,.2f}", "inline": True},
                        {"name": "Trades", "value": f"{len(self._traded_today)}", "inline": True},
                    ],
                )
                # Sleep until 6:55 AM next day
                next_open = datetime.combine(today + timedelta(days=1),
                                             time(6, 55), tzinfo=ET)
                sleep_secs = (next_open - now).total_seconds()
                sleep_secs = max(60, min(sleep_secs, 43200))  # cap at 12 hours
                logger.info(f"Sleeping {sleep_secs/3600:.1f}h until next pre-market")
                await asyncio.sleep(sleep_secs)
                continue

            # Between phases, short sleep
            await asyncio.sleep(self.SCAN_INTERVAL)

    async def _monitor_trade(self, trade: ActiveTrade, today: date):
        """Check current price, process closed bars, and update fib layers."""
        try:
            now = datetime.now(ET)
            bars = self.polygon.get_bars_1m(trade.ticker, str(today))
            if bars.empty:
                return
            if bars["timestamp"].dt.tz is None:
                bars["timestamp"] = bars["timestamp"].dt.tz_localize("US/Eastern")

            closed_rth = self._get_closed_rth_bars(bars, now)
            if closed_rth.empty:
                return

            last_seen = None
            if trade.last_fib_bar_time is not None:
                last_seen = pd.Timestamp(trade.last_fib_bar_time)
                if last_seen.tzinfo is None:
                    last_seen = last_seen.tz_localize("US/Eastern")
                else:
                    last_seen = last_seen.tz_convert("US/Eastern")
            new_bars = closed_rth if last_seen is None else closed_rth[closed_rth["timestamp"] > last_seen]

            for _, bar in new_bars.iterrows():
                exit_price = self.update_fib_layers(
                    trade,
                    float(bar["high"]),
                    float(bar["low"]),
                )
                trade.last_fib_bar_time = (bar["timestamp"].to_pydatetime()
                                           if hasattr(bar["timestamp"], "to_pydatetime")
                                           else bar["timestamp"])
                if exit_price is not None:
                    await self.execute_exit(trade, exit_price)
                    return

            if not self.dry_run:
                quote = self.tradier.get_quote(trade.ticker)
                current_last = float(quote.get("last", trade.entry_price))
                current_bid = float(quote.get("bid", 0) or 0)
                current_ask = float(quote.get("ask", 0) or 0)
            else:
                latest = closed_rth.iloc[-1]
                current_last = float(latest["close"])
                current_bid = current_last
                current_ask = current_last

            # Live last-trade safety: if price is currently below active stops, exit immediately.
            exit_price = self._apply_stop_hits(trade, current_last)
            if exit_price is not None:
                await self.execute_exit(trade, exit_price)
                return

            # Log tick for replay
            last_bar = closed_rth.iloc[-1]
            self.log_tick(
                trade,
                current_last,
                current_bid,
                current_ask,
                float(last_bar["high"]),
                float(last_bar["low"]),
            )

        except Exception as e:
            logger.warning(f"Monitor failed for {trade.ticker}: {e}")

    async def _scan_for_entries(self, today: date):
        """Scan candidates for ramp patterns."""
        if not self._candidates:
            return

        today_str = str(today)

        for candidate in self._candidates:
            if candidate.ticker in self._traded_today:
                continue

            try:
                # Fetch latest 1m bars
                bars = self.polygon.get_bars_1m(candidate.ticker, today_str)
                if bars.empty:
                    continue

                if bars["timestamp"].dt.tz is None:
                    bars["timestamp"] = bars["timestamp"].dt.tz_localize("US/Eastern")

                # Use only fully closed RTH bars for entry detection.
                rth = self._get_closed_rth_bars(bars, datetime.now(ET))
                if len(rth) < MIN_RAMP_CANDLES:
                    continue

                # Check for ramp
                ramp = self.detect_ramp(rth, candidate.ticker)
                if ramp is None:
                    continue

                # Only enter if the ramp just completed (within last 2 bars)
                bars_since_ramp = len(rth) - 1 - ramp.entry_idx
                if bars_since_ramp > 2:
                    continue  # Stale ramp, skip

                # Entry!
                logger.info(f"RAMP DETECTED: {candidate.ticker} | "
                            f"gap={candidate.gap_pct:.0f}% | "
                            f"entry=${ramp.entry_price:.4f} | "
                            f"SL=${ramp.stop_loss:.4f} | "
                            f"risk={ramp.risk_pct:.1f}% | "
                            f"vol={ramp.entry_volume:,}")

                trade = await self.execute_entry(ramp)
                if trade is not None:
                    break  # One entry at a time

            except Exception as e:
                logger.warning(f"Scan failed for {candidate.ticker}: {e}")

            # Small delay between ticker checks to avoid rate limiting
            await asyncio.sleep(0.5)


# ─── Entrypoint ─────────────────────────────────────────────────────────────

async def async_main(args=None, start_server: bool = True):
    """Entry point for standalone or entrypoint.py integration."""
    if not ENABLED:
        logger.info("Penny trader disabled (PENNY_ENABLED=false), exiting")
        # Keep task alive but idle so entrypoint.py doesn't restart
        while True:
            await asyncio.sleep(3600)

    dry_run = getattr(args, "dry_run", False) if args else False
    dry_run = dry_run or os.environ.get("PENNY_DRY_RUN", "").lower() == "true"

    tradier_key = os.environ.get("TRADIER_API_KEY", "")
    tradier_account = os.environ.get("TRADIER_ACCOUNT_ID", "")
    polygon_key = os.environ.get("POLYGON_API_KY") or os.environ.get("POLYGON_API_KEY", "")

    if not dry_run and (not tradier_key or not tradier_account):
        logger.error("TRADIER_API_KEY and TRADIER_ACCOUNT_ID required for live trading — idling")
        while True:
            await asyncio.sleep(3600)

    if not polygon_key:
        logger.error("POLYGON_API_KEY required for gapper scanning — idling")
        while True:
            await asyncio.sleep(3600)

    trader = PennyLiveTrader(
        tradier_api_key=tradier_key,
        tradier_account_id=tradier_account,
        polygon_api_key=polygon_key,
        dry_run=dry_run,
    )

    await trader.run_forever()


def main():
    parser = argparse.ArgumentParser(description="Penny Gapper Live Trader")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run in dry-run mode (no real orders)")
    args = parser.parse_args()
    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        logger.info("Shutting down...")


if __name__ == "__main__":
    main()
