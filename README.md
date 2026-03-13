# Equity Strategies

Daily and swing trading strategies for equities — mean reversion, gap fills, and penny stock gappers. Backtested on Polygon.io daily/intraday data.

## Strategies

### `mean_reversion/` — Statistical Mean Reversion

Three complementary approaches to daily mean reversion on liquid equities:

- **Pairs cointegration** — Engle-Granger cointegration test → z-score spread trading with dynamic hedge ratios
- **RSI(2) extremes** — Short-term RSI oversold/overbought reversals
- **Bollinger Band + RSI bounces** — BB squeeze entries confirmed by RSI divergence

Uses Polygon daily bars across a broad liquid equity universe. Tests both long and short sides.

### `swing_gap_fill/` — Daily Gap Fill Fade

Exploits the ~90% daily gap fill rate on QQQ and large-cap stocks/ETFs. Enters at ~95% fill level expecting a rebound to the prior close.

- **Gap-up fill** → long at fill level, stop at prior-day low
- **Gap-down fill** → short at fill level, stop at prior-day high
- Includes pessimistic backtest variant (conservative fill assumptions), multi-day holding analysis, and an options candidate screener for leveraged gap-fill plays

### `penny_gapper/` — Penny Stock Gap Pullback

Two-mode intraday strategy on 1-minute penny stock bars:

- **Aggressive mode** — buys the close of the Nth consecutive green candle after a gap-up
- **Pullback mode** — waits for a retracement before re-entering in the gap direction

Signals from Polygon 1m intraday data, RTH 9:30–16:00 ET. Includes gap size filtering and volume confirmation.

## Setup

```bash
export POLYGON_API_KEY=your_key
python swing_gap_fill/gap_fill_pessimistic_backtest.py
```

## Stack

- Python 3.11+
- pandas, numpy, matplotlib, scipy, statsmodels
- scikit-learn
- Polygon.io REST API
