"""Technical analysis alpha model — trend, momentum and oscillators from daily bars.

Six classic indicators, each scored in [-1, +1] and blended with fixed
weights into one conviction:

    trend      (30%)  close vs SMA50 vs SMA200 — the 50/200 "golden/death cross"
    momentum   (25%)  3- and 6-month total return
    macd       (15%)  MACD(12, 26, 9) histogram, as a share of price
    rsi        (10%)  RSI(14); only the extremes (<30 oversold, >70 overbought) count
    bollinger  (10%)  %B of Bollinger(20, 2); only closes outside the bands count
    volume     (10%)  share of the last 20 sessions' volume traded on up days

Trend and momentum follow the move; RSI and Bollinger fade it only at the
extremes, so a steady uptrend is not punished for being an uptrend.

The model also reports price levels for a human reader — 20-day support and
resistance, ATR(14) and a 2×ATR stop — in ``metadata["levels"]``. They do not
affect the conviction.

Pure math over prices (no LLM, no fundamentals): it works with any
DataClient, including the keyless YFinanceClient.
"""

from __future__ import annotations

from datetime import date as _date
from datetime import timedelta

import numpy as np
import pandas as pd

from hedge_fund.data.protocol import DataClient
from hedge_fund.models import Signal
from hedge_fund.signals.base import QuantModel

WEIGHTS: dict[str, float] = {
    "trend": 0.30,
    "momentum": 0.25,
    "macd": 0.15,
    "rsi": 0.10,
    "bollinger": 0.10,
    "volume": 0.10,
}
MIN_BARS = 60          # below this the model abstains
LOOKBACK_DAYS = 420    # calendar days fetched: ~290 sessions, enough for SMA200


class TechnicalModel(QuantModel):
    """Blend of trend, momentum, MACD, RSI, Bollinger and volume signals."""

    investment_approach = "long_short"
    horizon_days = 20  # technical views are about the next month, not the next year

    @property
    def name(self) -> str:
        return "technical"

    def predict(self, ticker: str, date: str, data_client: DataClient) -> Signal:
        end = date[:10]
        start = (_date.fromisoformat(end) - timedelta(days=LOOKBACK_DAYS)).isoformat()
        bars = data_client.get_prices(ticker, start, end)
        bars = [b for b in bars if b.time[:10] <= end]  # no lookahead, whatever the provider returns
        if len(bars) < MIN_BARS:
            return Signal(
                model_name=self.name, ticker=ticker, date=date, value=0.0,
                reasoning=f"only {len(bars)} daily bars (need {MIN_BARS})",
                metadata={"abstained": True},
            )

        frame = pd.DataFrame([b.model_dump() for b in bars])
        indicators = compute_indicators(frame)
        components = score_indicators(indicators)
        value = self._normalize_to_signal(sum(WEIGHTS[k] * v for k, v in components.items()))
        return Signal(
            model_name=self.name,
            ticker=ticker,
            date=date,
            value=round(value, 4),
            reasoning=_explain(indicators, components),
            components={k: round(v, 4) for k, v in components.items()},
            metadata={"indicators": indicators, "levels": _levels(frame, indicators)},
        )


# ---------------------------------------------------------------------------
# Indicators — plain functions so they can be tested and reused
# ---------------------------------------------------------------------------

def compute_indicators(frame: pd.DataFrame) -> dict[str, float | None]:
    """Latest indicator values from an OHLCV frame (oldest row first)."""
    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    volume = frame["volume"].astype(float)
    last = float(close.iloc[-1])

    def sma(n: int) -> float | None:
        return float(close.rolling(n).mean().iloc[-1]) if len(close) >= n else None

    def ret(n: int) -> float | None:
        return float(last / close.iloc[-1 - n] - 1) if len(close) > n else None

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    mid = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    upper, lower = mid + 2 * std, mid - 2 * std
    band = float(upper.iloc[-1] - lower.iloc[-1])
    pct_b = float((last - lower.iloc[-1]) / band) if band > 0 else 0.5

    recent = frame.tail(21)
    change = recent["close"].astype(float).diff().iloc[1:]
    vol = recent["volume"].astype(float).iloc[1:]
    total = float(vol.sum())
    up_share = float(vol[change > 0].sum() / total) if total > 0 else 0.5

    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)

    return {
        "close": last,
        "sma20": sma(20),
        "sma50": sma(50),
        "sma200": sma(200),
        "return_1m": ret(21),
        "return_3m": ret(63),
        "return_6m": ret(126),
        "rsi14": QuantModel._compute_rsi(close, 14),
        "macd": float(macd.iloc[-1]),
        "macd_signal": float(signal.iloc[-1]),
        "macd_hist": float(hist.iloc[-1]),
        "macd_hist_prev": float(hist.iloc[-2]),
        "bb_upper": float(upper.iloc[-1]),
        "bb_lower": float(lower.iloc[-1]),
        "bb_pct_b": pct_b,
        "up_volume_share": up_share,
        "volume_ratio": float(volume.iloc[-1] / volume.tail(20).mean()) if volume.tail(20).mean() > 0 else None,
        "atr14": float(true_range.rolling(14).mean().iloc[-1]),
        "high_20d": float(high.tail(20).max()),
        "low_20d": float(low.tail(20).min()),
        "high_52w": float(high.tail(252).max()),
        "low_52w": float(low.tail(252).min()),
    }


def score_indicators(ind: dict[str, float | None]) -> dict[str, float]:
    """Each indicator mapped to [-1, +1]; positive is bullish."""
    close = ind["close"]
    t = np.tanh

    # Trend: where the price sits against the 50-day, and the 50 against the 200.
    if ind["sma200"] is not None:
        trend = 0.5 * t((close / ind["sma50"] - 1) * 10) + 0.5 * t((ind["sma50"] / ind["sma200"] - 1) * 10)
    else:
        trend = t((close / ind["sma50"] - 1) * 10)

    rets = [r for r in (ind["return_3m"], ind["return_6m"]) if r is not None]
    momentum = float(np.mean([t(r * 3) for r in rets])) if rets else 0.0

    # MACD histogram in % of price; a rising histogram adds conviction.
    hist_pct = ind["macd_hist"] / close * 100
    rising = 0.25 if ind["macd_hist"] > ind["macd_hist_prev"] else -0.25
    macd = float(np.clip(t(hist_pct * 2) + rising, -1, 1))

    rsi_v = ind["rsi14"]
    rsi = -(rsi_v - 70) / 20 if rsi_v > 70 else (30 - rsi_v) / 20 if rsi_v < 30 else 0.0

    pb = ind["bb_pct_b"]
    bollinger = -min(1.0, 0.5 + (pb - 1) * 2) if pb > 1 else min(1.0, 0.5 - pb * 2) if pb < 0 else 0.0

    volume = (ind["up_volume_share"] - 0.5) * 2

    return {
        "trend": float(trend),
        "momentum": float(momentum),
        "macd": float(macd),
        "rsi": float(np.clip(rsi, -1, 1)),
        "bollinger": float(bollinger),
        "volume": float(volume),
    }


def _levels(frame: pd.DataFrame, ind: dict[str, float | None]) -> dict[str, float]:
    close, atr = ind["close"], ind["atr14"]
    return {
        "support_20d": round(ind["low_20d"], 2),
        "resistance_20d": round(ind["high_20d"], 2),
        "low_52w": round(ind["low_52w"], 2),
        "high_52w": round(ind["high_52w"], 2),
        "atr14": round(atr, 2),
        "stop_long": round(close - 2 * atr, 2),
        "stop_short": round(close + 2 * atr, 2),
    }


def _explain(ind: dict[str, float | None], comp: dict[str, float]) -> str:
    close = ind["close"]
    parts = []
    if ind["sma200"] is not None:
        cross = "golden cross (SMA50 > SMA200)" if ind["sma50"] > ind["sma200"] else "death cross (SMA50 < SMA200)"
        side = "above" if close > ind["sma50"] else "below"
        parts.append(f"close {close:.2f} is {side} SMA50 {ind['sma50']:.2f}; {cross}")
    else:
        parts.append(f"close {close:.2f} vs SMA50 {ind['sma50']:.2f} (under 200 bars: no SMA200)")
    if ind["return_3m"] is not None:
        six = f", 6m {ind['return_6m']:+.1%}" if ind["return_6m"] is not None else ""
        parts.append(f"momentum 3m {ind['return_3m']:+.1%}{six}")
    parts.append(f"RSI14 {ind['rsi14']:.0f}")
    parts.append(f"MACD histogram {'positive' if ind['macd_hist'] > 0 else 'negative'} and "
                 f"{'rising' if ind['macd_hist'] > ind['macd_hist_prev'] else 'falling'}")
    parts.append(f"Bollinger %B {ind['bb_pct_b']:.2f}")
    parts.append(f"{ind['up_volume_share']:.0%} of 20-day volume on up days")
    strongest = max(comp, key=lambda k: abs(comp[k]))
    parts.append(f"strongest component: {strongest} ({comp[strongest]:+.2f})")
    return "; ".join(parts) + "."
