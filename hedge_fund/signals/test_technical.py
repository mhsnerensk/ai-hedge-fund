"""TechnicalModel tests — synthetic price paths, no network."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from hedge_fund.data.models import Price
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, get_horizon_days, get_investment_approach
from hedge_fund.signals.technical import compute_indicators, score_indicators, TechnicalModel, WEIGHTS

AS_OF = "2025-06-30"


def _bars(closes, *, end=AS_OF, volume=1_000_000, up_volume=None):
    """Daily bars ending on *end*, one per calendar day (weekends do not matter here)."""
    last = date.fromisoformat(end)
    bars = []
    for i, c in enumerate(closes):
        day = last - timedelta(days=len(closes) - 1 - i)
        vol = volume
        if up_volume is not None and i and c > closes[i - 1]:
            vol = up_volume
        bars.append(Price(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=vol, time=day.isoformat()))
    return bars


class PriceClient:
    def __init__(self, bars):
        self._bars = bars
        self.calls = []

    def get_prices(self, ticker, start_date, end_date, **kwargs):
        self.calls.append((start_date, end_date))
        return self._bars


def _frame(bars):
    return pd.DataFrame([b.model_dump() for b in bars])


def test_registered_with_static_profile():
    assert ALPHA_MODEL_REGISTRY["technical"] is TechnicalModel
    assert get_investment_approach("technical") == "long_short"
    assert get_horizon_days("technical") == 20
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_steady_uptrend_is_bullish():
    # A noisy climb: up most days, so trend, momentum and volume all agree.
    rng = np.random.default_rng(0)
    closes = list(100 * np.cumprod(1 + 0.002 + rng.normal(0, 0.004, 300)))
    signal = TechnicalModel().predict("UP", AS_OF, PriceClient(_bars(closes)))
    assert signal.value > 0.3
    assert signal.components["trend"] > 0.5 and signal.components["momentum"] > 0.3
    assert "golden cross" in signal.reasoning
    levels = signal.metadata["levels"]
    assert levels["stop_long"] < signal.metadata["indicators"]["close"] < levels["stop_short"]


def test_steady_downtrend_is_bearish():
    rng = np.random.default_rng(1)
    closes = list(100 * np.cumprod(1 - 0.002 + rng.normal(0, 0.004, 300)))
    signal = TechnicalModel().predict("DOWN", AS_OF, PriceClient(_bars(closes)))
    assert signal.value < -0.2
    assert signal.components["trend"] < -0.5 and signal.components["momentum"] < -0.3
    assert "death cross" in signal.reasoning


def test_too_few_bars_abstains():
    signal = TechnicalModel().predict("NEW", AS_OF, PriceClient(_bars([10.0] * 30)))
    assert signal.value == 0.0 and signal.metadata["abstained"] is True


def test_without_200_bars_trend_uses_the_50_day_only():
    closes = list(np.linspace(100, 130, 120))
    signal = TechnicalModel().predict("YOUNG", AS_OF, PriceClient(_bars(closes)))
    assert signal.metadata["indicators"]["sma200"] is None
    assert signal.components["trend"] > 0
    assert "no SMA200" in signal.reasoning


def test_bars_after_the_as_of_date_are_ignored():
    closes = list(np.linspace(100, 150, 250))
    bars = _bars(closes)
    # A provider that over-delivers must not leak a crash after the as-of date.
    future = [Price(open=10, high=10, low=10, close=10, volume=1, time="2025-07-0" + str(d)) for d in range(1, 6)]
    signal = TechnicalModel().predict("X", AS_OF, PriceClient(bars + future))
    assert signal.metadata["indicators"]["close"] == pytest.approx(150)


def test_fetches_enough_history_for_sma200():
    client = PriceClient(_bars([100.0] * 300))
    TechnicalModel().predict("X", AS_OF, client)
    start, end = client.calls[0]
    assert end == AS_OF
    assert (date.fromisoformat(end) - date.fromisoformat(start)).days >= 290


def test_rsi_and_bollinger_fade_only_the_extremes():
    calm = score_indicators(compute_indicators(_frame(_bars(list(100 + np.sin(np.arange(300) / 5)) ))))
    assert calm["rsi"] == 0.0 and calm["bollinger"] == 0.0

    # Flat, then a one-day jump: overbought RSI and a close above the upper band.
    # (A steady climb drags the band up with it; a jump outruns it.)
    spike = [100.0] * 299 + [108.0]
    scores = score_indicators(compute_indicators(_frame(_bars(spike))))
    assert scores["rsi"] < 0 and scores["bollinger"] < 0
    crash = [100.0] * 299 + [92.0]
    scores = score_indicators(compute_indicators(_frame(_bars(crash))))
    assert scores["rsi"] > 0 and scores["bollinger"] > 0


def test_volume_on_up_days_is_bullish():
    rng = np.random.default_rng(2)
    closes = list(100 + rng.normal(0, 1, 300))
    heavy_up = compute_indicators(_frame(_bars(closes, volume=1_000, up_volume=5_000)))
    assert heavy_up["up_volume_share"] > 0.7
    assert score_indicators(heavy_up)["volume"] > 0.4


def test_every_component_is_bounded():
    rng = np.random.default_rng(3)
    for seed in range(5):
        closes = list(50 * np.cumprod(1 + rng.normal(0, 0.05, 300)))
        signal = TechnicalModel().predict("WILD", AS_OF, PriceClient(_bars(closes)))
        assert -1 <= signal.value <= 1
        assert all(-1 <= v <= 1 for v in signal.components.values())
