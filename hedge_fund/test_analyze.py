"""Single-ticker analysis tests — fake analysts and data, no network or LLM."""

import json

import pytest
from rich.console import Console

from hedge_fund.analyze import analyze, build_analysts, has_view, recommendation_for
from hedge_fund.analyze_view import render
from hedge_fund.llm import PromptCache
from hedge_fund.models import Signal
from hedge_fund.signals import BuffettAgent, TechnicalModel
from hedge_fund.signals.test_llm_agents import BULLISH, FakeLLM
from hedge_fund.signals.test_technical import _bars, PriceClient


class Fixed:
    """An analyst with a canned view."""

    def __init__(self, name, value, reasoning="because", abstained=False):
        self.name, self._value, self._reasoning, self._abstained = name, value, reasoning, abstained

    def predict(self, ticker, date, data_client):
        meta = {"abstained": True} if self._abstained else {}
        return Signal(model_name=self.name, ticker=ticker, date=date, value=self._value,
                      reasoning=self._reasoning, metadata=meta)


class Broken:
    name = "broken"

    def predict(self, ticker, date, data_client):
        raise RuntimeError("provider down")


@pytest.mark.parametrize("score,label", [
    (0.9, "STRONG_BUY"), (0.5, "STRONG_BUY"), (0.3, "BUY"), (0.2, "BUY"), (0.0, "HOLD"),
    (-0.19, "HOLD"), (-0.2, "SELL"), (-0.49, "SELL"), (-0.5, "STRONG_SELL"), (-1, "STRONG_SELL"),
])
def test_recommendation_thresholds(score, label):
    assert recommendation_for(score) == label


def test_technical_and_fundamental_groups_weigh_equally():
    # One technical view against three fundamental ones: groups average first.
    result = analyze("AAPL", "2025-06-30", None, [
        Fixed("technical", 0.8), Fixed("buffett", -0.2), Fixed("graham", -0.2), Fixed("lynch", -0.2),
    ])
    assert result.technical_score == pytest.approx(0.8)
    assert result.fundamental_score == pytest.approx(-0.2)
    assert result.score == pytest.approx(0.3)
    assert result.recommendation == "BUY"
    assert result.conflicting  # both strong enough, opposite signs


def test_no_views_mean_no_recommendation():
    result = analyze("AAPL", "2025-06-30", None, [
        Fixed("technical", 0.0, abstained=True), Fixed("pead", 0.0, reasoning=None),
    ])
    assert result.score is None and result.recommendation is None


def test_pead_between_earnings_does_not_dilute_the_blend():
    neutral_pead = Signal(model_name="pead", ticker="X", date="d", value=0.0)
    assert not has_view(neutral_pead)
    result = analyze("X", "2025-06-30", None, [Fixed("technical", 0.6), Fixed("pead", 0.0, reasoning=None), Fixed("buffett", 0.4)])
    assert result.fundamental_score == pytest.approx(0.4)


def test_a_broken_analyst_is_reported_not_fatal():
    result = analyze("X", "2025-06-30", None, [Fixed("technical", 0.5), Broken()])
    assert result.recommendation == "STRONG_BUY"
    assert "provider down" in result.skipped["broken"]
    assert [s.model_name for s in result.signals] == ["technical"]


def test_llm_agents_without_a_key_are_skipped(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "HEDGE_FUND_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    analysts, skipped = build_analysts(["technical", "buffett"])
    assert [a.name for a in analysts] == ["technical"]
    assert "ANTHROPIC_API_KEY" in skipped["buffett"]
    with pytest.raises(ValueError, match="unknown analyst"):
        build_analysts(["astrology"])


def test_end_to_end_with_real_models_and_a_fake_llm(tmp_path):
    bullish = json.dumps({"signal": "bullish", "confidence": 80, "reasoning": "durable moat"})
    import numpy as np
    closes = list(np.linspace(100, 160, 300))

    class Client(PriceClient):
        def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
            from hedge_fund.features.test_snapshot import _history
            return _history()

        def get_company_facts(self, ticker):
            return None

    buffett = BuffettAgent(llm=FakeLLM(bullish), cache=PromptCache(tmp_path / "llm"))
    result = analyze("AAPL", "2025-06-30", Client(_bars(closes)), [TechnicalModel(), buffett])
    assert result.fundamental_score == pytest.approx(0.8)
    assert result.technical_score > 0
    assert result.recommendation in ("BUY", "STRONG_BUY")
    payload = json.loads(json.dumps(result.to_dict(), default=str))
    assert {s["model_name"] for s in payload["signals"]} == {"technical", "buffett"}


@pytest.mark.parametrize("lang,expect", [("tr", "AL"), ("en", "BUY")])
def test_report_renders_in_both_languages(lang, expect):
    import numpy as np
    closes = list(100 * np.cumprod(1 + np.full(300, 0.001)))
    result = analyze("AAPL", "2025-06-30", PriceClient(_bars(closes)), [TechnicalModel(), Fixed("pead", 0.0, reasoning=None)],
                     skipped={"buffett": "ANTHROPIC_API_KEY not found"})
    console = Console(record=True, width=140)
    console.print(render(result, lang))
    text = console.export_text()
    assert expect in text and "AAPL" in text
    assert "ANTHROPIC_API_KEY" in text
    if lang == "tr":
        assert "Fiyat" in text and "yatırım tavsiyesi değildir" in text


# ---------------------------------------------------------------------------
# Reasoning language
# ---------------------------------------------------------------------------

class RecordingLLM(FakeLLM):
    """FakeLLM that keeps the system prompts it was sent."""

    def __init__(self, response):
        super().__init__(response)
        self.systems = []

    def complete(self, system, user):
        self.systems.append(system)
        return super().complete(system, user)


class MetricsClient(PriceClient):
    def __init__(self):
        super().__init__([])

    def get_financial_metrics(self, ticker, end_date, period="ttm", limit=10):
        from hedge_fund.features.test_snapshot import _history
        return _history()

    def get_company_facts(self, ticker):
        return None


_NEUTRAL_TR = json.dumps({"signal": "neutral", "confidence": 55, "reasoning": "Harika bir şirket ama fiyat yüksek."})


def test_turkish_reasoning_is_asked_for_in_the_system_prompt(tmp_path):
    llm = RecordingLLM(_NEUTRAL_TR)
    signal = BuffettAgent(llm=llm, cache=PromptCache(tmp_path), language="tr").predict("AAPL", "2025-06-30", MetricsClient())
    assert "in Turkish" in llm.systems[0]
    assert '"signal" value (bullish / neutral / bearish) in English' in llm.systems[0]
    assert signal.reasoning == "Harika bir şirket ama fiyat yüksek."
    assert signal.metadata["signal"] == "neutral" and signal.metadata["confidence"] == 55


def test_english_prompts_are_unchanged_so_their_cache_still_hits(tmp_path):
    default, english = RecordingLLM(BULLISH), RecordingLLM(BULLISH)
    BuffettAgent(llm=default, cache=PromptCache(tmp_path / "a")).predict("AAPL", "2025-06-30", MetricsClient())
    BuffettAgent(llm=english, cache=PromptCache(tmp_path / "b"), language="en").predict("AAPL", "2025-06-30", MetricsClient())
    assert default.systems == english.systems == [BuffettAgent(llm=default).get_system_prompt()]


def test_a_language_change_is_a_new_prompt_not_a_stale_cache_hit(tmp_path):
    cache = PromptCache(tmp_path)
    english, turkish = RecordingLLM(BULLISH), RecordingLLM(_NEUTRAL_TR)
    BuffettAgent(llm=english, cache=cache).predict("AAPL", "2025-06-30", MetricsClient())
    signal = BuffettAgent(llm=turkish, cache=cache, language="tr").predict("AAPL", "2025-06-30", MetricsClient())
    assert turkish.calls == 1 and signal.metadata["cached"] is False


def test_unknown_language_is_refused():
    with pytest.raises(ValueError, match="unsupported reasoning language"):
        BuffettAgent(llm=FakeLLM(), language="klingon")


def test_build_analysts_passes_the_language_to_llm_agents(monkeypatch):
    monkeypatch.delenv("HEDGE_FUND_LLM_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    analysts, skipped = build_analysts(["technical", "buffett"], language="tr")
    assert not skipped
    assert analysts[1]._language == "Turkish"


# ---------------------------------------------------------------------------
# Report: each persona's own call and confidence, technical first
# ---------------------------------------------------------------------------

def _persona(name, call, confidence, value):
    return Signal(model_name=name, ticker="AAPL", date="d", value=value, reasoning="r",
                  metadata={"signal": call, "confidence": confidence})


def test_report_shows_each_personas_call_with_its_confidence_and_technical_first():
    from hedge_fund.analyze import Analysis
    analysis = Analysis(
        ticker="AAPL", date="2025-06-30",
        signals=[
            Signal(model_name="pead", ticker="AAPL", date="d", value=0.0),
            _persona("munger", "neutral", 55, 0.0),
            _persona("lynch", "bullish", 15, 0.15),  # bullish, even though the score is small
            Signal(model_name="technical", ticker="AAPL", date="d", value=0.3, reasoning="x",
                   components={}, metadata={"abstained": True}),
        ],
        technical_score=None, fundamental_score=0.075, score=0.075, recommendation="HOLD", conflicting=False,
    )
    console = Console(record=True, width=160)
    console.print(render(analysis, "tr"))
    text = console.export_text()
    assert "nötr · %55" in text and "olumlu · %15" in text
    rows = [line for line in text.splitlines() if line.startswith("│ ")]
    order = [next(n for n in ("Teknik analiz", "Bilanço", "Charlie Munger", "Peter Lynch") if n in r) for r in rows
             if any(n in r for n in ("Teknik analiz", "Bilanço", "Charlie Munger", "Peter Lynch"))]
    assert order == ["Teknik analiz", "Bilanço", "Charlie Munger", "Peter Lynch"]


def test_agents_built_for_analysis_send_ratios_as_percentages(tmp_path, monkeypatch):
    class RecordingUser(FakeLLM):
        users = []

        def complete(self, system, user):
            self.users.append(user)
            return super().complete(system, user)

    llm = RecordingUser(BULLISH)
    BuffettAgent(llm=llm, cache=PromptCache(tmp_path), percent_ratios=True).predict("AAPL", "2025-06-30", MetricsClient())
    assert "ROE avg: 20.0%" in llm.users[0]

    monkeypatch.delenv("HEDGE_FUND_LLM_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    analysts, _ = build_analysts(["buffett"], language="tr")
    assert analysts[0]._percent_ratios is True
