"""Single-ticker analysis: every analyst's view on one stock, blended into a call.

    aihf analyze AAPL
    aihf analyze NVDA --analysts technical,buffett --json

Unlike a backtest or a paper fund there is no mandate, no book and no sizing:
each analyst forms its view as of the latest completed session, the views
are grouped into technical and fundamental, and the two groups are averaged
into one conviction in [-1, +1], read as a five-step recommendation.

Educational use only — this is not investment advice.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from hedge_fund.data.protocol import DataClient
from hedge_fund.models import Signal
from hedge_fund.signals import ALPHA_MODEL_REGISTRY, LLMAgent

TECHNICAL = ("technical",)
DEFAULT_QUANT = ("technical", "pead")

# Conviction needed for a call, symmetric around zero: |score| >= STRONG is a
# strong call, >= ACT a call, anything closer to zero is HOLD.
STRONG, ACT = 0.5, 0.2


@dataclass
class Analysis:
    ticker: str
    date: str
    signals: list[Signal]
    technical_score: float | None
    fundamental_score: float | None
    score: float | None
    recommendation: str | None
    conflicting: bool
    skipped: dict[str, str] = field(default_factory=dict)  # analyst -> why it did not run

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "date": self.date,
            "recommendation": self.recommendation,
            "score": self.score,
            "technical_score": self.technical_score,
            "fundamental_score": self.fundamental_score,
            "conflicting": self.conflicting,
            "signals": [s.model_dump() for s in self.signals],
            "skipped": self.skipped,
        }


def recommendation_for(score: float) -> str:
    if score >= STRONG:
        return "STRONG_BUY"
    if score >= ACT:
        return "BUY"
    if score <= -STRONG:
        return "STRONG_SELL"
    if score <= -ACT:
        return "SELL"
    return "HOLD"


def has_view(signal: Signal) -> bool:
    """An abstention or a model with nothing to say (PEAD between earnings) is no view."""
    if signal.metadata.get("abstained"):
        return False
    return not (signal.value == 0.0 and not signal.reasoning)


def build_analysts(names: list[str], llm_model: str | None = None, language: str = "en") -> tuple[list, dict[str, str]]:
    """Construct the named analysts; LLM agents that cannot get a client are skipped with the reason.

    *language* is the language the LLM agents write their reasoning in (see
    LLMAgent's REASONING_LANGUAGES); quant models have no free text to translate.
    """
    analysts, skipped = [], {}
    for name in names:
        cls = ALPHA_MODEL_REGISTRY.get(name)
        if cls is None:
            raise ValueError(f"unknown analyst {name!r}; available: {', '.join(sorted(ALPHA_MODEL_REGISTRY))}")
        if issubclass(cls, LLMAgent):
            try:
                from hedge_fund.llm import make_llm
                analysts.append(cls(llm=make_llm(llm_model), language=language, percent_ratios=True))
            except Exception as exc:  # missing key, unsupported provider
                skipped[name] = str(exc)
        else:
            analysts.append(cls())
    return analysts, skipped


def analyze(ticker: str, date: str, data_client: DataClient, analysts: list, skipped: dict[str, str] | None = None) -> Analysis:
    """Run every analyst on *ticker* as of *date* and blend the views."""
    skipped = dict(skipped or {})

    def run(analyst) -> Signal | None:
        try:
            return analyst.predict(ticker, date, data_client)
        except Exception as exc:  # one broken analyst must not sink the report
            skipped[analyst.name] = f"{type(exc).__name__}: {exc}"
            return None

    # LLM calls dominate the wall clock, so analysts run side by side.
    with ThreadPoolExecutor(max_workers=max(1, len(analysts))) as pool:
        results = list(pool.map(run, analysts))
    signals = [s for s in results if s is not None]

    with_view = [s for s in signals if has_view(s)]
    tech = [s.value for s in with_view if s.model_name in TECHNICAL]
    fund = [s.value for s in with_view if s.model_name not in TECHNICAL]
    technical_score = sum(tech) / len(tech) if tech else None
    fundamental_score = sum(fund) / len(fund) if fund else None
    groups = [g for g in (technical_score, fundamental_score) if g is not None]
    score = round(sum(groups) / len(groups), 4) if groups else None
    conflicting = (technical_score is not None and fundamental_score is not None
                   and abs(technical_score) >= 0.2 and abs(fundamental_score) >= 0.2
                   and (technical_score > 0) != (fundamental_score > 0))
    return Analysis(
        ticker=ticker,
        date=date,
        signals=signals,
        technical_score=round(technical_score, 4) if technical_score is not None else None,
        fundamental_score=round(fundamental_score, 4) if fundamental_score is not None else None,
        score=score,
        recommendation=recommendation_for(score) if score is not None else None,
        conflicting=conflicting,
        skipped=skipped,
    )
