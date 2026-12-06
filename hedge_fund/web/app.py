"""Web interface for single-ticker analysis: one page and one JSON endpoint.

    aihf web                      # http://127.0.0.1:8000 on this computer only
    aihf web --host 0.0.0.0       # reachable from other devices (set a password)

GET /api/analyze?ticker=AAPL&llm=true&lang=tr runs the same analysis as
`aihf analyze` and adds what a browser needs to draw it: display labels,
each analyst's call and confidence, and a year of prices with SMA50/200.

Set AIHF_WEB_PASSWORD to require HTTP Basic auth (any user name, that
password) on every request — required before exposing the server beyond
this computer, since every LLM analysis spends the owner's API credit.

Educational use only — not investment advice.
"""

from __future__ import annotations

import base64
import os
import re
import secrets
from datetime import date as _date
from datetime import timedelta
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from hedge_fund.analyze import Analysis, analyze, build_analysts, DEFAULT_QUANT, has_view
from hedge_fund.analyze_view import LABELS, technical_reasoning_tr
from hedge_fund.data.protocol import DataClient
from hedge_fund.data.sessions import completed_through
from hedge_fund.signals import ALPHA_MODEL_REGISTRY

STATIC = Path(__file__).resolve().parent / "static"
TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
CHART_DAYS = 700  # calendar days fetched: a year shown, plus ~200 sessions of SMA200 warm-up before it
PASSWORD_ENV = "AIHF_WEB_PASSWORD"


def _default_client() -> DataClient:
    from hedge_fund.data.yfinance_client import YFinanceClient
    return YFinanceClient()


def create_app(
    client_factory: Callable[[], DataClient] = _default_client,
    analysts_factory: Callable[..., tuple[list, dict[str, str]]] = build_analysts,
    password: str | None = None,
) -> FastAPI:
    """Build the app. The factories are seams for tests; production uses yfinance and the registry."""
    password = password if password is not None else os.environ.get(PASSWORD_ENV) or None
    app = FastAPI(title="AI Hedge Fund", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def basic_auth(request: Request, call_next):
        if password and not _authorized(request.headers.get("authorization"), password):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="aihf"'})
        return await call_next(request)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/analyze")
    def analyze_endpoint(
        ticker: str = Query(..., description="US ticker, e.g. AAPL"),
        llm: bool = Query(True, description="include the LLM investor personas (spends API credit)"),
        lang: str = Query("tr", pattern="^(tr|en)$"),
    ) -> JSONResponse:
        # A sync endpoint: FastAPI runs it in a worker thread, so one slow
        # LLM analysis does not block the page or another request.
        symbol = ticker.strip().upper()
        if not TICKER.match(symbol):
            raise HTTPException(400, _msg(lang, "bad_ticker"))
        names = list(ALPHA_MODEL_REGISTRY) if llm else list(DEFAULT_QUANT)
        analysts, skipped = analysts_factory(names, None, language=lang)
        as_of = completed_through()
        client = client_factory()
        try:
            start = (_date.fromisoformat(as_of) - timedelta(days=CHART_DAYS)).isoformat()
            bars = client.get_prices(symbol, start, as_of)
            if not bars:
                raise HTTPException(404, _msg(lang, "not_found").format(ticker=symbol))
            result = analyze(symbol, as_of, client, analysts, skipped)
            facts = _safe(lambda: client.get_company_facts(symbol))
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        return JSONResponse(payload(result, bars, lang, company=facts.name if facts else None))

    return app


def payload(result: Analysis, bars: list, lang: str, company: str | None = None) -> dict:
    """The analysis as the page draws it: labels resolved, analysts in display order."""
    L = LABELS[lang]
    order = {"technical": 0, "pead": 1}
    analysts = []
    for s in sorted(result.signals, key=lambda s: order.get(s.model_name, 2)):
        view = has_view(s)
        call = s.metadata.get("signal")
        if view and call is None:
            call = "bullish" if s.value >= 0.2 else "bearish" if s.value <= -0.2 else "neutral"
        reasoning = s.reasoning or ""
        if s.model_name == "technical" and view and lang == "tr":
            reasoning = technical_reasoning_tr(s.metadata["indicators"], s.components)
        elif s.model_name == "pead" and not view:
            reasoning = s.reasoning or L["pead_none"]
        analysts.append({
            "name": s.model_name,
            "label": L["analysts"].get(s.model_name, s.model_name.title()),
            "has_view": view,
            "call": call if view else None,
            "call_label": L[call] if view else L["abstained"],
            "confidence": s.metadata.get("confidence"),
            "score": s.value if view else None,
            "reasoning": reasoning,
        })

    tech = next((s for s in result.signals if s.model_name == "technical" and has_view(s)), None)
    technical = None
    if tech is not None:
        technical = {
            "components": [
                {"key": k, "label": label, "score": tech.components.get(k)}
                for k, label in L["components"].items()
            ],
            "indicators": tech.metadata["indicators"],
            "levels": [
                {"key": k, "label": label, "value": tech.metadata["levels"][k]}
                for k, label in L["level_names"].items()
            ],
        }

    return {
        "ticker": result.ticker,
        "company": company,
        "date": result.date,
        "recommendation": result.recommendation,
        "recommendation_label": L[result.recommendation] if result.recommendation else L["no_view"],
        "score": result.score,
        "technical_score": result.technical_score,
        "fundamental_score": result.fundamental_score,
        "conflicting": result.conflicting,
        "conflict_message": L["conflict"] if result.conflicting else None,
        "analysts": analysts,
        "technical": technical,
        "skipped": [{"name": n, "label": L["analysts"].get(n, n), "reason": why} for n, why in result.skipped.items()],
        "chart": chart_series(bars),
        "disclaimer": L["disclaimer"],
    }


def chart_series(bars: list, shown_days: int = 365) -> dict:
    """Daily candles and SMA50/200 for the last *shown_days*, warm-up bars dropped."""
    closes = [b.close for b in bars]

    def sma(n: int) -> list[float | None]:
        out, total = [], 0.0
        for i, c in enumerate(closes):
            total += c
            if i >= n:
                total -= closes[i - n]
            out.append(round(total / n, 4) if i >= n - 1 else None)
        return out

    sma50, sma200 = sma(50), sma(200)
    cutoff = (_date.fromisoformat(bars[-1].time[:10]) - timedelta(days=shown_days)).isoformat() if bars else ""
    candles, s50, s200 = [], [], []
    for b, a, c in zip(bars, sma50, sma200):
        day = b.time[:10]
        if day < cutoff:
            continue
        candles.append({"time": day, "open": b.open, "high": b.high, "low": b.low, "close": b.close, "volume": b.volume})
        if a is not None:
            s50.append({"time": day, "value": a})
        if c is not None:
            s200.append({"time": day, "value": c})
    return {"candles": candles, "sma50": s50, "sma200": s200}


_MESSAGES = {
    "tr": {"bad_ticker": "Geçersiz hisse kodu. Örnek: AAPL, MSFT, BRK.B",
           "not_found": "{ticker} için fiyat verisi bulunamadı. Hisse kodunu kontrol edin."},
    "en": {"bad_ticker": "Invalid ticker. Examples: AAPL, MSFT, BRK.B",
           "not_found": "No price data for {ticker}. Check the ticker."},
}


def _msg(lang: str, key: str) -> str:
    return _MESSAGES.get(lang, _MESSAGES["en"])[key]


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def _authorized(header: str | None, password: str) -> bool:
    if not header or not header.lower().startswith("basic "):
        return False
    try:
        decoded = base64.b64decode(header[6:]).decode("utf-8")
    except Exception:
        return False
    _, _, given = decoded.partition(":")
    return secrets.compare_digest(given.encode(), password.encode())
