"""Web API tests — FastAPI TestClient over fake data and analysts, no network or LLM."""

import base64

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hedge_fund.signals import TechnicalModel
from hedge_fund.signals.test_technical import _bars
from hedge_fund.test_analyze import Fixed, MetricsClient
from hedge_fund.web.app import chart_series, create_app


class Client(MetricsClient):
    """Prices for one known ticker; nothing for any other."""

    closed = False

    def __init__(self):
        super().__init__()
        self._bars = _bars(list(np.linspace(100, 160, 300)), end="2026-12-04")

    def get_prices(self, ticker, start_date, end_date, **kwargs):
        return self._bars if ticker == "AAPL" else []

    def get_company_facts(self, ticker):
        from hedge_fund.data.models import CompanyFacts
        return CompanyFacts(ticker=ticker, name="Apple Inc.")

    def close(self):
        Client.closed = True


def _analysts(seen):
    def factory(names, model, language="en"):
        seen.update(names=names, language=language)
        analysts = [TechnicalModel(), Fixed("pead", 0.0, reasoning=None)]
        if "buffett" in names:
            analysts.append(Fixed("buffett", -0.6, reasoning="Çok pahalı."))
        return analysts, {}
    return factory


@pytest.fixture
def seen():
    return {}


@pytest.fixture
def api(seen, monkeypatch):
    import hedge_fund.web.app as web
    monkeypatch.setattr(web, "completed_through", lambda: "2026-12-04")
    return TestClient(create_app(client_factory=Client, analysts_factory=_analysts(seen), password=""))


def test_page_is_served(api):
    res = api.get("/")
    assert res.status_code == 200 and "Hisse Analizi" in res.text
    assert "lightweight-charts@4.2.0" in res.text


def test_analysis_payload_for_the_page(api, seen):
    res = api.get("/api/analyze", params={"ticker": " aapl "})
    assert res.status_code == 200
    d = res.json()
    assert d["ticker"] == "AAPL" and d["company"] == "Apple Inc." and d["date"] == "2026-12-04"
    assert seen["language"] == "tr" and "buffett" in seen["names"]
    assert [a["name"] for a in d["analysts"]] == ["technical", "pead", "buffett"]
    tech, pead, buffett = d["analysts"]
    assert tech["has_view"] and tech["reasoning"].startswith("Fiyat")  # Turkish technical reasoning
    assert not pead["has_view"] and pead["call_label"] == "görüş yok" and "bilanço" in pead["reasoning"]
    assert buffett["call"] == "bearish" and buffett["call_label"] == "olumsuz"
    assert d["recommendation"] in {"STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"}
    assert d["recommendation_label"] in {"GÜÇLÜ AL", "AL", "TUT", "SAT", "GÜÇLÜ SAT"}
    assert {c["key"] for c in d["technical"]["components"]} == {"trend", "momentum", "macd", "rsi", "bollinger", "volume"}
    assert d["chart"]["candles"] and d["chart"]["sma200"]
    assert "yatırım tavsiyesi değildir" in d["disclaimer"]
    assert Client.closed


def test_llm_off_runs_quant_analysts_only(api, seen):
    res = api.get("/api/analyze", params={"ticker": "AAPL", "llm": "false"})
    assert res.status_code == 200
    assert seen["names"] == ["technical", "pead"]


def test_bad_and_unknown_tickers(api):
    bad = api.get("/api/analyze", params={"ticker": "AAPL; DROP"})
    assert bad.status_code == 400 and "Geçersiz" in bad.json()["detail"]
    missing = api.get("/api/analyze", params={"ticker": "ZZZZ"})
    assert missing.status_code == 404 and "ZZZZ" in missing.json()["detail"]
    assert api.get("/api/analyze", params={"ticker": "AAPL", "lang": "de"}).status_code == 422


def test_password_guards_every_route(seen):
    app = TestClient(create_app(client_factory=Client, analysts_factory=_analysts(seen), password="s3cret"))
    assert app.get("/").status_code == 401
    assert app.get("/").headers["www-authenticate"].startswith("Basic")
    wrong = base64.b64encode(b"me:nope").decode()
    assert app.get("/", headers={"Authorization": f"Basic {wrong}"}).status_code == 401
    right = base64.b64encode(b"anyone:s3cret").decode()
    assert app.get("/", headers={"Authorization": f"Basic {right}"}).status_code == 200


def test_chart_series_drops_the_warm_up_and_aligns_smas():
    # 600 daily bars, the last 366 shown: 234 bars precede the window, more
    # than SMA200's 199-bar warm-up, so both averages span the whole window.
    bars = _bars(list(np.linspace(100, 160, 600)), end="2026-12-04")
    series = chart_series(bars, shown_days=365)
    assert len(series["candles"]) == 366
    assert series["candles"][0]["time"] == "2025-12-04"
    assert len(series["sma200"]) == len(series["sma50"]) == 366
    # Too little history: the SMA200 line starts where it can, never early.
    short = chart_series(bars[-400:], shown_days=365)
    assert len(short["sma200"]) == 400 - 199
    last = [b.close for b in bars[-50:]]
    assert series["sma50"][-1]["value"] == pytest.approx(sum(last) / 50, abs=1e-3)
