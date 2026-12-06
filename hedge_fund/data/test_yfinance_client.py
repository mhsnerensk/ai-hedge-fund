"""YFinanceClient tests — a fake yfinance Ticker, no network."""

from datetime import date

import pandas as pd
import pytest

from hedge_fund.data.protocol import DataClient
from hedge_fund.data.yfinance_client import _period_for, YFinanceClient, YFinanceClientError
from hedge_fund.features.snapshot import build_snapshot
from hedge_fund.signals.pead import PEADModel

QUARTERS = ["2025-06-30", "2025-03-31", "2024-12-31", "2024-09-30", "2024-06-30"]
YEARS = ["2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31"]


def _statement(cols, rows):
    return pd.DataFrame({pd.Timestamp(c): {k: v[i] for k, v in rows.items()} for i, c in enumerate(cols)})


class FakeTicker:
    def __init__(self):
        n = len(QUARTERS)
        self.quarterly_income_stmt = _statement(QUARTERS, {
            "Total Revenue": [100.0] * n, "Gross Profit": [40.0] * n, "Operating Income": [30.0] * n,
            "Net Income Common Stockholders": [20.0] * n, "Diluted EPS": [2.0, None, 2.0, 2.0, 2.0],
            "Diluted Average Shares": [10.0] * n,
        })
        self.quarterly_balance_sheet = _statement(QUARTERS, {
            "Stockholders Equity": [200.0] * n, "Total Debt": [100.0] * n, "Total Assets": [500.0] * n,
            "Current Assets": [150.0] * n, "Current Liabilities": [100.0] * n, "Ordinary Shares Number": [10.0] * n,
        })
        self.quarterly_cashflow = _statement(QUARTERS, {"Free Cash Flow": [15.0] * n})
        m = len(YEARS)
        self.income_stmt = _statement(YEARS, {
            "Total Revenue": [400.0, 360.0, 300.0, 250.0], "Gross Profit": [160.0] * m, "Operating Income": [120.0] * m,
            "Net Income Common Stockholders": [80.0, 70.0, 60.0, 50.0], "Diluted EPS": [8.0, 7.0, 6.0, 5.0],
        })
        self.balance_sheet = _statement(YEARS, {
            "Stockholders Equity": [200.0, 180.0, 160.0, 140.0], "Total Debt": [100.0] * m,
            "Current Assets": [150.0] * m, "Current Liabilities": [100.0] * m, "Ordinary Shares Number": [10.0] * m,
        })
        self.cashflow = _statement(YEARS, {"Operating Cash Flow": [70.0] * m, "Capital Expenditure": [-10.0] * m})
        self.info = {"longName": "Test Corp", "sector": "Technology", "industry": "Software", "exchange": "NMS",
                     "marketCap": 1234.0, "city": "Austin", "country": "United States"}

    def history(self, start=None, end=None, period=None, auto_adjust=True, actions=False):
        idx = pd.date_range("2021-01-01", "2025-08-01", freq="D", tz="America/New_York")
        frame = pd.DataFrame({"Open": 50.0, "High": 51.0, "Low": 49.0, "Close": 50.0, "Volume": 1000}, index=idx)
        if start:
            frame = frame[frame.index.date >= date.fromisoformat(start)]
        if end:
            frame = frame[frame.index.date < date.fromisoformat(end)]
        return frame

    def get_earnings_dates(self, limit=24):
        idx = pd.DatetimeIndex(["2025-10-30 16:00", "2025-07-31 16:00", "2025-04-30 16:00", "2025-02-05 16:00"],
                               tz="America/New_York")
        return pd.DataFrame({"EPS Estimate": [2.5, 1.9, 2.1, 2.0], "Reported EPS": [None, 2.0, 2.0, 2.0],
                             "Surprise(%)": [None, 5.0, -4.0, 0.0]}, index=idx)

    @property
    def news(self):
        return [
            {"id": "1", "content": {"title": "Test Corp beats", "pubDate": "2025-07-31T20:00:00Z",
                                    "provider": {"displayName": "Wire"}, "canonicalUrl": {"url": "https://x"}}},
            {"id": "2", "content": {"title": "Future story", "pubDate": "2025-09-01T00:00:00Z"}},
        ]

    @property
    def insider_transactions(self):
        return pd.DataFrame([{"Shares": 100, "Value": 5000.0, "Text": "Sale at price 50.00 per share.",
                              "Insider": "DOE JANE", "Position": "Director", "Start Date": pd.Timestamp("2025-07-01")}])


@pytest.fixture
def client():
    c = YFinanceClient()
    c._tickers["TEST"] = FakeTicker()
    return c


def test_satisfies_the_protocol(client):
    assert isinstance(client, DataClient)


def test_ttm_rows_then_fiscal_years_newest_first(client):
    rows = client.get_financial_metrics("TEST", "2025-12-31")
    # 5 quarters make 2 TTM periods; fiscal years older than the oldest TTM follow.
    assert [r.report_period for r in rows] == ["2025-06-30", "2025-03-31", "2024-12-31", "2023-12-31", "2022-12-31", "2021-12-31"]
    assert rows[2].period == "ttm"  # a fiscal year is a TTM period ending at year end
    ttm = rows[0]
    assert ttm.period == "ttm"
    assert ttm.net_margin == pytest.approx(0.2) and ttm.gross_margin == pytest.approx(0.4)
    assert ttm.return_on_equity == pytest.approx(80 / 200)
    assert ttm.market_cap == pytest.approx(50 * 10)
    assert ttm.price_to_earnings_ratio == pytest.approx(500 / 80)
    assert ttm.debt_to_equity == pytest.approx(0.5) and ttm.current_ratio == pytest.approx(1.5)
    assert ttm.free_cash_flow_per_share == pytest.approx(6.0)


def test_missing_quarter_eps_falls_back_to_net_income_per_share(client):
    ttm = client.get_financial_metrics("TEST", "2025-12-31")[0]
    assert ttm.earnings_per_share == pytest.approx(80 / 10)


def test_fiscal_years_get_year_over_year_growth_and_derived_fcf(client):
    fy2023 = next(r for r in client.get_financial_metrics("TEST", "2025-12-31") if r.report_period == "2023-12-31")
    assert fy2023.revenue_growth == pytest.approx(360 / 300 - 1)
    assert fy2023.earnings_per_share_growth == pytest.approx(7 / 6 - 1)
    assert fy2023.free_cash_flow_per_share == pytest.approx(6.0)  # OCF 70 + capex -10, 10 shares


def test_filing_date_is_the_following_announcement_else_an_estimate(client):
    rows = {r.report_period: r.filing_date for r in client.get_financial_metrics("TEST", "2025-12-31")}
    assert rows["2025-06-30"] == "2025-07-31"   # announced
    assert rows["2025-03-31"] == "2025-04-30"
    assert rows["2023-12-31"] == "2024-02-29"   # no announcement known: 60 days


def test_metrics_are_filtered_to_what_was_public(client):
    rows = client.get_financial_metrics("TEST", "2025-07-15")
    assert rows[0].report_period == "2025-03-31"  # Q2 not announced until 07-31
    assert len(client.get_financial_metrics("TEST", "2025-12-31", limit=2)) == 2


def test_feeds_the_fundamentals_snapshot(client):
    snap = build_snapshot("TEST", "2025-12-31", client)
    assert snap.sector == "Technology" and snap.industry == "Software"
    assert len(snap.periods) == 6


def test_earnings_history_maps_surprises_for_pead(client):
    history = client.get_earnings_history("TEST")
    assert [(r.filing_date, r.report_period, r.quarterly.eps_surprise) for r in history] == [
        ("2025-07-31", "2025-06-30", "BEAT"),
        ("2025-04-30", "2025-03-31", "MISS"),
        ("2025-02-05", "2024-12-31", "MEET"),
    ]  # the scheduled, unreported 10-30 date is left out
    assert PEADModel().predict("TEST", "2025-08-01", client).value == 1.0


def test_prices_are_inclusive_daily_bars(client):
    bars = client.get_prices("TEST", "2025-07-01", "2025-07-03")
    assert [b.time for b in bars] == ["2025-07-01", "2025-07-02", "2025-07-03"]
    with pytest.raises(YFinanceClientError):
        client.get_prices("TEST", "2025-07-01", "2025-07-03", interval="minute")


def test_facts_news_and_insiders(client):
    facts = client.get_company_facts("TEST")
    assert facts.name == "Test Corp" and facts.location == "Austin, United States"
    assert client.get_market_cap("TEST", "2020-01-01") is None  # before any filing
    news = client.get_news("TEST", "2025-08-01")
    assert [n.title for n in news] == ["Test Corp beats"] and news[0].source == "Wire"
    trade = client.get_insider_trades("TEST", "2025-08-01")[0]
    assert trade.transaction_shares == -100 and trade.is_board_director
    assert trade.transaction_price_per_share == pytest.approx(50.0)


def test_screener_is_not_offered(client):
    with pytest.raises(YFinanceClientError):
        client.screen("2025-01-01", [])


@pytest.mark.parametrize("announced,expected", [
    ("2025-02-10", "2024-12-31"), ("2025-04-25", "2025-03-31"), ("2025-11-03", "2025-09-30"),
])
def test_period_for_falls_back_to_the_calendar_quarter(announced, expected):
    assert _period_for(announced, []) == expected


class RacyTicker(FakeTicker):
    """Answers `info` empty when asked again while a request is in flight — what Yahoo did."""

    def __init__(self):
        super().__init__()
        self._full_info = self.info
        self.in_flight = 0
        self.requests = 0

    @property
    def info(self):
        if not hasattr(self, "_full_info"):  # during FakeTicker.__init__
            return self.__dict__.get("_info_seed", {})
        import time
        self.requests += 1
        self.in_flight += 1
        try:
            time.sleep(0.02)
            return {} if self.in_flight > 1 else self._full_info
        finally:
            self.in_flight -= 1

    @info.setter
    def info(self, value):
        self.__dict__["_info_seed"] = value


def test_concurrent_analysts_all_see_the_same_company_facts():
    from concurrent.futures import ThreadPoolExecutor
    client = YFinanceClient()
    racy = RacyTicker()
    client._tickers["TEST"] = racy
    with ThreadPoolExecutor(max_workers=8) as pool:
        facts = list(pool.map(lambda _: client.get_company_facts("TEST"), range(8)))
    assert all(f is not None and f.sector == "Technology" for f in facts)
    assert racy.requests == 1  # fetched once, shared


def test_snapshots_built_concurrently_are_identical(client):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = set(pool.map(lambda _: build_snapshot("TEST", "2025-12-31", client).content_hash, range(6)))
    assert len(hashes) == 1


def test_an_empty_info_answer_is_retried_once():
    client = YFinanceClient()
    ticker = FakeTicker()
    answers = iter([{}, ticker.info])

    class Flaky(FakeTicker):
        @property
        def info(self):
            return next(answers)

        @info.setter
        def info(self, value):
            pass

    client._tickers["TEST"] = Flaky()
    assert client.get_company_facts("TEST").name == "Test Corp"
