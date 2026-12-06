"""YFinanceClient — a free, keyless DataClient backed by Yahoo Finance.

Good for *live* single-ticker analysis (``aihf analyze``): prices, a quote,
company facts, earnings surprises, news, insider trades and financial
metrics derived from the reported statements.

Not for backtests. Yahoo serves only the latest few years of statements and
no SEC filing dates, so the metrics here are an approximation of what was
public on a given day: each period's ``filing_date`` is the earnings
announcement that followed it when Yahoo knows it, else a statutory
estimate (40 days after a quarter, 60 after a fiscal year). Financial
Datasets (FDClient) remains the point-in-time source for backtesting.

Requires the optional dependency: ``pip install yfinance`` (or the
``aihf[yfinance]`` extra).
"""

from __future__ import annotations

import functools
import math
import threading
from datetime import date as _date
from datetime import datetime, timedelta, timezone
from typing import Any

from hedge_fund.data.models import (
    CompanyFacts,
    CompanyNews,
    Earnings,
    EarningsData,
    EarningsRecord,
    FinancialMetrics,
    InsiderTrade,
    Price,
    PriceSnapshot,
)

_QUARTER_FILING_LAG = 40   # days: 10-Q deadline for large filers
_ANNUAL_FILING_LAG = 60    # days: 10-K deadline for large filers
_ANNOUNCEMENT_WINDOW = 100  # days after a period end an earnings date may belong to it
_PRICE_HISTORY = "10y"


class YFinanceClientError(Exception):
    """Yahoo could not be reached or answered with something unusable."""


def _yf():
    try:
        import yfinance
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise YFinanceClientError(
            "yfinance is not installed: pip install yfinance (or aihf[yfinance])"
        ) from exc
    return yfinance


def _num(value: Any) -> float | None:
    """A finite float, or None for NaN / None / anything unparsable."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return a / b


def _growth(new: float | None, old: float | None) -> float | None:
    if new is None or old is None or old <= 0:
        return None
    return new / old - 1


def _day(ts: Any) -> str:
    """Timestamp / date / string → YYYY-MM-DD."""
    if hasattr(ts, "date"):
        ts = ts.date()
    return str(ts)[:10]


def _locked(method):
    """Run *method* under the client's lock.

    Analysts call one client from several threads at once (aihf analyze runs
    them side by side). yfinance is not safe for that: concurrent requests
    for the same ticker can come back empty, so one analyst would see a
    company without its sector while another saw it whole — a different
    prompt, a needless paid LLM call, and a worse view. Serialized, each
    piece of data is fetched once and every analyst reads the same copy.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class YFinanceClient:
    """DataClient over yfinance. Holds per-ticker data in memory for one run. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tickers: dict[str, Any] = {}
        self._metrics: dict[str, list[FinancialMetrics]] = {}
        self._history: dict[str, Any] = {}
        self._announcements: dict[str, Any] = {}
        self._info: dict[str, dict] = {}

    # Context-manager symmetry with FDClient
    def __enter__(self) -> YFinanceClient:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._tickers.clear()

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------

    @_locked
    def get_prices(self, ticker: str, start_date: str, end_date: str, **kwargs) -> list[Price]:
        """Daily split- and dividend-adjusted OHLCV bars, inclusive of both ends."""
        interval = kwargs.get("interval", "day")
        if interval != "day":
            raise YFinanceClientError(f"YFinanceClient serves daily bars only, not {interval!r}")
        end = (_date.fromisoformat(end_date[:10]) + timedelta(days=1)).isoformat()
        try:
            frame = self._ticker(ticker).history(start=start_date[:10], end=end, auto_adjust=True, actions=False)
        except Exception as exc:
            raise YFinanceClientError(f"prices for {ticker}: {exc}") from exc
        bars = []
        for ts, row in frame.iterrows():
            close = _num(row.get("Close"))
            if close is None:
                continue
            bars.append(Price(
                open=_num(row.get("Open")) or close,
                high=_num(row.get("High")) or close,
                low=_num(row.get("Low")) or close,
                close=close,
                volume=int(_num(row.get("Volume")) or 0),
                time=_day(ts),
            ))
        return bars

    @_locked
    def get_snapshot(self, ticker: str) -> PriceSnapshot | None:
        try:
            fast = self._ticker(ticker).fast_info
            price = _num(fast.last_price)
            prev = _num(fast.previous_close)
        except Exception:
            return None
        if price is None:
            return None
        change = price - prev if prev else None
        return PriceSnapshot(
            ticker=ticker,
            price=price,
            time=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            day_change=change,
            day_change_percent=(change / prev * 100) if change is not None and prev else None,
        )

    # ------------------------------------------------------------------
    # Fundamentals
    # ------------------------------------------------------------------

    @_locked
    def get_financial_metrics(
        self, ticker: str, end_date: str, period: str = "ttm", limit: int = 10,
    ) -> list[FinancialMetrics]:
        """Metrics per period, newest first, for periods public by *end_date*.

        Rows are trailing-twelve-month periods built from the quarterly
        statements where four consecutive quarters exist, then fiscal years
        (a fiscal year is a TTM period ending at year end) for the history
        the quarters do not reach.
        """
        if ticker not in self._metrics:
            self._metrics[ticker] = self._build_metrics(ticker)
        cutoff = end_date[:10]
        rows = [m for m in self._metrics[ticker] if (m.filing_date or m.report_period) <= cutoff]
        return rows[:limit]

    @_locked
    def get_company_facts(self, ticker: str) -> CompanyFacts | None:
        info = self._ticker_info(ticker)
        if not info or not (info.get("longName") or info.get("shortName")):
            return None
        location = ", ".join(x for x in (info.get("city"), info.get("state"), info.get("country")) if x)
        return CompanyFacts(
            ticker=ticker,
            name=info.get("longName") or info.get("shortName"),
            sector=info.get("sector"),
            industry=info.get("industry"),
            exchange=info.get("exchange"),
            location=location or None,
        )

    @_locked
    def get_market_cap(self, ticker: str, end_date: str) -> float | None:
        if end_date[:10] >= (_date.today() - timedelta(days=3)).isoformat():
            cap = _num(self._ticker_info(ticker).get("marketCap"))
            if cap:
                return cap
        metrics = self.get_financial_metrics(ticker, end_date, limit=1)
        return metrics[0].market_cap if metrics else None

    # ------------------------------------------------------------------
    # Earnings
    # ------------------------------------------------------------------

    @_locked
    def get_earnings(self, ticker: str) -> Earnings | None:
        history = self.get_earnings_history(ticker, limit=1)
        if not history:
            return None
        latest = history[0]
        return Earnings(ticker=ticker, report_period=latest.report_period,
                        fiscal_period=latest.fiscal_period, quarterly=latest.quarterly)

    @_locked
    def get_earnings_history(self, ticker: str, limit: int = 12) -> list[EarningsRecord]:
        """Reported quarters, newest first, as announcement (8-K-like) records."""
        frame = self._earnings_dates(ticker)
        if frame is None or frame.empty:
            return []
        quarter_ends = self._quarter_ends(ticker)
        records = []
        for ts, row in frame.iterrows():
            reported = _num(row.get("Reported EPS"))
            if reported is None:
                continue  # a scheduled, not yet reported, announcement
            estimate = _num(row.get("EPS Estimate"))
            announced = _day(ts)
            surprise = None
            if estimate is not None:
                surprise = "BEAT" if reported > estimate else "MISS" if reported < estimate else "MEET"
            records.append(EarningsRecord(
                ticker=ticker,
                report_period=_period_for(announced, quarter_ends),
                source_type="8-K",
                filing_date=announced,
                quarterly=EarningsData(
                    earnings_per_share=reported,
                    estimated_earnings_per_share=estimate,
                    eps_surprise=surprise,
                ),
            ))
            if len(records) >= limit:
                break
        return records

    # ------------------------------------------------------------------
    # News & insiders
    # ------------------------------------------------------------------

    @_locked
    def get_news(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list[CompanyNews]:
        try:
            items = self._ticker(ticker).news or []
        except Exception as exc:
            raise YFinanceClientError(f"news for {ticker}: {exc}") from exc
        out = []
        for item in items:
            content = item.get("content", item)
            title = content.get("title")
            if not title:
                continue
            published = content.get("pubDate") or content.get("displayTime")
            day = published[:10] if published else None
            if day and (day > end_date[:10] or (start_date and day < start_date[:10])):
                continue
            provider = content.get("provider") or {}
            url = (content.get("canonicalUrl") or {}).get("url") or (content.get("clickThroughUrl") or {}).get("url")
            out.append(CompanyNews(
                ticker=ticker, title=title,
                source=provider.get("displayName") or "Yahoo Finance",
                date=published, url=url,
            ))
        return out[:limit]

    @_locked
    def get_insider_trades(self, ticker: str, end_date: str, start_date: str | None = None, limit: int = 1000) -> list[InsiderTrade]:
        try:
            frame = self._ticker(ticker).insider_transactions
        except Exception as exc:
            raise YFinanceClientError(f"insider trades for {ticker}: {exc}") from exc
        if frame is None or frame.empty:
            return []
        out = []
        for row in frame.to_dict("records"):
            day = _day(row.get("Start Date"))
            if day > end_date[:10] or (start_date and day < start_date[:10]):
                continue
            text = str(row.get("Text") or "")
            shares = _num(row.get("Shares"))
            if shares is not None and text.lower().startswith("sale"):
                shares = -shares  # FD convention: negative shares are a sale
            value = _num(row.get("Value"))
            position = row.get("Position") or None
            out.append(InsiderTrade(
                ticker=ticker,
                name=str(row.get("Insider") or "unknown"),
                filing_date=day,
                transaction_date=day,
                title=position,
                is_board_director="director" in str(position or "").lower(),
                transaction_type=text or None,
                transaction_shares=shares,
                transaction_value=value,
                transaction_price_per_share=_div(value, abs(shares)) if shares else None,
            ))
        return out[:limit]

    # ------------------------------------------------------------------
    # Screener — not offered by Yahoo through yfinance
    # ------------------------------------------------------------------

    def screen(self, as_of, filters, *, order_by=None, limit=None):
        raise YFinanceClientError("YFinanceClient has no point-in-time screener; use FDClient")

    def screener_fields(self):
        raise YFinanceClientError("YFinanceClient has no point-in-time screener; use FDClient")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ticker(self, ticker: str):
        if ticker not in self._tickers:
            self._tickers[ticker] = _yf().Ticker(ticker)
        return self._tickers[ticker]

    def _ticker_info(self, ticker: str) -> dict:
        if ticker not in self._info:
            info: dict = {}
            for _ in range(2):  # Yahoo sometimes answers an info request empty; one retry
                try:
                    info = self._ticker(ticker).info or {}
                except Exception as exc:
                    raise YFinanceClientError(f"company info for {ticker}: {exc}") from exc
                if info.get("longName") or info.get("shortName") or info.get("sector"):
                    break
            self._info[ticker] = info
        return self._info[ticker]

    def _earnings_dates(self, ticker: str):
        if ticker not in self._announcements:
            try:
                self._announcements[ticker] = self._ticker(ticker).get_earnings_dates(limit=24)
            except Exception:
                self._announcements[ticker] = None  # Yahoo often has none for small caps
        return self._announcements[ticker]

    def _quarter_ends(self, ticker: str) -> list[str]:
        try:
            frame = self._ticker(ticker).quarterly_income_stmt
        except Exception:
            return []
        return sorted((_day(c) for c in frame.columns), reverse=True) if frame is not None else []

    def _close_on_or_before(self, ticker: str, day: str) -> float | None:
        """Split-adjusted close (not dividend-adjusted) — matches Yahoo's split-adjusted share counts."""
        if ticker not in self._history:
            try:
                self._history[ticker] = self._ticker(ticker).history(period=_PRICE_HISTORY, auto_adjust=False, actions=False)
            except Exception as exc:
                raise YFinanceClientError(f"price history for {ticker}: {exc}") from exc
        frame = self._history[ticker]
        if frame is None or frame.empty:
            return None
        closes = frame["Close"]
        closes = closes[[_day(ts) <= day for ts in closes.index]]
        return _num(closes.iloc[-1]) if len(closes) else None

    def _filing_date(self, ticker: str, period_end: str, annual: bool) -> str:
        """The announcement that followed *period_end*, else a statutory estimate."""
        frame = self._earnings_dates(ticker)
        if frame is not None and not frame.empty:
            end = _date.fromisoformat(period_end)
            candidates = sorted(
                _day(ts) for ts in frame.index
                if 0 < (_date.fromisoformat(_day(ts)) - end).days <= _ANNOUNCEMENT_WINDOW
            )
            if candidates:
                return candidates[0]
        lag = _ANNUAL_FILING_LAG if annual else _QUARTER_FILING_LAG
        return (_date.fromisoformat(period_end) + timedelta(days=lag)).isoformat()

    def _build_metrics(self, ticker: str) -> list[FinancialMetrics]:
        t = self._ticker(ticker)
        try:
            q_inc, q_bal, q_cf = t.quarterly_income_stmt, t.quarterly_balance_sheet, t.quarterly_cashflow
            a_inc, a_bal, a_cf = t.income_stmt, t.balance_sheet, t.cashflow
        except Exception as exc:
            raise YFinanceClientError(f"financial statements for {ticker}: {exc}") from exc

        periods: list[dict] = []
        # Trailing-twelve-month periods from four consecutive quarters.
        q_cols = sorted(q_inc.columns, reverse=True) if q_inc is not None and not q_inc.empty else []
        for i in range(len(q_cols) - 3):
            window = q_cols[i:i + 4]
            span = (_date.fromisoformat(_day(window[0])) - _date.fromisoformat(_day(window[3]))).days
            if not 250 <= span <= 300:  # not four consecutive quarters
                continue
            flows = _flows([( q_inc, c) for c in window], [(q_cf, c) for c in window])
            if flows is None:
                continue
            periods.append({"end": _day(window[0]), "annual": False, **flows, **_stocks(q_bal, window[0])})

        # Fiscal years older than the oldest TTM period.
        oldest_ttm = periods[-1]["end"] if periods else "9999-12-31"
        a_cols = sorted(a_inc.columns, reverse=True) if a_inc is not None and not a_inc.empty else []
        for col in a_cols:
            end = _day(col)
            if end >= oldest_ttm:
                continue
            flows = _flows([(a_inc, col)], [(a_cf, col)])
            if flows is None:
                continue
            periods.append({"end": end, "annual": True, **flows, **_stocks(a_bal, col)})

        rows: list[FinancialMetrics] = []
        for p in periods:
            if p["eps"] is None:  # Yahoo sometimes omits one quarter's EPS
                p["eps"] = _div(p["net_income"], p["diluted_shares"] or p["shares"])
        for idx, p in enumerate(periods):
            # The same period a year earlier, for growth rates.
            prior = next((o for o in periods[idx + 1:] if 330 <= (_date.fromisoformat(p["end"]) - _date.fromisoformat(o["end"])).days <= 400), None)
            price = self._close_on_or_before(ticker, p["end"])
            shares = p["shares"]
            mcap = price * shares if price and shares else None
            equity = p["equity"]
            book_ps = _div(equity, shares)
            rows.append(FinancialMetrics(
                ticker=ticker,
                report_period=p["end"],
                period="ttm",
                filing_date=self._filing_date(ticker, p["end"], p["annual"]),
                market_cap=mcap,
                price_to_earnings_ratio=_div(mcap, p["net_income"]) if (p["net_income"] or 0) > 0 else None,
                price_to_book_ratio=_div(mcap, equity) if (equity or 0) > 0 else None,
                price_to_sales_ratio=_div(mcap, p["revenue"]),
                free_cash_flow_yield=_div(p["fcf"], mcap),
                gross_margin=_div(p["gross_profit"], p["revenue"]),
                operating_margin=_div(p["operating_income"], p["revenue"]),
                net_margin=_div(p["net_income"], p["revenue"]),
                return_on_equity=_div(p["net_income"], equity) if (equity or 0) > 0 else None,
                return_on_assets=_div(p["net_income"], p["assets"]),
                current_ratio=_div(p["current_assets"], p["current_liabilities"]),
                debt_to_equity=_div(p["debt"], equity) if (equity or 0) > 0 else None,
                debt_to_assets=_div(p["debt"], p["assets"]),
                revenue_growth=_growth(p["revenue"], prior and prior["revenue"]),
                earnings_growth=_growth(p["net_income"], prior and prior["net_income"]),
                earnings_per_share_growth=_growth(p["eps"], prior and prior["eps"]),
                free_cash_flow_growth=_growth(p["fcf"], prior and prior["fcf"]),
                book_value_growth=_growth(equity, prior and prior["equity"]),
                earnings_per_share=p["eps"],
                book_value_per_share=book_ps,
                free_cash_flow_per_share=_div(p["fcf"], shares),
            ))
        return rows


def _row(frame, names: tuple[str, ...], col) -> float | None:
    if frame is None or frame.empty or col not in frame.columns:
        return None
    for name in names:
        if name in frame.index:
            v = _num(frame.at[name, col])
            if v is not None:
                return v
    return None


def _sum(frame, names: tuple[str, ...], cols) -> float | None:
    values = [_row(frame, names, c) for c in cols]
    return None if any(v is None for v in values) else sum(values)


_REVENUE = ("Total Revenue", "Operating Revenue")
_NET_INCOME = ("Net Income Common Stockholders", "Net Income")


def _flows(income: list[tuple], cash: list[tuple]) -> dict | None:
    """Sum a period's flow items; None when revenue or net income is missing."""
    inc_frame, inc_cols = income[0][0], [c for _, c in income]
    cf_frame, cf_cols = cash[0][0], [c for _, c in cash]
    revenue = _sum(inc_frame, _REVENUE, inc_cols)
    net_income = _sum(inc_frame, _NET_INCOME, inc_cols)
    if revenue is None or net_income is None:
        return None
    fcf = _sum(cf_frame, ("Free Cash Flow",), cf_cols)
    if fcf is None:
        ocf = _sum(cf_frame, ("Operating Cash Flow",), cf_cols)
        capex = _sum(cf_frame, ("Capital Expenditure",), cf_cols)
        fcf = ocf + capex if ocf is not None and capex is not None else None
    return {
        "revenue": revenue,
        "net_income": net_income,
        "gross_profit": _sum(inc_frame, ("Gross Profit",), inc_cols),
        "operating_income": _sum(inc_frame, ("Operating Income", "Total Operating Income As Reported"), inc_cols),
        "eps": _sum(inc_frame, ("Diluted EPS", "Basic EPS"), inc_cols),
        "diluted_shares": _row(inc_frame, ("Diluted Average Shares", "Basic Average Shares"), inc_cols[0]),
        "fcf": fcf,
    }


def _stocks(balance, col) -> dict:
    """Balance-sheet items at a period end. Yahoo's share counts are split-adjusted."""
    return {
        "equity": _row(balance, ("Stockholders Equity", "Common Stock Equity"), col),
        "debt": _row(balance, ("Total Debt",), col),
        "assets": _row(balance, ("Total Assets",), col),
        "current_assets": _row(balance, ("Current Assets",), col),
        "current_liabilities": _row(balance, ("Current Liabilities",), col),
        "shares": _row(balance, ("Ordinary Shares Number", "Share Issued"), col),
    }


def _period_for(announced: str, quarter_ends: list[str]) -> str:
    """The fiscal quarter an announcement reports: the latest quarter end
    before it within the announcement window, else the calendar quarter end."""
    day = _date.fromisoformat(announced)
    for end in quarter_ends:
        lag = (day - _date.fromisoformat(end)).days
        if 0 < lag <= _ANNOUNCEMENT_WINDOW:
            return end
    q_month = ((day.month - 1) // 3) * 3  # month that ends the previous calendar quarter
    if q_month == 0:
        return f"{day.year - 1}-12-31"
    last = (_date(day.year, q_month + 1, 1) - timedelta(days=1))
    return last.isoformat()
