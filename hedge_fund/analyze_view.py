"""Rich rendering of an Analysis for the terminal, in Turkish or English."""

from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from hedge_fund.analyze import Analysis, has_view

LABELS = {
    "tr": {
        "STRONG_BUY": "GÜÇLÜ AL", "BUY": "AL", "HOLD": "TUT", "SELL": "SAT", "STRONG_SELL": "GÜÇLÜ SAT",
        "title": "{ticker} analizi · {date}",
        "recommendation": "Öneri", "score": "Toplam skor", "technical": "Teknik", "fundamental": "Temel",
        "conflict": "Teknik ve temel görünüm birbiriyle çelişiyor — dikkatli olun.",
        "no_view": "Hiçbir analist görüş oluşturamadı.",
        "analyst": "Analist", "view": "Görüş · güven", "conviction": "Skor", "reasoning": "Gerekçe",
        "bullish": "olumlu", "bearish": "olumsuz", "neutral": "nötr", "abstained": "görüş yok",
        "indicators": "Teknik göstergeler", "indicator": "Gösterge", "levels": "Fiyat seviyeleri",
        "skipped": "Çalışmayan analistler",
        "pead_none": "Son günlerde yeni bir bilanço açıklaması yok; bu model yalnızca açıklamadan hemen sonra görüş bildirir.",
        "disclaimer": "Eğitim amaçlıdır, yatırım tavsiyesi değildir. Kararlarınızı kendi araştırmanızla verin.",
        "components": {
            "trend": "Trend (fiyat/SMA50/SMA200)", "momentum": "Momentum (3-6 ay)", "macd": "MACD (12,26,9)",
            "rsi": "RSI (14)", "bollinger": "Bollinger %B (20,2)", "volume": "Hacim (yükselen gün payı)",
        },
        "level_names": {
            "support_20d": "Destek (20 gün)", "resistance_20d": "Direnç (20 gün)",
            "low_52w": "52 hafta en düşük", "high_52w": "52 hafta en yüksek",
            "atr14": "ATR (14)", "stop_long": "Zarar-kes (alım, 2×ATR)",
        },
        "analysts": {
            "technical": "Teknik analiz", "pead": "Bilanço sürprizi (PEAD)", "buffett": "Warren Buffett",
            "munger": "Charlie Munger", "graham": "Benjamin Graham", "lynch": "Peter Lynch",
            "druckenmiller": "Stanley Druckenmiller",
        },
    },
    "en": {
        "STRONG_BUY": "STRONG BUY", "BUY": "BUY", "HOLD": "HOLD", "SELL": "SELL", "STRONG_SELL": "STRONG SELL",
        "title": "{ticker} analysis · {date}",
        "recommendation": "Recommendation", "score": "Overall score", "technical": "Technical", "fundamental": "Fundamental",
        "conflict": "The technical and fundamental views disagree — tread carefully.",
        "no_view": "No analyst could form a view.",
        "analyst": "Analyst", "view": "View · confidence", "conviction": "Score", "reasoning": "Reasoning",
        "bullish": "bullish", "bearish": "bearish", "neutral": "neutral", "abstained": "no view",
        "indicators": "Technical indicators", "indicator": "Indicator", "levels": "Price levels",
        "skipped": "Analysts that did not run",
        "pead_none": "No fresh earnings announcement; this model only speaks right after one.",
        "disclaimer": "Educational use only — not investment advice.",
        "components": {
            "trend": "Trend (price/SMA50/SMA200)", "momentum": "Momentum (3-6 months)", "macd": "MACD (12,26,9)",
            "rsi": "RSI (14)", "bollinger": "Bollinger %B (20,2)", "volume": "Volume (up-day share)",
        },
        "level_names": {
            "support_20d": "Support (20d)", "resistance_20d": "Resistance (20d)",
            "low_52w": "52-week low", "high_52w": "52-week high",
            "atr14": "ATR (14)", "stop_long": "Stop (long, 2×ATR)",
        },
        "analysts": {"technical": "Technical analysis", "pead": "Earnings surprise (PEAD)"},
    },
}

_COLORS = {"STRONG_BUY": "bold green", "BUY": "green", "HOLD": "yellow", "SELL": "red", "STRONG_SELL": "bold red"}


def _score_text(value: float | None) -> Text:
    if value is None:
        return Text("-", style="dim")
    style = "green" if value >= 0.2 else "red" if value <= -0.2 else "yellow"
    return Text(f"{value:+.2f}", style=style)


def _indicator_value(name: str, ind: dict) -> str:
    if name == "trend":
        s200 = f" / {ind['sma200']:.2f}" if ind.get("sma200") is not None else ""
        return f"{ind['close']:.2f} / {ind['sma50']:.2f}{s200}"
    if name == "momentum":
        parts = [f"{ind[k]:+.1%}" for k in ("return_3m", "return_6m") if ind.get(k) is not None]
        return " / ".join(parts) or "-"
    if name == "macd":
        return f"{ind['macd_hist']:+.2f}"
    if name == "rsi":
        return f"{ind['rsi14']:.0f}"
    if name == "bollinger":
        return f"{ind['bb_pct_b']:.2f}"
    if name == "volume":
        return f"{ind['up_volume_share']:.0%}"
    return "-"


def technical_reasoning_tr(ind: dict, comp: dict) -> str:
    """The technical model's reasoning, in Turkish, from its indicators."""
    close = ind["close"]
    parts = []
    side = "üzerinde" if close > ind["sma50"] else "altında"
    parts.append(f"Fiyat ({close:.2f}) 50 günlük ortalamanın ({ind['sma50']:.2f}) {side}")
    if ind.get("sma200") is not None:
        if ind["sma50"] > ind["sma200"]:
            parts.append(f"SMA50, SMA200'ün ({ind['sma200']:.2f}) üzerinde: uzun vadeli yükseliş trendi (golden cross)")
        else:
            parts.append(f"SMA50, SMA200'ün ({ind['sma200']:.2f}) altında: uzun vadeli düşüş trendi (death cross)")
    if ind.get("return_3m") is not None:
        six = f", 6 ayda {ind['return_6m']:+.1%}" if ind.get("return_6m") is not None else ""
        parts.append(f"Getiri 3 ayda {ind['return_3m']:+.1%}{six}")
    rsi = ind["rsi14"]
    zone = "aşırı alım bölgesi" if rsi > 70 else "aşırı satım bölgesi" if rsi < 30 else "nötr bölge"
    parts.append(f"RSI {rsi:.0f} ({zone})")
    sign = "pozitif" if ind["macd_hist"] > 0 else "negatif"
    trend = "yükseliyor" if ind["macd_hist"] > ind["macd_hist_prev"] else "düşüyor"
    parts.append(f"MACD histogramı {sign} ve {trend}")
    pb = ind["bb_pct_b"]
    if pb > 1:
        parts.append("Fiyat üst Bollinger bandının dışında (aşırı uzama)")
    elif pb < 0:
        parts.append("Fiyat alt Bollinger bandının dışında (aşırı düşüş)")
    parts.append(f"Son 20 günde hacmin yükselen günlerdeki payı %{ind['up_volume_share'] * 100:.0f}")
    strongest = max(comp, key=lambda k: abs(comp[k]))
    parts.append(f"En güçlü etken: {LABELS['tr']['components'][strongest]} ({comp[strongest]:+.2f})")
    return ". ".join(parts) + "."


def _reasoning(signal, lang: str) -> str:
    L = LABELS[lang]
    if signal.model_name == "pead" and not has_view(signal):
        return signal.reasoning or L["pead_none"]
    if signal.model_name == "technical" and lang == "tr" and has_view(signal):
        return technical_reasoning_tr(signal.metadata["indicators"], signal.components)
    return signal.reasoning or ""


_ORDER = {"technical": 0, "pead": 1}  # quant models first, then the personas as given
_VIEW_STYLES = {"bullish": "green", "bearish": "red", "neutral": "yellow"}


def _display_order(signal) -> int:
    return _ORDER.get(signal.model_name, 2)


def _view_text(signal, L: dict) -> Text:
    """The analyst's call. An LLM agent states its own call and a confidence
    (0-100), shown as given; a quant model's call is read from its score."""
    if not has_view(signal):
        return Text(L["abstained"], style="dim")
    call = signal.metadata.get("signal")
    if call in _VIEW_STYLES:
        text = Text(L[call], style=_VIEW_STYLES[call])
        confidence = signal.metadata.get("confidence")
        if confidence is not None:
            text.append(f" · %{confidence:.0f}", style="dim")
        return text
    call = "bullish" if signal.value >= 0.2 else "bearish" if signal.value <= -0.2 else "neutral"
    return Text(L[call], style=_VIEW_STYLES[call])


def render(analysis: Analysis, lang: str = "tr") -> Group:
    L = LABELS[lang]
    parts = []

    # Headline
    head = Table.grid(padding=(0, 2))
    head.add_column(justify="right", style="dim")
    head.add_column()
    if analysis.recommendation:
        rec = analysis.recommendation
        head.add_row(L["recommendation"], Text(L[rec], style=_COLORS[rec]))
        head.add_row(L["score"], _score_text(analysis.score))
        head.add_row(L["technical"], _score_text(analysis.technical_score))
        head.add_row(L["fundamental"], _score_text(analysis.fundamental_score))
    else:
        head.add_row(L["recommendation"], Text(L["no_view"], style="yellow"))
    title = L["title"].format(ticker=analysis.ticker, date=analysis.date)
    parts.append(Panel(head, title=title, expand=False))
    if analysis.conflicting:
        parts.append(Text(f"⚠ {L['conflict']}", style="yellow"))

    # One row per analyst
    table = Table(show_lines=True, expand=True)
    table.add_column(L["analyst"], no_wrap=True)
    table.add_column(L["view"], no_wrap=True)
    table.add_column(L["conviction"], justify="right", no_wrap=True)
    table.add_column(L["reasoning"], ratio=1)
    for s in sorted(analysis.signals, key=_display_order):
        name = L["analysts"].get(s.model_name, s.model_name.title())
        table.add_row(name, _view_text(s, L), _score_text(s.value if has_view(s) else None), _reasoning(s, lang))
    parts.append(table)

    # Technical detail
    tech = next((s for s in analysis.signals if s.model_name == "technical" and has_view(s)), None)
    if tech is not None:
        ind = tech.metadata["indicators"]
        indicators = Table(title=L["indicators"], expand=False)
        indicators.add_column(L["indicator"], no_wrap=True)
        indicators.add_column("", justify="right", no_wrap=True)
        indicators.add_column(L["conviction"], justify="right")
        for key, label in L["components"].items():
            indicators.add_row(label, _indicator_value(key, ind), _score_text(tech.components.get(key)))
        levels = Table(title=L["levels"], expand=False)
        levels.add_column("")
        levels.add_column("", justify="right")
        for key, label in L["level_names"].items():
            levels.add_row(label, f"{tech.metadata['levels'][key]:.2f}")
        grid = Table.grid(padding=(0, 4))
        grid.add_row(indicators, levels)
        parts.append(grid)

    if analysis.skipped:
        skipped = Text(f"{L['skipped']}:\n", style="dim")
        for name, why in analysis.skipped.items():
            skipped.append(f"  · {L['analysts'].get(name, name)}: {why}\n", style="dim")
        parts.append(skipped)

    parts.append(Text(L["disclaimer"], style="dim italic"))
    return Group(*parts)


def print_analysis(analysis: Analysis, lang: str = "tr", console: Console | None = None) -> None:
    (console or Console()).print(render(analysis, lang))
