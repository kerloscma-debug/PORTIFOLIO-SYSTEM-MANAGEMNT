"""
macro_engine.py  (Phase 8)
--------------------------
Macro & Cross-Asset Factor Engine.

Reads available market proxies (Treasury bond proxies, VIX, gold, dollar)
via the provider router and produces a structured Macro Regime object.
Missing data → "N/A" — NEVER invented.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .providers import router


@dataclass
class MacroRegime:
    inflation_trend: str = "N/A"
    fed_policy_bias: str = "N/A"
    rate_trend: str = "N/A"
    yield_curve_signal: str = "N/A"
    bond_market_signal: str = "N/A"
    dollar_signal: str = "N/A"
    gold_signal: str = "N/A"
    volatility_signal: str = "N/A"
    oil_inflation_pressure: str = "N/A"
    credit_risk_signal: str = "N/A"
    equity_regime: str = "N/A"
    growth_vs_value_bias: str = "N/A"
    risk_on_risk_off: str = "N/A"
    confidence: str = "low"
    missing_data: list = field(default_factory=list)
    data_sources: list = field(default_factory=list)
    last_updated: str = ""
    impact_on_equities: str = "N/A"
    impact_on_growth_stocks: str = "N/A"
    impact_on_value_stocks: str = "N/A"
    impact_on_bonds: str = "N/A"
    impact_on_gold: str = "N/A"
    impact_on_cash: str = "N/A"
    favored_exposures: list = field(default_factory=list)
    reduced_exposures: list = field(default_factory=list)
    portfolio_implications: list = field(default_factory=list)


def _trend_signal(close_series, lookback: int = 60) -> str:
    """Simple trend: > SMA50 = up, < SMA50 = down, else flat."""
    if close_series is None or len(close_series) < lookback:
        return "N/A"
    sma = close_series.rolling(lookback).mean().iloc[-1]
    last = float(close_series.iloc[-1])
    if last > sma * 1.02:
        return "rising"
    if last < sma * 0.98:
        return "falling"
    return "flat"


def build_regime() -> MacroRegime:
    """Build a macro regime snapshot from available market proxies."""
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    r = MacroRegime(last_updated=now)

    proxies = {
        "TLT": "bond_market_signal",
        "UUP": "dollar_signal",
        "GLD": "gold_signal",
        "^VIX": "volatility_signal",
        "USO": "oil_inflation_pressure",
    }
    for sym, attr in proxies.items():
        h = router.get_history(sym, period="1y")
        if h.ok and h.history is not None and not h.history.empty:
            sig = _trend_signal(h.history["Close"])
            setattr(r, attr, sig)
            r.data_sources.append(h.provider or "yfinance")
        else:
            r.missing_data.append(f"{sym} ({attr})")

    # Derive simple regime classification from proxies (transparent rules)
    if r.volatility_signal == "rising":
        r.equity_regime = "risk_off"
        r.risk_on_risk_off = "risk-off"
        r.portfolio_implications.append("Volatility rising — reduce risk or "
                                         "increase hedge/cash budget.")
    elif r.volatility_signal == "falling":
        r.equity_regime = "risk_on"
        r.risk_on_risk_off = "risk-on"
        r.portfolio_implications.append("Volatility falling — risk appetite "
                                         "supportive of equities.")

    if r.bond_market_signal == "rising":
        r.rate_trend = "falling"  # bond prices rise when yields fall
        r.impact_on_bonds = "positive"
        r.impact_on_growth_stocks = "positive"
        r.portfolio_implications.append("Bonds rising → rates likely falling "
                                         "→ growth equities and bonds may rise together.")
    elif r.bond_market_signal == "falling":
        r.rate_trend = "rising"
        r.impact_on_bonds = "negative"
        r.impact_on_growth_stocks = "negative"
        r.portfolio_implications.append("Bonds falling → rates likely rising "
                                         "→ long-duration bonds and high-multiple "
                                         "growth stocks under pressure.")

    if r.gold_signal == "rising":
        r.impact_on_gold = "positive"
        if r.dollar_signal == "falling":
            r.portfolio_implications.append("Gold rising + dollar falling → "
                                             "real-yield environment supportive of gold.")

    # Confidence
    known = sum(1 for v in (r.bond_market_signal, r.volatility_signal,
                            r.gold_signal, r.dollar_signal) if v != "N/A")
    if known >= 3:
        r.confidence = "medium"
    elif known >= 1:
        r.confidence = "low"
    else:
        r.confidence = "insufficient_data"

    # Dedup data sources
    r.data_sources = sorted(set(r.data_sources))
    return r
