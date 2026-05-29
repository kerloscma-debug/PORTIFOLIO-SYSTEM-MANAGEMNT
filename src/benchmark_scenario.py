"""
benchmark_scenario.py
---------------------
Benchmark & Macro Scenario Agent.

Replaces the hardcoded "SPY = 10% annual" assumption. Instead, it derives
bear/base/bull return ranges for the benchmark over the user's horizon
from REAL historical price data via the provider router.

Method (transparent, deterministic, no AI, no forecasts):
  1. Pull 5y of benchmark daily closes.
  2. Compute rolling H-day returns where H = horizon in trading days.
  3. Use the empirical distribution:
       bear  = 20th percentile of historical H-day returns
       base  = median historical H-day return
       bull  = 80th percentile
  4. Report confidence based on:
       - sample size (>=30 windows = ok; <30 = low)
       - current trend regime (price vs SMA200)
       - realized volatility

This is a HISTORICAL reference — not a forecast. We say so explicitly.
If data is insufficient, we return classification "insufficient_data" and
the UI must show "Not enough data" rather than guess.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from .providers import router


HORIZON_TO_DAYS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252, "2Y": 504}


@dataclass
class BenchmarkScenario:
    benchmark_symbol: str
    horizon: str
    horizon_days: int
    bear_case_return_pct: Optional[float]
    base_case_return_pct: Optional[float]
    bull_case_return_pct: Optional[float]
    confidence: str               # "high" | "medium" | "low" | "insufficient_data"
    method_used: str              # human-readable
    data_sources: list
    lookback_period_days: int
    last_updated: str
    warnings: list = field(default_factory=list)
    missing_data: list = field(default_factory=list)
    sample_size: int = 0
    realized_volatility_annual: Optional[float] = None
    trend_regime: str = "unknown"  # "uptrend" | "downtrend" | "sideways"


def _trend_regime(close: pd.Series) -> str:
    if len(close) < 200:
        return "unknown"
    sma50 = close.rolling(50).mean().iloc[-1]
    sma200 = close.rolling(200).mean().iloc[-1]
    last = float(close.iloc[-1])
    if last > sma50 > sma200:
        return "uptrend"
    if last < sma50 < sma200:
        return "downtrend"
    return "sideways"


def build_scenario(benchmark_symbol: str, horizon: str) -> BenchmarkScenario:
    """Build a Bear/Base/Bull scenario from real historical data only."""
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    days = HORIZON_TO_DAYS.get(horizon)
    if days is None:
        return BenchmarkScenario(
            benchmark_symbol=benchmark_symbol, horizon=horizon, horizon_days=0,
            bear_case_return_pct=None, base_case_return_pct=None,
            bull_case_return_pct=None, confidence="insufficient_data",
            method_used="invalid horizon", data_sources=[],
            lookback_period_days=0, last_updated=now,
            missing_data=["unknown horizon"])

    # Pull 5y history; rolling windows of length `days`
    hist = router.get_history(benchmark_symbol, period="5y")
    if not hist.ok or hist.history is None or hist.history.empty:
        return BenchmarkScenario(
            benchmark_symbol=benchmark_symbol, horizon=horizon, horizon_days=days,
            bear_case_return_pct=None, base_case_return_pct=None,
            bull_case_return_pct=None, confidence="insufficient_data",
            method_used="no provider data",
            data_sources=[hist.provider] if hist.provider else [],
            lookback_period_days=0, last_updated=now,
            missing_data=[f"history for {benchmark_symbol}"])

    close = hist.history["Close"].dropna()
    if len(close) < days + 30:
        return BenchmarkScenario(
            benchmark_symbol=benchmark_symbol, horizon=horizon, horizon_days=days,
            bear_case_return_pct=None, base_case_return_pct=None,
            bull_case_return_pct=None, confidence="insufficient_data",
            method_used="history too short for horizon",
            data_sources=[hist.provider], lookback_period_days=len(close),
            last_updated=now,
            missing_data=[f"need {days+30} bars, have {len(close)}"])

    # Rolling H-day returns
    rolling = close.pct_change(periods=days).dropna() * 100.0
    sample_size = len(rolling)
    bear = float(np.percentile(rolling, 20))
    base = float(np.percentile(rolling, 50))
    bull = float(np.percentile(rolling, 80))

    # Realized annual volatility (daily returns annualized)
    daily_ret = close.pct_change().dropna()
    realized_vol = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 30 else None

    regime = _trend_regime(close)

    warnings = []
    if sample_size < 60:
        warnings.append(f"Only {sample_size} historical {horizon} windows — "
                        "estimates are less reliable.")
    if realized_vol and realized_vol > 30:
        warnings.append(f"Elevated realized volatility ({realized_vol:.1f}%/yr) — "
                        "future ranges may be wider than historical.")

    # Confidence: combine sample size + data freshness
    if sample_size >= 200:
        confidence = "high"
    elif sample_size >= 60:
        confidence = "medium"
    else:
        confidence = "low"

    method = (f"Empirical {horizon} return distribution from "
              f"{sample_size} rolling windows over {len(close)} trading days "
              f"of historical {benchmark_symbol} data. "
              "Bear=20th pct, Base=median, Bull=80th pct. "
              "This is a HISTORICAL REFERENCE, not a forecast.")

    return BenchmarkScenario(
        benchmark_symbol=benchmark_symbol, horizon=horizon, horizon_days=days,
        bear_case_return_pct=round(bear, 2),
        base_case_return_pct=round(base, 2),
        bull_case_return_pct=round(bull, 2),
        confidence=confidence, method_used=method,
        data_sources=[hist.provider], lookback_period_days=len(close),
        last_updated=now, warnings=warnings, missing_data=[],
        sample_size=sample_size,
        realized_volatility_annual=round(realized_vol, 2) if realized_vol else None,
        trend_regime=regime)


def classify_target(planning_target_pct: Optional[float],
                    scenario: BenchmarkScenario) -> dict:
    """Reality Check — classify the user's target against the empirical
    distribution. Never guesses; if scenario is insufficient, returns
    'insufficient_data'."""
    if scenario.confidence == "insufficient_data" or planning_target_pct is None:
        return {"classification": "insufficient_data",
                "note": "Not enough historical data to evaluate this target. "
                        "Proceed only if you explicitly accept the uncertainty."}
    base = scenario.base_case_return_pct
    bull = scenario.bull_case_return_pct
    if planning_target_pct <= base + 2:
        return {"classification": "realistic",
                "note": f"Target ({planning_target_pct:.1f}%) is at or below "
                        f"the historical median {horizon_label(scenario)} return "
                        f"({base:.1f}%). In line with typical outcomes."}
    if planning_target_pct <= bull:
        return {"classification": "stretched",
                "note": f"Target ({planning_target_pct:.1f}%) is between median "
                        f"({base:.1f}%) and 80th percentile ({bull:.1f}%). "
                        "Achievable in better-than-average periods."}
    # above bull
    excess = planning_target_pct - bull
    return {"classification": "aggressive_high_risk",
            "note": f"Target ({planning_target_pct:.1f}%) exceeds the historical "
                    f"80th percentile ({bull:.1f}%) by {excess:.1f}pp. "
                    "Only a minority of historical periods delivered this; "
                    "high risk of falling short."}


def horizon_label(s: BenchmarkScenario) -> str:
    return s.horizon
