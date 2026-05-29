"""
risk_engine.py
--------------
Risk scoring at two levels:

  1. Per-ticker risk score (0-100, higher = riskier) from volatility +
     drawdown + volume anomaly.
  2. Portfolio-level risk: concentration, weights, simple portfolio
     volatility from a returns matrix, and rule-based stress tests.

All inputs are real (volatility/drawdown come from signal_engine, which
derives them from real closes). Where an input is missing, that component
is skipped rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .signal_engine import Signals
from .utils import clamp, safe_float

# Thresholds (annualized vol %, drawdown %). Tunable, documented in README.
VOL_LOW, VOL_HIGH = 15.0, 40.0
DD_LOW, DD_HIGH = -10.0, -40.0


@dataclass
class RiskResult:
    ticker: str
    ok: bool
    reason: Optional[str] = None
    risk_score: Optional[float] = None         # 0-100, higher = riskier
    volatility_annual: Optional[float] = None
    max_drawdown: Optional[float] = None
    risk_band: Optional[str] = None            # Low / Moderate / High / Extreme


def score_risk(sig: Signals) -> RiskResult:
    """Per-ticker risk score from real volatility + drawdown (+ volume)."""
    if not sig.ok:
        return RiskResult(ticker=sig.ticker, ok=False,
                          reason=sig.reason or "No signals for risk scoring.")

    components: list[float] = []

    if sig.volatility_annual is not None:
        v = clamp((sig.volatility_annual - VOL_LOW) / (VOL_HIGH - VOL_LOW), 0, 1)
        components.append(v * 100)

    if sig.max_drawdown is not None:
        # drawdown is negative; deeper -> riskier
        d = clamp((sig.max_drawdown - DD_LOW) / (DD_HIGH - DD_LOW), 0, 1)
        components.append(d * 100)

    if sig.volume_anomaly is not None and sig.volume_anomaly > 2.0:
        # unusual volume spike adds a small risk premium
        components.append(min(100, (sig.volume_anomaly - 1) * 25))

    if not components:
        return RiskResult(ticker=sig.ticker, ok=False,
                          reason="No risk inputs available (vol/drawdown missing).")

    score = round(sum(components) / len(components), 1)
    band = ("Low" if score < 25 else
            "Moderate" if score < 50 else
            "High" if score < 75 else "Extreme")
    return RiskResult(
        ticker=sig.ticker, ok=True, risk_score=score,
        volatility_annual=sig.volatility_annual,
        max_drawdown=sig.max_drawdown, risk_band=band,
    )


@dataclass
class PortfolioRisk:
    total_value: Optional[float] = None
    weights: dict = field(default_factory=dict)        # ticker -> weight %
    top_concentration: Optional[float] = None          # largest single weight %
    n_positions: int = 0
    portfolio_volatility: Optional[float] = None        # % annualized, if computable
    risk_contributions: dict = field(default_factory=dict)  # ticker -> % of port risk
    stress_tests: dict = field(default_factory=dict)    # scenario -> $ impact
    notes: list = field(default_factory=list)


def portfolio_risk(holdings: pd.DataFrame,
                   returns_matrix: Optional[pd.DataFrame] = None,
                   stress_betas: Optional[dict] = None) -> PortfolioRisk:
    """
    holdings: DataFrame with columns ['ticker','current_value'] at minimum.
    returns_matrix: optional DataFrame of daily returns (cols = tickers) for
                    a real covariance-based portfolio vol. If absent, vol is
                    reported as None (not guessed).
    stress_betas: optional {ticker: beta_to_market}; if absent we apply the
                  scenario move uniformly as a transparent approximation and
                  say so in notes.
    """
    pr = PortfolioRisk()
    if holdings is None or holdings.empty or "current_value" not in holdings.columns:
        pr.notes.append("No holdings to assess.")
        return pr

    vals = holdings.set_index("ticker")["current_value"].apply(safe_float).dropna()
    vals = vals[vals > 0]
    total = float(vals.sum())
    if total <= 0:
        pr.notes.append("Portfolio value is zero.")
        return pr

    pr.total_value = total
    pr.n_positions = int(vals.shape[0])
    weights = (vals / total * 100).round(2)
    pr.weights = weights.to_dict()
    pr.top_concentration = float(weights.max())

    # Real covariance-based portfolio volatility, if a returns matrix is given.
    if returns_matrix is not None and not returns_matrix.empty:
        common = [t for t in vals.index if t in returns_matrix.columns]
        if len(common) >= 2:
            w = (vals[common] / vals[common].sum()).values
            cov = returns_matrix[common].cov().values * 252  # annualized
            var = float(w @ cov @ w.T)
            if var > 0:
                pr.portfolio_volatility = round(var ** 0.5 * 100, 2)
                # marginal risk contributions
                mrc = cov @ w
                rc = w * mrc
                rc_pct = rc / rc.sum() * 100 if rc.sum() != 0 else rc
                pr.risk_contributions = {
                    t: round(float(c), 2) for t, c in zip(common, rc_pct)
                }
        else:
            pr.notes.append("Not enough overlapping return history for portfolio vol.")

    # Stress tests (rule-based, transparent).
    scenarios = {
        "S&P 500 -10%": -0.10,
        "Nasdaq -10%": -0.10,
        "AI/Tech correction -20%": -0.20,
        "Volatility spike (-15% broad)": -0.15,
    }
    for name, move in scenarios.items():
        if stress_betas:
            impact = sum(
                float(vals.get(t, 0)) * stress_betas.get(t, 1.0) * move
                for t in vals.index
            )
        else:
            impact = total * move
        pr.stress_tests[name] = round(impact, 2)

    if not stress_betas:
        pr.notes.append(
            "Stress tests applied the scenario move uniformly (no per-ticker "
            "betas supplied) — treat as a first-order approximation."
        )
    return pr
