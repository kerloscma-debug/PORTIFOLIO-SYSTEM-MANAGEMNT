"""
portfolio_engine.py
-------------------
Portfolio math built on top of real prices + decisions.

Responsibilities:
  - Value holdings (qty * current price), compute gain/loss & allocation %.
  - Compare current vs target weights -> rebalance suggestions.
  - Compute a 1-100 Portfolio Health Score and classify a market regime.

Prices come from the data fetcher (real). If a holding's price is blocked,
its row is flagged and excluded from totals rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .data_fetcher import PriceData
from .signal_engine import Signals
from .risk_engine import RiskResult
from .decision_engine import Decision
from .utils import safe_float

REQUIRED_HOLDING_COLS = ["ticker", "quantity", "avg_cost"]


@dataclass
class HealthScore:
    score: Optional[float] = None         # 1-100
    regime: str = "Unknown"               # Bullish/Neutral/Defensive/High Risk/Crisis
    components: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def value_holdings(holdings: pd.DataFrame,
                   prices: dict[str, PriceData]) -> pd.DataFrame:
    """
    Add current_price, current_value, gain/loss, allocation % to holdings.
    Rows whose price is blocked get current_price=NaN and a data_ok=False flag.
    """
    df = holdings.copy()
    for col in REQUIRED_HOLDING_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    cur_price, data_ok = [], []
    for _, row in df.iterrows():
        tk = str(row["ticker"]).strip().upper()
        pdat = prices.get(tk)
        if pdat is not None and pdat.ok and pdat.last_price is not None:
            cur_price.append(pdat.last_price)
            data_ok.append(True)
        else:
            cur_price.append(float("nan"))
            data_ok.append(False)

    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["quantity"] = df["quantity"].apply(safe_float)
    df["avg_cost"] = df["avg_cost"].apply(safe_float)
    df["current_price"] = cur_price
    df["data_ok"] = data_ok
    df["current_value"] = (df["quantity"] * df["current_price"]).round(2)
    df["cost_basis"] = (df["quantity"] * df["avg_cost"]).round(2)
    df["gain_loss"] = (df["current_value"] - df["cost_basis"]).round(2)
    df["gain_loss_pct"] = (
        (df["current_value"] / df["cost_basis"] - 1) * 100
    ).round(2)

    total = df.loc[df["data_ok"], "current_value"].sum()
    df["allocation_pct"] = (
        (df["current_value"] / total * 100).round(2) if total > 0 else float("nan")
    )
    return df


def rebalance(holdings_valued: pd.DataFrame) -> pd.DataFrame:
    """
    Compare allocation_pct vs target_weight (if present) and suggest action.
    target_weight is optional; if absent, that row gets a neutral suggestion.
    """
    df = holdings_valued.copy()
    if "target_weight" not in df.columns:
        df["target_weight"] = pd.NA

    suggestions, deltas = [], []
    for _, row in df.iterrows():
        tgt = safe_float(row.get("target_weight"))
        cur = safe_float(row.get("allocation_pct"))
        if not row.get("data_ok", False):
            suggestions.append("DATA BLOCKED")
            deltas.append(float("nan"))
            continue
        if tgt is None or cur is None:
            suggestions.append("NO TARGET SET")
            deltas.append(float("nan"))
            continue
        delta = round(cur - tgt, 2)
        deltas.append(delta)
        if delta > 5:
            suggestions.append(f"TRIM ~{delta:.1f}% (overweight)")
        elif delta < -5:
            suggestions.append(f"ADD ~{abs(delta):.1f}% (underweight)")
        else:
            suggestions.append("IN BALANCE")
    df["weight_delta"] = deltas
    df["rebalance_action"] = suggestions
    return df


def health_score(decisions: list[Decision],
                 risks: list[RiskResult],
                 n_positions: int,
                 top_concentration: Optional[float]) -> HealthScore:
    """
    Composite 1-100 score + regime classification from real, computed inputs.
    Each component contributes only if data exists; data quality is itself
    a scored component (per spec).
    """
    hs = HealthScore()
    comp = {}

    usable = [d for d in decisions if not d.blocked]
    total = len(decisions)
    data_quality = (len(usable) / total * 100) if total else 0
    comp["data_quality"] = round(data_quality, 1)

    if usable:
        moms = [d.momentum_score for d in usable if d.momentum_score is not None]
        trends = [d.trend_score for d in usable if d.trend_score is not None]
        comp["momentum"] = round(sum(moms) / len(moms), 1) if moms else None
        comp["trend"] = round(sum(trends) / len(trends), 1) if trends else None
        # share of names in healthy decision states
        good = sum(1 for d in usable if d.label in ("ACCUMULATE", "HOLD"))
        comp["breadth"] = round(good / len(usable) * 100, 1)
    else:
        comp["momentum"] = comp["trend"] = comp["breadth"] = None

    risk_scores = [r.risk_score for r in risks if r.ok and r.risk_score is not None]
    # invert: lower risk -> higher health contribution
    comp["risk_health"] = round(100 - sum(risk_scores) / len(risk_scores), 1) if risk_scores else None

    # diversification: more positions + lower concentration -> better
    if top_concentration is not None and n_positions > 0:
        div = max(0, 100 - top_concentration) * 0.5 + min(50, n_positions * 5)
        comp["diversification"] = round(min(100, div), 1)
    else:
        comp["diversification"] = None

    present = [v for v in comp.values() if v is not None]
    if present:
        score = round(sum(present) / len(present), 1)
        hs.score = max(1, min(100, score))

    # Regime from score + breadth
    s = hs.score or 0
    breadth = comp.get("breadth") or 0
    if s >= 70 and breadth >= 60:
        hs.regime = "Bullish"
    elif s >= 55:
        hs.regime = "Neutral"
    elif s >= 40:
        hs.regime = "Defensive"
    elif s >= 25:
        hs.regime = "High Risk"
    else:
        hs.regime = "Crisis"

    hs.components = comp
    if data_quality < 100:
        hs.notes.append(
            f"{total - len(usable)} of {total} names are data-blocked; "
            "health reflects only verified names."
        )
    return hs
