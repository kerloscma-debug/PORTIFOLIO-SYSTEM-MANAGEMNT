"""
governance.py  (Phase 11)
-------------------------
Portfolio Governance & Coherence Agent.

Internal investment-logic governance — NOT legal compliance.
Checks coherence between allocation, mandate, macro regime, focus,
risk profile, asset preference.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class GovernanceCheck:
    coherence_status: str = "Coherent"  # Coherent / Mostly coherent / Conflicting / Insufficient data
    warnings: list = field(default_factory=list)
    hedge_positions: list = field(default_factory=list)
    contradiction_flags: list = field(default_factory=list)
    thesis_alignment_score: int = 100   # 0..100
    diversification_quality: str = "Balanced"
    recommended_adjustments: list = field(default_factory=list)


def check_coherence(plan, mandate, macro=None) -> GovernanceCheck:
    """Run governance checks on a plan. Pure function, no I/O."""
    g = GovernanceCheck()
    if plan is None or plan.allocation is None or plan.allocation.empty:
        g.coherence_status = "Insufficient data"
        g.warnings.append("No allocation to check.")
        return g

    alloc = plan.allocation.copy()
    non_cash = alloc[alloc["role"] != "Reserve"]
    if non_cash.empty:
        g.coherence_status = "Insufficient data"
        g.warnings.append("Allocation has no non-cash positions to evaluate.")
        g.diversification_quality = "Under-diversified"
        return g

    n_pos = len(non_cash)
    # Concentration check
    max_w = float(non_cash["allocation_pct"].max())
    if max_w > 30:
        g.contradiction_flags.append(
            f"High single-name concentration: top position is {max_w:.1f}%.")
        g.thesis_alignment_score -= 15

    # Diversification quality
    if n_pos < 3:
        g.diversification_quality = "Under-diversified"
        g.warnings.append(f"Only {n_pos} positions — increases idiosyncratic risk.")
        g.thesis_alignment_score -= 10
    elif n_pos > 15:
        g.diversification_quality = "Over-diversified"
        g.warnings.append(f"{n_pos} positions — may dilute thesis.")
        g.thesis_alignment_score -= 5

    # Hedge / defensive sanity vs focus
    focus = (mandate.focus or "").lower()
    if focus in ("ai/tech", "growth") and "asset_type" in non_cash.columns:
        bond_like = non_cash[non_cash["symbol"].astype(str).str.upper().isin(
            ["BND","AGG","TLT","IEF","SHY","GLD","TIP"])]
        bond_w = float(bond_like["allocation_pct"].sum()) if not bond_like.empty else 0.0
        if bond_w > 25:
            g.contradiction_flags.append(
                f"Focus is {mandate.focus} but {bond_w:.0f}% in defensive "
                "assets — either label them as Hedge with size budget, or "
                "reduce.")
            g.thesis_alignment_score -= 15
        elif bond_w > 0:
            g.hedge_positions.append(
                f"Defensive allocation: {bond_w:.0f}% in bond/gold ETFs "
                "(reasonable as hedge for growth-focused mandate).")

    # Cash level sanity
    cash_w = float(alloc[alloc["role"] == "Reserve"]["allocation_pct"].sum())
    if cash_w > 50:
        g.warnings.append(f"Cash reserve is {cash_w:.0f}% — high. "
                          "Consider whether this is intentional.")
        g.thesis_alignment_score -= 5

    # Macro-aware nudges (if macro available)
    if macro is not None:
        if (macro.volatility_signal == "rising"
                and mandate.risk_profile == "Aggressive"
                and cash_w < 10):
            g.warnings.append("Macro: volatility rising. Aggressive profile "
                              "with low cash reserve adds drawdown risk.")
            g.recommended_adjustments.append(
                "Consider increasing cash reserve or adding a hedge.")
        if (macro.rate_trend == "rising"
                and focus in ("ai/tech", "growth")):
            g.warnings.append("Macro: rates rising — pressure on high-multiple "
                              "growth stocks. Confirm thesis still holds.")

    # Final status
    if g.contradiction_flags:
        g.coherence_status = ("Conflicting" if len(g.contradiction_flags) >= 2
                              else "Mostly coherent with warnings")
    elif g.warnings:
        g.coherence_status = "Mostly coherent with warnings"

    g.thesis_alignment_score = max(0, min(100, g.thesis_alignment_score))
    return g
