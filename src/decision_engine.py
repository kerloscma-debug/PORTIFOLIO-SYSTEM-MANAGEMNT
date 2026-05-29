"""
decision_engine.py
------------------
Turns (real data + signals + risk) into a rule-based decision, with the
full audit trail the spec demands.

Decision labels (exact, per spec):
    ACCUMULATE, HOLD, WATCH, REDUCE, EXIT
plus the explicit gate:
    BLOCKED  -> "Data unavailable — recommendation blocked."

Every Decision carries the four required sections:
    1. verified_data      (price, source, timestamp)
    2. calculated_signals (the metrics used)
    3. interpretation     (what the rules read from the signals)
    4. recommendation     (label + reason + which rule fired)

The rules are deterministic. There is no subjective scoring and no Claude
call anywhere in this path — this is what runs in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .data_fetcher import PriceData
from .signal_engine import Signals
from .risk_engine import RiskResult
from .utils import DATA_UNAVAILABLE_MSG, fmt_money, fmt_pct, fmt_num

VALID_LABELS = ["ACCUMULATE", "HOLD", "WATCH", "REDUCE", "EXIT", "BLOCKED"]


@dataclass
class Decision:
    ticker: str
    label: str                       # one of VALID_LABELS
    reason: str                      # plain-language why
    rule_fired: str                  # which rule produced the label
    # --- four required sections ---
    verified_data: dict = field(default_factory=dict)
    calculated_signals: dict = field(default_factory=dict)
    interpretation: str = ""
    # provenance, surfaced explicitly
    source: str = "—"
    data_timestamp: str = "—"
    price_used: Optional[float] = None
    momentum_score: Optional[float] = None
    trend_score: Optional[float] = None
    risk_score: Optional[float] = None

    @property
    def blocked(self) -> bool:
        return self.label == "BLOCKED"


def _blocked(ticker: str, reason: str, source: str = "—",
             ts: str = "—") -> Decision:
    return Decision(
        ticker=ticker, label="BLOCKED",
        reason=f"{DATA_UNAVAILABLE_MSG} ({reason})",
        rule_fired="data_gate",
        interpretation="One or more required inputs were missing/stale, "
                       "so no recommendation is produced.",
        source=source, data_timestamp=ts,
    )


def decide(pd_data: PriceData, sig: Signals, risk: RiskResult) -> Decision:
    """Apply deterministic rules. Block first if data is not trustworthy."""

    # ---- DATA GATE ----
    if not pd_data.ok:
        return _blocked(pd_data.ticker, pd_data.reason or "no price data",
                        pd_data.source, pd_data.fetched_at)
    if not sig.ok:
        return _blocked(pd_data.ticker, sig.reason or "no signals",
                        pd_data.source, pd_data.last_price_date or "—")

    price = pd_data.last_price
    ts = pd_data.last_price_date or "—"

    verified = {
        "ticker": pd_data.ticker,
        "name": pd_data.long_name or "—",
        "asset_type": pd_data.quote_type or "—",
        "price_used": price,
        "price_display": fmt_money(price),
        "source": pd_data.source,
        "data_timestamp": ts,
    }
    signals_view = {
        "ret_1m": sig.ret_1m, "ret_3m": sig.ret_3m,
        "ret_6m": sig.ret_6m, "ret_12m": sig.ret_12m,
        "price_vs_sma50": sig.price_vs_sma50,
        "price_vs_sma200": sig.price_vs_sma200,
        "rs_vs_spy": sig.rs_vs_spy, "rs_vs_qqq": sig.rs_vs_qqq,
        "trend_status": sig.trend_status,
        "volatility_annual": sig.volatility_annual,
        "max_drawdown": sig.max_drawdown,
        "volume_anomaly": sig.volume_anomaly,
        "momentum_score": sig.momentum_score,
        "trend_score": sig.trend_score,
        "risk_score": risk.risk_score if risk.ok else None,
    }

    trend = sig.trend_status
    mom = sig.momentum_score
    rs_spy = sig.rs_vs_spy

    # Helper booleans used by the rule cascade.
    strong_momentum = (
        sig.ret_3m is not None and sig.ret_6m is not None and
        sig.ret_3m > 0 and sig.ret_6m > 0 and
        rs_spy is not None and rs_spy > 0
    )
    momentum_weak = (mom is not None and mom < 45)
    below_sma50 = (sig.price_vs_sma50 is not None and sig.price_vs_sma50 < 0)
    below_sma200 = (sig.price_vs_sma200 is not None and sig.price_vs_sma200 < 0)
    rs_negative = (rs_spy is not None and rs_spy < 0)

    # ---- RULE CASCADE (ordered; first match wins) ----
    # Most protective rules first.
    if below_sma200 and rs_negative:
        label = "EXIT"
        rule = "price<SMA200 AND relative strength vs SPY negative"
        reason = ("Price is below its 200-day average and it is "
                  "underperforming SPY — trend and leadership both broken.")
    elif momentum_weak and below_sma50:
        label = "REDUCE"
        rule = "momentum weak AND price<SMA50"
        reason = ("Momentum has weakened and price broke below the 50-day "
                  "average — trim exposure.")
    elif trend == "Strong Uptrend" and strong_momentum:
        label = "ACCUMULATE"
        rule = "Strong Uptrend AND positive 3M/6M returns beating SPY"
        reason = ("Confirmed uptrend (price>SMA50>SMA200) with positive "
                  "3M/6M momentum and outperformance vs SPY.")
    elif trend in ("Strong Uptrend", "Uptrend"):
        label = "HOLD"
        rule = "constructive trend, momentum not strong enough to add"
        reason = ("Trend is constructive but momentum/leadership isn't strong "
                  "enough to add — hold the position.")
    else:
        label = "WATCH"
        rule = "no decisive trend/momentum signal"
        reason = ("Signals are mixed or inconclusive — keep on watch, no "
                  "action yet.")

    interpretation = (
        f"Trend: {trend}. "
        f"Momentum score: {fmt_num(mom)}. "
        f"RS vs SPY: {fmt_pct(rs_spy)}. "
        f"Risk: {risk.risk_band if risk.ok else '—'} "
        f"({fmt_num(risk.risk_score) if risk.ok else '—'})."
    )

    return Decision(
        ticker=pd_data.ticker, label=label, reason=reason, rule_fired=rule,
        verified_data=verified, calculated_signals=signals_view,
        interpretation=interpretation,
        source=pd_data.source, data_timestamp=ts, price_used=price,
        momentum_score=mom, trend_score=sig.trend_score,
        risk_score=risk.risk_score if risk.ok else None,
    )
