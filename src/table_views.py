"""
table_views.py  (Phase 4-5)
---------------------------
Pure display helpers: decision badges, short reasons, column sets.
No Streamlit, no data — just string mapping. Fully testable.
"""
from __future__ import annotations

_BADGE = {
    "ACCUMULATE": "🟢 ADD",
    "HOLD": "🟡 HOLD",
    "WATCH": "🟡 WATCH",
    "REDUCE": "🔴 TRIM",
    "EXIT": "🔴 EXIT",
    "BLOCKED": "⚪ BLOCKED",
}


def decision_badge(decision: str) -> str:
    """Map a decision label to a compact color-coded badge."""
    return _BADGE.get((decision or "").strip().upper(), "⚪ —")


def short_reason(reason: str) -> str:
    """Condense a long rule reason into a few words for compact tables."""
    if not reason:
        return "—"
    r = reason.lower()
    if "below" in r and "sma200" in r.replace("200-day", "sma200"):
        return "Below SMA200 + weak RS"
    if "below its 200-day" in r:
        return "Below SMA200 + weak RS"
    if "confirmed uptrend" in r or ("uptrend" in r and "positive" in r):
        return "Uptrend + positive momentum"
    if "constructive" in r or "isn't strong enough" in r or "not strong enough" in r:
        return "Mixed momentum"
    if "weakened" in r or "broke below" in r:
        return "Weakening trend"
    if "mixed or inconclusive" in r or "inconclusive" in r:
        return "Inconclusive signals"
    if "unavailable" in r or "blocked" in r:
        return "Data blocked"
    # fallback: first 6 words
    words = reason.split()
    return " ".join(words[:6]) + ("…" if len(words) > 6 else "")


COMPACT_COLS = ["Action", "Ticker", "Price", "Daily %", "Paper P/L",
                "Paper P/L %", "Paper Qty", "Avg Cost", "Provider", "Status"]

DETAILED_COLS = ["Action", "Ticker", "Name", "Type", "Price", "Daily %",
                 "1M %", "3M %", "6M %", "12M %", "RS vs SPY", "RS vs QQQ",
                 "Vol Anomaly", "Trend", "Momentum", "Risk", "Decision",
                 "Reason", "Provider", "Data Time", "Status",
                 "Paper Qty", "Avg Cost", "Last Buy Price",
                 "If Sold Now P/L", "If Sold Now %"]
