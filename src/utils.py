"""
utils.py
--------
Shared helpers used across the whole system.

The most important thing in this file is the DATA VALIDITY CONTRACT.

Rule from the project spec:
    "If data is missing, stale, or invalid: Return 'Data unavailable —
     recommendation blocked.'  Do NOT invent prices/valuations/signals."

We enforce that structurally. The data fetcher never returns a silently-
guessed number. It returns a DataResult object that is EITHER:
    - ok=True  with a real value + source + timestamp, OR
    - ok=False with a reason string.

Every downstream engine (signal/risk/decision) is required to check
.ok before using a value. If anything it depends on is not ok, the
decision becomes "BLOCKED" with the reason surfaced to the user.

This means a missing data point can never quietly become a fake
recommendation. It can only ever become an explicit block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# How stale a price is allowed to be before we refuse to trade on it.
# yfinance daily data can lag; intraday/close data older than this many
# calendar days is treated as stale and blocks recommendations.
MAX_PRICE_STALENESS_DAYS = 5

# The single canonical message the spec asks for.
DATA_UNAVAILABLE_MSG = "Data unavailable — recommendation blocked."


@dataclass
class DataResult:
    """
    A single piece of data with full provenance.

    ok        : was real data obtained?
    value     : the value (only meaningful if ok=True)
    source    : where it came from, e.g. "yfinance"
    timestamp : when the underlying data is from (UTC ISO string)
    reason    : if ok=False, why it failed
    """
    ok: bool
    value: Any = None
    source: Optional[str] = None
    timestamp: Optional[str] = None
    reason: Optional[str] = None

    @classmethod
    def good(cls, value: Any, source: str, timestamp: str) -> "DataResult":
        return cls(ok=True, value=value, source=source, timestamp=timestamp)

    @classmethod
    def bad(cls, reason: str) -> "DataResult":
        return cls(ok=False, reason=reason)


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (no microseconds)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def to_utc_iso(dt: datetime) -> str:
    """Normalize any datetime to a UTC ISO string."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def is_stale(timestamp_iso: str, max_days: int = MAX_PRICE_STALENESS_DAYS) -> bool:
    """
    True if the given ISO timestamp is older than max_days from now.
    Used to block trading on stale prices.
    """
    try:
        ts = datetime.fromisoformat(timestamp_iso)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        # If we can't even parse the timestamp, treat as stale.
        return True
    age = datetime.now(timezone.utc) - ts
    return age.days > max_days


def safe_float(x: Any) -> Optional[float]:
    """
    Convert to float, returning None for NaN/inf/None/garbage.
    Used so a NaN from a data source never propagates as a 'number'.
    """
    try:
        if x is None:
            return None
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def pct(numerator: float, denominator: float) -> Optional[float]:
    """Percentage change helper that refuses to divide by zero/None."""
    n = safe_float(numerator)
    d = safe_float(denominator)
    if n is None or d is None or d == 0:
        return None
    return (n / d - 1.0) * 100.0


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a value into [low, high]."""
    return max(low, min(high, value))


def fmt_money(x: Optional[float]) -> str:
    f = safe_float(x)
    return "—" if f is None else f"${f:,.2f}"


def fmt_pct(x: Optional[float]) -> str:
    f = safe_float(x)
    return "—" if f is None else f"{f:+.2f}%"


def fmt_num(x: Optional[float], decimals: int = 2) -> str:
    f = safe_float(x)
    return "—" if f is None else f"{f:,.{decimals}f}"


@dataclass
class Provenance:
    """
    Bundles the provenance every recommendation must carry, per spec:
    data source, data timestamp, price used.
    """
    source: str = "—"
    data_timestamp: str = "—"
    price_used: Optional[float] = None
    metrics_used: dict = field(default_factory=dict)
