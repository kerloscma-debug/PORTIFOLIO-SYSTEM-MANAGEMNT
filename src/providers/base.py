"""
base.py
-------
Normalized data objects + the provider interface every source implements.

QuoteRecord is the single shape all providers return, so the router and the
UI never care which source produced a quote. status is the load-bearing
field: OK / STALE / MISSING / ERROR. Anything not OK must block downstream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

import pandas as pd


def _bad_number(x) -> bool:
    """True if x is None/NaN/inf/zero/negative — i.e. not a usable price."""
    if x is None:
        return True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return True
    return math.isnan(f) or math.isinf(f) or f <= 0


@dataclass
class QuoteRecord:
    ticker: str
    price: Optional[float] = None
    change_pct: Optional[float] = None
    previous_close: Optional[float] = None
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    currency: Optional[str] = None
    provider: str = "—"
    timestamp: Optional[str] = None          # ISO string
    status: str = "MISSING"                   # OK / STALE / MISSING / ERROR
    error_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "OK"

    @classmethod
    def error(cls, ticker: str, provider: str, reason: str) -> "QuoteRecord":
        return cls(ticker=ticker, provider=provider, status="ERROR",
                   error_reason=reason)

    def validate(self) -> "QuoteRecord":
        """Enforce price validity. Invalid price => ERROR (blocks downstream)."""
        if _bad_number(self.price):
            self.status = "ERROR"
            self.error_reason = self.error_reason or "Invalid or missing price."
            self.price = None
        elif self.status == "MISSING":
            self.status = "OK"
        return self


@dataclass
class HistoryRecord:
    ticker: str
    history: Optional[pd.DataFrame] = None    # indexed by date, has 'Close'
    provider: str = "—"
    status: str = "MISSING"
    error_reason: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "OK" and self.history is not None and not self.history.empty


class DataProvider(Protocol):
    """Interface every provider implements."""
    name: str
    def get_quote(self, ticker: str) -> QuoteRecord: ...
    def get_history(self, ticker: str, period: str = "2y") -> HistoryRecord: ...


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
