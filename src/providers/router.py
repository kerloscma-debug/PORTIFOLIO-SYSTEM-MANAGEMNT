"""
router.py
---------
Provider orchestration + the single entry point the app uses for quotes.

Priority (per spec Phase 3):
  1. Finnhub  (if FINNHUB_API_KEY present)  -> primary quotes
  2. yfinance (always)                       -> fallback quotes, primary history
  3. both fail -> QuoteRecord status ERROR  -> downstream BLOCKED

Also tracks provider success/failure counts for the System Health panel,
and caches quotes (30-60s) so Streamlit reruns don't hammer the APIs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .base import QuoteRecord, HistoryRecord
from .finnhub_provider import FinnhubProvider, is_enabled as finnhub_enabled
from .yfinance_provider import YFinanceProvider

_QUOTE_TTL = 45            # seconds
_quote_cache: dict[str, tuple[float, QuoteRecord]] = {}

# health counters (reset per process)
_stats = {"finnhub_ok": 0, "finnhub_fail": 0,
          "yfinance_ok": 0, "yfinance_fail": 0,
          "last_success": None}

_finnhub = FinnhubProvider()
_yfinance = YFinanceProvider()


def finnhub_available() -> bool:
    return finnhub_enabled()


def get_stats() -> dict:
    return dict(_stats)


def _cache_get(ticker: str) -> Optional[QuoteRecord]:
    hit = _quote_cache.get(ticker)
    if hit and time.time() - hit[0] < _QUOTE_TTL:
        return hit[1]
    return None


def get_quote(ticker: str, force: bool = False) -> QuoteRecord:
    """Primary->fallback quote with caching and health tracking."""
    ticker = ticker.strip().upper()
    if not force:
        cached = _cache_get(ticker)
        if cached:
            return cached

    record: Optional[QuoteRecord] = None

    # 1. Finnhub primary
    if finnhub_enabled():
        q = _finnhub.get_quote(ticker)
        if q.ok:
            _stats["finnhub_ok"] += 1
            _stats["last_success"] = q.timestamp
            record = q
        else:
            _stats["finnhub_fail"] += 1
            # fall through to yfinance on ANY finnhub failure (incl. 429)

    # 2. yfinance fallback
    if record is None:
        q = _yfinance.get_quote(ticker)
        if q.ok:
            _stats["yfinance_ok"] += 1
            _stats["last_success"] = q.timestamp
            record = q
        else:
            _stats["yfinance_fail"] += 1
            record = q  # keep the error record for its reason

    _quote_cache[ticker] = (time.time(), record)
    return record


def get_history(ticker: str, period: str = "2y") -> HistoryRecord:
    """History always via yfinance (Finnhub free tier lacks candles)."""
    return _yfinance.get_history(ticker, period=period)
