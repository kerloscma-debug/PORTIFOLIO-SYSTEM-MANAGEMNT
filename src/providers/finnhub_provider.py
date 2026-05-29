"""
finnhub_provider.py
-------------------
Finnhub quote provider. PRIMARY source when FINNHUB_API_KEY is present.

Key resolution order (never hardcoded, never logged, never shown in UI):
  1. st.secrets["FINNHUB_API_KEY"]   (Streamlit Cloud)
  2. os.environ["FINNHUB_API_KEY"]   (local / Railway)

Finnhub's free /quote endpoint returns current price (c), change% (dp),
prev close (pc), open (o), high (h), low (l), and a unix timestamp (t).
Finnhub does NOT give long history on the free tier, so history falls back
to yfinance via the router — this provider only does quotes.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

import requests

from .base import QuoteRecord, HistoryRecord, utc_now_iso

NAME = "finnhub"
_BASE = "https://finnhub.io/api/v1"


def _api_key() -> Optional[str]:
    return resolve_key()[0]


def resolve_key() -> tuple[Optional[str], str]:
    """
    Resolve the Finnhub key and report its source (Phase 1).
    Priority: Streamlit secrets -> environment variable -> runtime session.
    Returns (key_or_None, source_label). NEVER returns/logs the key elsewhere.
    """
    # 1. Streamlit secrets
    try:
        import streamlit as st
        k = st.secrets.get("FINNHUB_API_KEY")  # type: ignore
        if k:
            return str(k).strip(), "Streamlit secrets"
    except Exception:
        pass
    # 2. Environment variable
    k = os.environ.get("FINNHUB_API_KEY", "").strip()
    if k:
        return k, "Environment variable"
    # 3. Runtime session input
    try:
        import streamlit as st
        rk = st.session_state.get("FINNHUB_API_KEY_RUNTIME")
        if rk:
            return str(rk).strip(), "Runtime session"
    except Exception:
        pass
    return None, "Missing"


def get_finnhub_api_key() -> tuple[Optional[str], str]:
    """Public alias used by the APIs page."""
    return resolve_key()


def is_enabled() -> bool:
    return _api_key() is not None


def test_connection() -> tuple[bool, str]:
    """Test Finnhub with AAPL. Returns (ok, safe_message). Never shows the key."""
    key, source = resolve_key()
    if not key:
        return False, "No Finnhub key configured."
    try:
        q = FinnhubProvider().get_quote("AAPL")
    except Exception as exc:
        return False, f"Finnhub test failed: {exc}"
    if q.ok:
        return True, f"Finnhub connected successfully (source: {source})."
    return False, f"Finnhub test failed: {q.error_reason or 'unknown error'}"


class FinnhubProvider:
    name = NAME

    def get_quote(self, ticker: str) -> QuoteRecord:
        key = _api_key()
        if not key:
            return QuoteRecord.error(ticker, NAME, "No Finnhub API key configured.")
        try:
            r = requests.get(f"{_BASE}/quote",
                             params={"symbol": ticker, "token": key},
                             timeout=10)
        except Exception as exc:
            return QuoteRecord.error(ticker, NAME, f"Network error: {exc}")

        if r.status_code == 429:
            return QuoteRecord.error(ticker, NAME, "Finnhub rate limit (429).")
        if r.status_code == 401:
            return QuoteRecord.error(ticker, NAME, "Invalid Finnhub API key (401).")
        if r.status_code != 200:
            return QuoteRecord.error(ticker, NAME, f"HTTP {r.status_code}.")

        try:
            d = r.json()
        except Exception:
            return QuoteRecord.error(ticker, NAME, "Bad JSON from Finnhub.")

        # Finnhub returns c=0 for unknown symbols -> treat as missing.
        price = d.get("c")
        if not price:
            return QuoteRecord.error(ticker, NAME,
                                     "Symbol not found or no quote.")
        ts = d.get("t")
        ts_iso = (datetime.fromtimestamp(ts, tz=timezone.utc)
                  .replace(microsecond=0).isoformat() if ts else utc_now_iso())
        return QuoteRecord(
            ticker=ticker, price=price, change_pct=d.get("dp"),
            previous_close=d.get("pc"), open=d.get("o"),
            high=d.get("h"), low=d.get("l"), currency="USD",
            provider=NAME, timestamp=ts_iso,
        ).validate()

    def get_history(self, ticker: str, period: str = "2y") -> HistoryRecord:
        # Free tier has no reliable candles; defer history to yfinance.
        return HistoryRecord(ticker=ticker, provider=NAME, status="MISSING",
                             error_reason="History deferred to fallback provider.")
