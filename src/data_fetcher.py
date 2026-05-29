"""
data_fetcher.py
---------------
The ONLY module that talks to the outside world (yfinance).

Design rules baked in here:
  1. Everything returned carries a source + timestamp (provenance).
  2. Missing / empty / stale data returns DataResult.bad(...) — never a guess.
  3. Results are cached briefly so the dashboard doesn't hammer yfinance
     on every Streamlit rerun.

If you later add Finnhub / FMP / Alpha Vantage (Phase 7), you add them
HERE as additional sources behind the same DataResult interface. Nothing
downstream needs to change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
except Exception:  # ImportError or any failure on import (e.g. Py3.14 issues)
    yf = None

from .utils import (
    DataResult,
    is_stale,
    safe_float,
    to_utc_iso,
)

SOURCE_NAME = "yfinance"

# Simple in-process TTL cache: ticker -> (fetched_at_epoch, payload)
_CACHE: dict[str, tuple[float, "PriceData"]] = {}
_CACHE_TTL_SECONDS = 600  # 10 minutes


@dataclass
class PriceData:
    """
    A bundle of everything we managed to fetch for one ticker.

    history is a DataFrame indexed by date with at least a 'Close' column.
    Any field can be a 'bad' DataResult if that specific piece was missing.
    """
    ticker: str
    ok: bool
    reason: Optional[str]
    source: str
    fetched_at: str
    # Real fields (only meaningful when ok=True):
    last_price: Optional[float] = None
    last_price_date: Optional[str] = None
    prev_close: Optional[float] = None
    history: Optional[pd.DataFrame] = None
    long_name: Optional[str] = None
    quote_type: Optional[str] = None        # EQUITY / ETF / etc.
    sector: Optional[str] = None
    # Optional fundamentals (may be None — never invented):
    trailing_pe: Optional[float] = None
    market_cap: Optional[float] = None
    avg_volume: Optional[float] = None

    @classmethod
    def blocked(cls, ticker: str, reason: str) -> "PriceData":
        return cls(
            ticker=ticker,
            ok=False,
            reason=reason,
            source=SOURCE_NAME,
            fetched_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        )


def _from_cache(ticker: str) -> Optional[PriceData]:
    hit = _CACHE.get(ticker.upper())
    if not hit:
        return None
    fetched_at, payload = hit
    if time.time() - fetched_at > _CACHE_TTL_SECONDS:
        return None
    return payload


def _store_cache(ticker: str, payload: PriceData) -> None:
    _CACHE[ticker.upper()] = (time.time(), payload)


def fetch_ticker(ticker: str, period: str = "2y", force: bool = False) -> PriceData:
    """
    Fetch full data for a single ticker.

    Returns a PriceData. If anything essential is missing or stale, the
    PriceData comes back ok=False with a reason and NO invented numbers.

    period: how much history to pull (default 2y gives room for SMA200 +
            12M returns with margin).
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return PriceData.blocked(ticker, "Empty ticker symbol.")

    if yf is None:
        return PriceData.blocked(
            ticker, "yfinance not installed — cannot fetch real data."
        )

    if not force:
        cached = _from_cache(ticker)
        if cached is not None:
            return cached

    # --- pull history (this is the load-bearing data) ---
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=period, auto_adjust=False)
    except Exception as exc:  # network, rate-limit, bad symbol, etc.
        return PriceData.blocked(ticker, f"Fetch error: {exc}")

    if hist is None or hist.empty or "Close" not in hist.columns:
        return PriceData.blocked(
            ticker, "No price history returned (delisted, wrong symbol, or rate-limited)."
        )

    hist = hist.dropna(subset=["Close"])
    if hist.empty:
        return PriceData.blocked(ticker, "Price history had no usable closes.")

    # Last close + its date
    last_row_date = hist.index[-1]
    if hasattr(last_row_date, "to_pydatetime"):
        last_dt = last_row_date.to_pydatetime()
    else:
        last_dt = datetime.now(timezone.utc)
    last_price_date = to_utc_iso(last_dt)

    last_price = safe_float(hist["Close"].iloc[-1])
    if last_price is None:
        return PriceData.blocked(ticker, "Last close was not a valid number.")

    # STALENESS GATE — refuse to trade on old data.
    if is_stale(last_price_date):
        return PriceData.blocked(
            ticker,
            f"Latest price is stale (dated {last_price_date[:10]}). "
            "Recommendation blocked.",
        )

    prev_close = (
        safe_float(hist["Close"].iloc[-2]) if len(hist) >= 2 else None
    )

    # --- best-effort metadata (NEVER blocks; just stays None if absent) ---
    long_name = quote_type = sector = None
    trailing_pe = market_cap = avg_volume = None
    try:
        info = t.info or {}
        long_name = info.get("longName") or info.get("shortName")
        quote_type = info.get("quoteType")
        sector = info.get("sector")
        trailing_pe = safe_float(info.get("trailingPE"))
        market_cap = safe_float(info.get("marketCap"))
        avg_volume = safe_float(info.get("averageVolume"))
    except Exception:
        # Metadata is optional. Its absence must not invent or block anything.
        pass

    payload = PriceData(
        ticker=ticker,
        ok=True,
        reason=None,
        source=SOURCE_NAME,
        fetched_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        last_price=last_price,
        last_price_date=last_price_date,
        prev_close=prev_close,
        history=hist,
        long_name=long_name,
        quote_type=quote_type,
        sector=sector,
        trailing_pe=trailing_pe,
        market_cap=market_cap,
        avg_volume=avg_volume,
    )
    _store_cache(ticker, payload)
    return payload


def fetch_many(tickers: list[str], period: str = "2y") -> dict[str, PriceData]:
    """Fetch several tickers; returns {TICKER: PriceData}."""
    out: dict[str, PriceData] = {}
    for tk in tickers:
        tk_clean = (tk or "").strip().upper()
        if not tk_clean:
            continue
        out[tk_clean] = fetch_ticker(tk_clean, period=period)
    return out


def benchmark_series(period: str = "2y") -> dict[str, Optional[pd.Series]]:
    """
    Fetch benchmark close series for relative-strength math.
    Returns {'SPY': Series|None, 'QQQ': Series|None}.
    None means RS-vs-that-benchmark will be reported as unavailable.
    """
    out: dict[str, Optional[pd.Series]] = {}
    for bench in ("SPY", "QQQ"):
        pd_ = fetch_ticker(bench, period=period)
        out[bench] = pd_.history["Close"] if pd_.ok and pd_.history is not None else None
    return out
