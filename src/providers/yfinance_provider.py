"""
yfinance_provider.py
--------------------
yfinance/Yahoo provider. FALLBACK for quotes; PRIMARY for history.

Important labeling (per spec): yfinance data is unofficial and possibly
delayed. We never call it "official live data." The router surfaces the
provider name so the UI can show this honestly.

This wraps the existing, already-tested data_fetcher so we don't duplicate
or break the working history logic.
"""
from __future__ import annotations

from .base import QuoteRecord, HistoryRecord
from ..data_fetcher import fetch_ticker

NAME = "yfinance"


class YFinanceProvider:
    name = NAME

    def get_quote(self, ticker: str) -> QuoteRecord:
        pd_data = fetch_ticker(ticker)
        if not pd_data.ok:
            return QuoteRecord.error(ticker, NAME, pd_data.reason or "No data.")
        change = None
        if pd_data.prev_close:
            try:
                change = (pd_data.last_price / pd_data.prev_close - 1) * 100
            except Exception:
                change = None
        return QuoteRecord(
            ticker=ticker, price=pd_data.last_price, change_pct=change,
            previous_close=pd_data.prev_close, currency="USD",
            provider=NAME, timestamp=pd_data.last_price_date,
        ).validate()

    def get_history(self, ticker: str, period: str = "2y") -> HistoryRecord:
        pd_data = fetch_ticker(ticker, period=period)
        if not pd_data.ok or pd_data.history is None:
            return HistoryRecord(ticker=ticker, provider=NAME, status="ERROR",
                                 error_reason=pd_data.reason or "No history.")
        return HistoryRecord(ticker=ticker, history=pd_data.history,
                             provider=NAME, status="OK")
