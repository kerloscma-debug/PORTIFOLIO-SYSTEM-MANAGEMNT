"""
signal_engine.py
----------------
Pure, rule-based signal math. No data fetching, no opinions.

Input : a PriceData (real history) + optional benchmark series.
Output: a Signals object holding every calculated metric the spec lists.

Every number here is DERIVED from the real Close series. Where a metric
cannot be computed (not enough history, missing benchmark), the field is
None — never a filled-in guess. The decision engine treats None inputs
as reasons to downgrade or block, not as zeros.

Trading-day approximations used for return windows:
    1M ~ 21 sessions, 3M ~ 63, 6M ~ 126, 12M ~ 252.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd

from .data_fetcher import PriceData
from .utils import safe_float

WINDOWS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}


@dataclass
class Signals:
    ticker: str
    ok: bool
    reason: Optional[str] = None

    # Returns over trailing windows (percent)
    ret_1m: Optional[float] = None
    ret_3m: Optional[float] = None
    ret_6m: Optional[float] = None
    ret_12m: Optional[float] = None

    # Moving averages and price-vs-MA relationships
    sma50: Optional[float] = None
    sma200: Optional[float] = None
    price_vs_sma50: Optional[float] = None    # % above/below SMA50
    price_vs_sma200: Optional[float] = None    # % above/below SMA200

    # Relative strength vs benchmarks (excess 6M return, percentage points)
    rs_vs_spy: Optional[float] = None
    rs_vs_qqq: Optional[float] = None

    # Risk-ish raw measures
    volatility_annual: Optional[float] = None  # % annualized daily-return stdev
    max_drawdown: Optional[float] = None        # % (negative number)
    volume_anomaly: Optional[float] = None      # latest vol / 20d avg vol (ratio)

    # Trend classification string
    trend_status: Optional[str] = None  # "Strong Uptrend"/"Weak"/"Bearish"/"Unknown"

    # Composite scores (0-100)
    momentum_score: Optional[float] = None
    trend_score: Optional[float] = None

    def as_dict(self) -> dict:
        return asdict(self)


def _trailing_return(close: pd.Series, sessions: int) -> Optional[float]:
    if len(close) <= sessions:
        return None
    past = safe_float(close.iloc[-(sessions + 1)])
    now = safe_float(close.iloc[-1])
    if past is None or now is None or past == 0:
        return None
    return (now / past - 1.0) * 100.0


def _max_drawdown(close: pd.Series) -> Optional[float]:
    if len(close) < 2:
        return None
    arr = close.dropna().values.astype(float)
    if arr.size < 2:
        return None
    running_max = np.maximum.accumulate(arr)
    drawdowns = (arr - running_max) / running_max
    return float(drawdowns.min() * 100.0)


def _annual_vol(close: pd.Series) -> Optional[float]:
    rets = close.pct_change().dropna()
    if len(rets) < 20:
        return None
    daily = float(rets.std())
    if math.isnan(daily):
        return None
    return daily * math.sqrt(252) * 100.0


def _volume_anomaly(hist: pd.DataFrame) -> Optional[float]:
    if "Volume" not in hist.columns or len(hist) < 21:
        return None
    vol = hist["Volume"].dropna()
    if len(vol) < 21:
        return None
    avg20 = float(vol.iloc[-21:-1].mean())
    latest = float(vol.iloc[-1])
    if avg20 <= 0:
        return None
    return latest / avg20


def _relative_strength(close: pd.Series, bench: Optional[pd.Series],
                       sessions: int = 126) -> Optional[float]:
    """Excess trailing-window return vs a benchmark, in percentage points."""
    if bench is None:
        return None
    own = _trailing_return(close, sessions)
    # align benchmark to comparable window
    bench = bench.dropna()
    if own is None or len(bench) <= sessions:
        return None
    b_now = safe_float(bench.iloc[-1])
    b_past = safe_float(bench.iloc[-(sessions + 1)])
    if b_now is None or b_past is None or b_past == 0:
        return None
    bench_ret = (b_now / b_past - 1.0) * 100.0
    return own - bench_ret


def _trend_status(price: float, sma50: Optional[float],
                  sma200: Optional[float]) -> str:
    """
    Spec logic:
      Strong uptrend if price > SMA50 and SMA50 > SMA200
      Weak trend     if price < SMA50
      Bearish        if price < SMA200
    """
    if sma200 is not None and price < sma200:
        return "Bearish"
    if sma50 is not None and sma200 is not None and price > sma50 and sma50 > sma200:
        return "Strong Uptrend"
    if sma50 is not None and price < sma50:
        return "Weak"
    if sma50 is not None and price > sma50:
        return "Uptrend"
    return "Unknown"


def _momentum_score(s: Signals) -> Optional[float]:
    """
    Blend trailing returns + relative strength into 0-100.
    Built only from available components; if NONE are available -> None.
    """
    parts: list[float] = []
    # Each return mapped through a soft scale; +20% over window -> ~strong.
    for r in (s.ret_3m, s.ret_6m, s.ret_12m):
        if r is not None:
            parts.append(50 + max(-50, min(50, r * 1.5)))
    for rs in (s.rs_vs_spy, s.rs_vs_qqq):
        if rs is not None:
            parts.append(50 + max(-50, min(50, rs * 2.0)))
    if not parts:
        return None
    return round(sum(parts) / len(parts), 1)


def _trend_score(s: Signals) -> Optional[float]:
    base = {
        "Strong Uptrend": 85.0,
        "Uptrend": 65.0,
        "Weak": 35.0,
        "Bearish": 15.0,
        "Unknown": None,
    }.get(s.trend_status)
    if base is None:
        return None
    # nudge by distance above/below SMA50
    if s.price_vs_sma50 is not None:
        base += max(-15, min(15, s.price_vs_sma50 * 0.5))
    return round(max(0, min(100, base)), 1)


def compute_signals(pd_data: PriceData,
                    spy: Optional[pd.Series] = None,
                    qqq: Optional[pd.Series] = None) -> Signals:
    """Main entry: turn real PriceData into a full Signals object."""
    if not pd_data.ok or pd_data.history is None:
        return Signals(ticker=pd_data.ticker, ok=False,
                       reason=pd_data.reason or "No price data.")

    hist = pd_data.history
    close = hist["Close"].dropna()
    if len(close) < 30:
        return Signals(ticker=pd_data.ticker, ok=False,
                       reason="Not enough history (<30 sessions) for signals.")

    price = safe_float(close.iloc[-1])
    sma50 = safe_float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma200 = safe_float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

    s = Signals(ticker=pd_data.ticker, ok=True)
    s.ret_1m = _trailing_return(close, WINDOWS["1M"])
    s.ret_3m = _trailing_return(close, WINDOWS["3M"])
    s.ret_6m = _trailing_return(close, WINDOWS["6M"])
    s.ret_12m = _trailing_return(close, WINDOWS["12M"])
    s.sma50, s.sma200 = sma50, sma200
    s.price_vs_sma50 = (price / sma50 - 1) * 100 if sma50 else None
    s.price_vs_sma200 = (price / sma200 - 1) * 100 if sma200 else None
    s.rs_vs_spy = _relative_strength(close, spy)
    s.rs_vs_qqq = _relative_strength(close, qqq)
    s.volatility_annual = _annual_vol(close)
    s.max_drawdown = _max_drawdown(close)
    s.volume_anomaly = _volume_anomaly(hist)
    s.trend_status = _trend_status(price, sma50, sma200)
    s.momentum_score = _momentum_score(s)
    s.trend_score = _trend_score(s)
    return s
