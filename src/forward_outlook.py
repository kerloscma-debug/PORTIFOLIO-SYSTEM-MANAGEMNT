"""
forward_outlook.py  (Phase 7 + Phase 10)
----------------------------------------
Forward Market Outlook component.

If a web-search provider is configured (TAVILY/BRAVE/SERPAPI/NEWS), this
module would call the Institutional Outlook Collector. Without one, it
returns an explicit "unavailable" status — NEVER fabricates forecasts.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class ForwardOutlook:
    available: bool = False
    forward_bear_pct: Optional[float] = None
    forward_base_pct: Optional[float] = None
    forward_bull_pct: Optional[float] = None
    forecast_confidence: str = "not_available"   # high/medium/low/not_available
    sources: list = field(default_factory=list)
    missing_components: list = field(default_factory=list)
    methodology: str = ""
    last_updated: str = ""


def search_provider_configured() -> bool:
    return any(os.environ.get(k) for k in (
        "TAVILY_API_KEY", "BRAVE_SEARCH_API_KEY",
        "SERPAPI_API_KEY", "NEWS_API_KEY"))


def build_outlook(benchmark: str, horizon: str,
                  historical_scenario=None,
                  macro_regime=None) -> ForwardOutlook:
    """
    Build forward outlook by blending available sources. If no search key,
    the institutional component is missing — we surface that explicitly.
    """
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    o = ForwardOutlook(last_updated=now)

    if not search_provider_configured():
        o.available = False
        o.forecast_confidence = "not_available"
        o.missing_components = [
            "institutional_outlook (no search API key configured)",
            "broker/research-platform outlook",
            "rates/yield-curve expectations (FRED key not configured)",
        ]
        o.methodology = ("Forward outlook requires a search provider for "
                         "institutional forecasts. None configured. "
                         "Historical-only scenario is used by Mr. Alpha.")
        if macro_regime is not None:
            o.sources.append(f"macro_regime ({macro_regime.confidence})")
        return o

    # Path when search provider IS configured — placeholder for the full
    # Institutional Outlook Collector (Phase 9). Returns explicit "stub".
    o.available = False
    o.forecast_confidence = "low"
    o.missing_components = [
        "Institutional Outlook Collector network calls (Phase 9 — not yet "
        "wired even though a search key is present)."
    ]
    o.methodology = ("Search provider detected, but the Institutional Outlook "
                     "Collector network implementation is pending.")
    return o
