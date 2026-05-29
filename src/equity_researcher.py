"""
equity_researcher.py  (Phase 4)
-------------------------------
Rule-based equity research. Pure: takes a ticker, returns a structured
markdown report built ONLY from verified data we can fetch. Never
recommends BUY/SELL, never invents targets or conviction.

Mode label: "rule-based" (would be "ai-assisted" if/when an LLM is added).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from .data_fetcher import fetch_ticker
from .providers import router
from .signal_engine import compute_signals
from .risk_engine import score_risk
from .utils import fmt_money, fmt_pct, fmt_num


def _na(x):
    """Display helper — converts any missing value to 'N/A'."""
    if x is None:
        return "N/A"
    try:
        import math
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return "N/A"
    except Exception:
        pass
    s = str(x).strip()
    return "N/A" if not s or s.lower() in ("nan", "none", "nat") else s


def generate_report(symbol: str) -> dict:
    """
    Produce a structured rule-based report for one ticker.
    Returns {'symbol', 'mode', 'sources', 'markdown', 'data_quality'}.
    """
    sym = symbol.strip().upper()
    sources = []
    quality_issues = []

    # 1. Quote (Finnhub primary -> yfinance fallback)
    quote = router.get_quote(sym)
    if quote.ok:
        sources.append(quote.provider)
    else:
        quality_issues.append(
            f"Quote unavailable: {quote.error_reason or 'no provider succeeded'}")

    # 2. History + signals (yfinance)
    pdat = fetch_ticker(sym, period="2y")
    sig = None
    risk = None
    if pdat.ok:
        sources.append(pdat.source)
        benches = router.get_history("SPY"), router.get_history("QQQ")
        spy = benches[0].history["Close"] if benches[0].ok else None
        qqq = benches[1].history["Close"] if benches[1].ok else None
        sig = compute_signals(pdat, spy=spy, qqq=qqq)
        if sig.ok:
            risk = score_risk(sig)
    else:
        quality_issues.append(f"History unavailable: {pdat.reason}")

    # ----- assemble markdown -----
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    md = [f"# Equity Research Report — {sym}",
          f"_Generated: {now} · Mode: rule-based · Decision-support only_\n"]

    # 1. Overview
    md.append("## 1. Overview")
    if pdat.ok:
        md.append(f"- **Name:** {_na(pdat.long_name)}")
        md.append(f"- **Type:** {_na(pdat.quote_type)}")
        md.append(f"- **Sector:** {_na(pdat.sector)}")
    else:
        md.append("- Overview data unavailable.")

    # 3. Market data snapshot
    md.append("\n## 2. Market Data Snapshot")
    md.append(f"- **Current price:** {fmt_money(quote.price) if quote.ok else 'N/A'}")
    md.append(f"- **Daily change:** {fmt_pct(quote.change_pct) if quote.ok and quote.change_pct is not None else 'N/A'}")
    md.append(f"- **Previous close:** {fmt_money(quote.previous_close) if quote.ok else 'N/A'}")
    md.append(f"- **Open / High / Low:** "
              f"{fmt_money(quote.open) if quote.ok else 'N/A'} / "
              f"{fmt_money(quote.high) if quote.ok else 'N/A'} / "
              f"{fmt_money(quote.low) if quote.ok else 'N/A'}")
    md.append(f"- **Data source:** {_na(quote.provider)} · **As of:** {_na(quote.timestamp)}")

    # 4-5. Valuation (whatever yfinance gave us — no inventions)
    md.append("\n## 3. Valuation Metrics")
    if pdat.ok:
        md.append(f"- **Trailing P/E:** {fmt_num(pdat.trailing_pe) if pdat.trailing_pe else 'N/A'}")
        md.append(f"- **Market cap:** {fmt_money(pdat.market_cap) if pdat.market_cap else 'N/A'}")
        md.append(f"- **Average volume:** {fmt_num(pdat.avg_volume, 0) if pdat.avg_volume else 'N/A'}")
    else:
        md.append("- Valuation metrics unavailable.")

    # 6-9. Trailing returns + trend + momentum
    md.append("\n## 4. Historical Performance & Trend")
    if sig and sig.ok:
        md.append(f"- **1M return:** {fmt_pct(sig.ret_1m) if sig.ret_1m is not None else 'N/A'}")
        md.append(f"- **3M return:** {fmt_pct(sig.ret_3m) if sig.ret_3m is not None else 'N/A'}")
        md.append(f"- **6M return:** {fmt_pct(sig.ret_6m) if sig.ret_6m is not None else 'N/A'}")
        md.append(f"- **12M return:** {fmt_pct(sig.ret_12m) if sig.ret_12m is not None else 'N/A'}")
        md.append(f"- **Trend status:** {_na(sig.trend_status)}")
        md.append(f"- **Momentum score (0-100):** {fmt_num(sig.momentum_score) if sig.momentum_score is not None else 'N/A'}")
        md.append(f"- **RS vs SPY (6M):** {fmt_pct(sig.rs_vs_spy) if sig.rs_vs_spy is not None else 'N/A'}")
        md.append(f"- **RS vs QQQ (6M):** {fmt_pct(sig.rs_vs_qqq) if sig.rs_vs_qqq is not None else 'N/A'}")
    else:
        md.append("- Trend/momentum unavailable (insufficient history).")

    # 10. Risk
    md.append("\n## 5. Risk Indicators")
    if risk and risk.ok:
        md.append(f"- **Annualized volatility:** {fmt_pct(risk.volatility_annual) if risk.volatility_annual else 'N/A'}")
        md.append(f"- **Max drawdown:** {fmt_pct(risk.max_drawdown) if risk.max_drawdown else 'N/A'}")
        md.append(f"- **Risk score (0-100, higher=riskier):** {fmt_num(risk.risk_score)} ({risk.risk_band})")
    else:
        md.append("- Risk metrics unavailable.")

    # 11. Bull/Base/Bear (deterministic from real history — no predictions)
    md.append("\n## 6. Scenario Reference (historical, not a forecast)")
    if sig and sig.ok and risk and risk.ok:
        md.append("Based on the last 2y of price action — these are realized "
                  "historical ranges, not predictions:")
        md.append(f"- **Bear reference:** drawdown reached "
                  f"{fmt_pct(risk.max_drawdown) if risk.max_drawdown else 'N/A'}")
        md.append(f"- **Base reference:** 12M trailing return "
                  f"{fmt_pct(sig.ret_12m) if sig.ret_12m is not None else 'N/A'}")
        md.append(f"- **Bull reference:** best 1M move within window "
                  f"(volatility {fmt_pct(risk.volatility_annual) if risk.volatility_annual else 'N/A'})")
    else:
        md.append("- Scenario references unavailable.")

    # 12-13. Catalysts + Risks (rule-derived flags only — no narratives)
    md.append("\n## 7. Rule-Based Flags")
    flags = []
    if sig and sig.ok:
        if sig.trend_status == "Bearish":
            flags.append("🔴 Price below SMA200 — broken long-term trend.")
        elif sig.trend_status == "Strong Uptrend":
            flags.append("🟢 Price above SMA50 above SMA200 — confirmed uptrend.")
        if sig.rs_vs_spy is not None and sig.rs_vs_spy < -10:
            flags.append("🔴 Underperforming SPY by >10pp on 6M relative strength.")
        if sig.rs_vs_spy is not None and sig.rs_vs_spy > 10:
            flags.append("🟢 Outperforming SPY by >10pp on 6M.")
        if sig.volume_anomaly and sig.volume_anomaly > 2:
            flags.append(f"⚠️ Volume anomaly: latest volume {sig.volume_anomaly:.1f}× 20-day average.")
    if risk and risk.ok and risk.risk_band in ("High", "Extreme"):
        flags.append(f"⚠️ Risk band: {risk.risk_band} (vol/drawdown elevated).")
    if not flags:
        flags.append("No rule-based flags raised.")
    for f in flags:
        md.append(f"- {f}")

    # 14. Data quality
    md.append("\n## 8. Data Quality")
    if not quality_issues:
        md.append("- All required inputs present.")
    else:
        for q in quality_issues:
            md.append(f"- ⚠️ {q}")

    # 15-16. Sources + timestamp
    md.append("\n## 9. Sources & Methodology")
    md.append(f"- **Providers used:** {', '.join(set(sources)) or 'N/A'}")
    md.append("- **Method:** Rule-based aggregation of real market data. "
              "No AI-generated content. No BUY/SELL recommendation. "
              "All targets, scenarios, and flags are derived from historical data only.")
    md.append(f"- **Generated:** {now}")

    md.append("\n---\n_Decision-support only. Final decisions are yours._")

    return {
        "symbol": sym, "mode": "rule-based",
        "sources": ", ".join(set(sources)) or "none",
        "markdown": "\n".join(md),
        "data_quality": "ok" if not quality_issues else "partial",
    }
