"""
investment_manager.py  (Phase 5)
--------------------------------
Rule-based portfolio review. Takes a session + universe and emits a
structured markdown review covering allocation, concentration,
diversification, and CANDIDATE actions (Watch / Add / Hold / Trim / Exit).

Never places trades. Never claims certainty. Every candidate carries
evidence (which signal triggered it) and a stated risk consideration.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from .data_fetcher import fetch_ticker
from .providers import router
from .signal_engine import compute_signals
from .risk_engine import score_risk
from .decision_engine import decide
from .benchmark_engine import assess_target
from .utils import fmt_money, fmt_pct, fmt_num, safe_float


def _na(x):
    if x is None:
        return "N/A"
    s = str(x).strip()
    return "N/A" if not s or s.lower() in ("nan", "none", "nat") else s


def review_portfolio(session: dict, universe_symbols: list,
                     actual_positions_df: Optional[pd.DataFrame] = None) -> dict:
    """
    session: dict from db.get_sessions().to_dict('records')[i]
    universe_symbols: list of tickers from db.get_universe_symbols(uid)
    actual_positions_df: from db.actual_positions(session_id), may be empty
    """
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    sym_list = [s.upper() for s in universe_symbols if s]

    # ---- analyse each symbol with real engines (no inventions) ----
    benches = router.get_history("SPY"), router.get_history("QQQ")
    spy = benches[0].history["Close"] if benches[0].ok else None
    qqq = benches[1].history["Close"] if benches[1].ok else None

    rows = []
    blocked = 0
    for sym in sym_list:
        pdat = fetch_ticker(sym, period="2y")
        if not pdat.ok:
            rows.append({"symbol": sym, "decision": "BLOCKED",
                         "reason": pdat.reason or "no data",
                         "price": None, "momentum": None, "risk": None,
                         "trend": "N/A", "rs_spy": None})
            blocked += 1
            continue
        sig = compute_signals(pdat, spy=spy, qqq=qqq)
        risk = score_risk(sig)
        d = decide(pdat, sig, risk)
        rows.append({
            "symbol": sym, "decision": d.label, "reason": d.reason,
            "price": pdat.last_price,
            "momentum": sig.momentum_score if sig.ok else None,
            "risk": risk.risk_score if risk.ok else None,
            "trend": sig.trend_status if sig.ok else "N/A",
            "rs_spy": sig.rs_vs_spy if sig.ok else None,
        })
    universe_df = pd.DataFrame(rows)

    # ---- benchmark assessment for the session target ----
    assess = assess_target(
        session.get("benchmark", "SPY"),
        session.get("benchmark_expected_return"),
        session.get("required_alpha"),
        session.get("required_return"))

    # ---- portfolio-level views (concentration, allocation) ----
    have_actual = actual_positions_df is not None and not actual_positions_df.empty
    alloc_rows = []
    total_cost = 0.0
    if have_actual:
        for _, p in actual_positions_df.iterrows():
            qty = safe_float(p["quantity"]) or 0
            avg = safe_float(p["avg_cost"]) or 0
            cost = qty * avg
            alloc_rows.append({"symbol": p["ticker"], "cost_basis": cost})
            total_cost += cost
        for r in alloc_rows:
            r["weight_pct"] = (r["cost_basis"] / total_cost * 100) if total_cost > 0 else 0
    alloc_df = pd.DataFrame(alloc_rows)

    # ---- candidates: map deterministic decision labels to ACTIONS ----
    # mapping: ACCUMULATE -> Add candidate; HOLD -> Hold; WATCH -> Watch;
    # REDUCE -> Trim; EXIT -> Exit; BLOCKED -> blocked
    action_map = {"ACCUMULATE": "Add", "HOLD": "Hold", "WATCH": "Watch",
                  "REDUCE": "Trim", "EXIT": "Exit", "BLOCKED": "Blocked"}
    held_set = set(actual_positions_df["ticker"].str.upper().tolist()) if have_actual else set()
    candidates = []
    for _, r in universe_df.iterrows():
        action = action_map.get(r["decision"], "Watch")
        owned = r["symbol"] in held_set
        # if owned and ACCUMULATE, we keep "Add" but flag overlap
        candidates.append({
            "Symbol": r["symbol"],
            "Owned": "Yes" if owned else "No",
            "Action": action,
            "Trend": r["trend"],
            "Momentum": fmt_num(r["momentum"]) if r["momentum"] is not None else "N/A",
            "Risk": fmt_num(r["risk"]) if r["risk"] is not None else "N/A",
            "RS vs SPY": fmt_pct(r["rs_spy"]) if r["rs_spy"] is not None else "N/A",
            "Reason / Evidence": r["reason"],
        })
    cand_df = pd.DataFrame(candidates)

    # ---- concentration check ----
    concentration_notes = []
    if not alloc_df.empty:
        top = alloc_df.nlargest(1, "weight_pct")
        if not top.empty and top.iloc[0]["weight_pct"] > 25:
            concentration_notes.append(
                f"⚠️ {top.iloc[0]['symbol']} is {top.iloc[0]['weight_pct']:.1f}% "
                "of invested capital — high single-name concentration.")
        if len(alloc_df) < 5:
            concentration_notes.append(
                f"⚠️ Only {len(alloc_df)} positions — diversification limited.")

    # ---- assemble markdown ----
    md = []
    md.append(f"# Portfolio Review — {_na(session.get('session_name'))}")
    md.append(f"_Generated: {now} · Mode: rule-based · Decision-support only_\n")

    md.append("## 1. Session Mandate")
    md.append(f"- **Benchmark:** {_na(session.get('benchmark'))}")
    md.append(f"- **Horizon:** {_na(session.get('horizon'))}")
    md.append(f"- **Starting cash:** {fmt_money(session.get('starting_cash'))}")
    md.append(f"- **Target return:** {fmt_pct(session.get('required_return')) if session.get('required_return') is not None else 'N/A'}")
    md.append(f"- **Required alpha:** {fmt_pct(session.get('required_alpha')) if session.get('required_alpha') is not None else 'N/A'}")

    md.append("\n## 2. Benchmark Assessment")
    badge = {"realistic": "🟢", "stretched": "🟡", "unrealistic": "🔴",
             "unknown": "⚪"}.get(assess.classification, "⚪")
    md.append(f"- **Target classification:** {badge} **{assess.classification.upper()}**")
    md.append(f"- {assess.note}")

    md.append("\n## 3. Current Allocation")
    if alloc_df.empty:
        md.append("- No trades logged yet. Allocation review unavailable.")
    else:
        for _, r in alloc_df.iterrows():
            md.append(f"- **{r['symbol']}**: {fmt_money(r['cost_basis'])} ({r['weight_pct']:.1f}%)")
        md.append(f"- **Total invested (cost basis):** {fmt_money(total_cost)}")

    md.append("\n## 4. Concentration & Diversification")
    if concentration_notes:
        for n in concentration_notes:
            md.append(f"- {n}")
    else:
        md.append("- No major concentration flags raised.")

    md.append(f"\n## 5. Candidates ({len(cand_df)} symbols from universe)")
    if cand_df.empty:
        md.append("- Universe empty.")
    else:
        # Markdown table
        md.append("| Symbol | Owned | Action | Trend | Momentum | Risk | RS vs SPY | Reason |")
        md.append("|---|---|---|---|---|---|---|---|")
        for _, r in cand_df.iterrows():
            reason = (r["Reason / Evidence"] or "")[:80]
            md.append(f"| {r['Symbol']} | {r['Owned']} | {r['Action']} | "
                      f"{r['Trend']} | {r['Momentum']} | {r['Risk']} | "
                      f"{r['RS vs SPY']} | {reason} |")

    md.append("\n## 6. Data Quality")
    md.append(f"- Symbols analyzed: {len(universe_df)} · blocked due to missing data: {blocked}")

    md.append("\n## 7. Methodology")
    md.append("- Rule-based aggregation of real market data via the provider router.")
    md.append("- Candidate actions are deterministic outputs of the existing "
              "rule cascade (trend + momentum + relative strength + risk). "
              "They are NOT instructions to trade. No certainty is claimed.")
    md.append(f"- Generated: {now}")
    md.append("\n---\n_Decision-support only. Final decisions are yours._")

    return {"mode": "rule-based", "markdown": "\n".join(md),
            "candidates_df": cand_df, "allocation_df": alloc_df}
