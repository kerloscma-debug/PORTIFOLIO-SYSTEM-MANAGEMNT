"""
scheduler.py  (OPTIONAL — Phase 7)
----------------------------------
Headless daily run. NO browser, NO Streamlit needed.

What it does:
  1. Reads the watchlist (and holdings) from the database.
  2. Fetches REAL data, computes signals/risk/decisions (same engines the
     dashboard uses — single source of truth, no duplicated logic).
  3. Saves recommendations to the database.
  4. Sends Telegram alerts ONLY for decisions that changed (via alerts.py).

Run locally:
    python scheduler.py

Run on Railway as a Cron service (see README "Telegram + daily alerts").
If Telegram env vars are absent, it still runs and saves data — it just
sends nothing. Nothing here depends on any AI service.
"""

from __future__ import annotations

import sys

from src import database as db
from src.data_fetcher import fetch_many, benchmark_series
from src.signal_engine import compute_signals
from src.risk_engine import score_risk
from src.decision_engine import decide
from src import alerts


def run_once() -> int:
    """Run a full analysis pass. Returns number of alerts sent."""
    db.get_engine()  # ensure tables exist

    watchlist = db.get_watchlist()
    holdings = db.get_holdings()
    tickers = sorted(set(watchlist) | set(
        holdings["ticker"].astype(str).str.upper().tolist()
        if not holdings.empty else []
    ))

    if not tickers:
        print("Nothing to analyze (empty watchlist and holdings).")
        return 0

    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}")
    prices = fetch_many(tickers)
    benches = benchmark_series()
    spy, qqq = benches.get("SPY"), benches.get("QQQ")

    decisions = []
    blocked = 0
    for tk in tickers:
        pdat = prices.get(tk)
        if pdat is None:
            continue
        sig = compute_signals(pdat, spy=spy, qqq=qqq)
        risk = score_risk(sig)
        d = decide(pdat, sig, risk)
        decisions.append(d)

        if pdat.ok:
            db.save_price_point(tk, pdat.last_price, pdat.last_price_date, pdat.source)
        if sig.ok:
            db.save_signal_snapshot(tk, sig.momentum_score, sig.trend_score,
                                    risk.risk_score if risk.ok else None)
        db.save_recommendation(d)
        if d.blocked:
            blocked += 1
        print(f"  {tk:6s} -> {d.label}")

    sent = alerts.process_decisions(decisions, db)

    print(f"\nDone. {len(decisions)} analyzed, {blocked} blocked, "
          f"{len(sent)} alert(s) sent.")
    if sent:
        for s in sent:
            print(f"  ALERT: {s}")
    if not alerts.is_configured():
        print("  (Telegram not configured — set TELEGRAM_BOT_TOKEN & "
              "TELEGRAM_CHAT_ID to enable alerts.)")

    db.log("INFO", f"scheduler run: {len(decisions)} analyzed, {len(sent)} alerts")
    return len(sent)


if __name__ == "__main__":
    try:
        run_once()
    except Exception as exc:
        print(f"Scheduler error: {exc}", file=sys.stderr)
        sys.exit(1)
