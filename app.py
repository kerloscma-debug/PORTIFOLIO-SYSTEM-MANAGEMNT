"""
app.py — U.S. Portfolio Monitor (upgraded)
==========================================
Rule-based stock research, comparison, and portfolio decision-support.
No paid AI APIs in production. Real data only; missing/stale -> BLOCKED.

Data providers (see src/providers/): Finnhub primary when FINNHUB_API_KEY
is set, yfinance/Yahoo (unofficial, possibly delayed) as fallback + history.

Pages:
  Market Overview · Stock Search · Compare Stocks · Watchlist Signals ·
  Portfolio Holdings · Rebalancing · Risk Dashboard · Recommendation Log ·
  Export Reports
"""
from __future__ import annotations

import io
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="U.S. Portfolio Monitor", layout="wide")
st.caption("App loaded successfully")  # startup marker — confirms render begins

# Guard the heavier imports: if anything fails to import (e.g. a library issue
# on a new Python version), show a visible error instead of a blank screen.
try:
    from src import database as db
    from src.data_fetcher import fetch_many, benchmark_series, fetch_ticker
    from src.signal_engine import compute_signals
    from src.risk_engine import score_risk, portfolio_risk
    from src.decision_engine import decide
    from src.portfolio_engine import value_holdings, rebalance, health_score
    from src.utils import fmt_money, fmt_pct, fmt_num
    from src import alerts
    from src.tickers import parse_tickers, classify_tokens
    from src.providers import router
    from src import paper_engine as pe
    from src.table_views import decision_badge, short_reason
    from src.providers.finnhub_provider import get_finnhub_api_key, test_connection
    from src import benchmark_engine as be
    from src import equity_researcher as er
    from src import investment_manager as im
    from src import manager_orchestrator as mo
    from src import benchmark_scenario as bs
    import plotly.graph_objects as go
except Exception as _import_err:
    st.error("App failed to start while importing modules:")
    st.exception(_import_err)
    st.stop()

DEFAULT_WATCHLIST = ["SPY", "QQQ", "DIA", "IWM", "XLK", "XLF", "XLE",
                     "XLV", "XLI", "XLY", "XLP", "SMH", "SOXX", "VGT"]
DECISION_LABELS = ["ACCUMULATE", "HOLD", "WATCH", "REDUCE", "EXIT", "BLOCKED"]
PERIOD_SESSIONS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252, "2Y": 504}


# --------------------------------------------------------------------------
# Display safety helpers (Phase 11 — never show nan/None/inf)
# --------------------------------------------------------------------------
def clean_cell(x, critical: bool = False):
    if x is None:
        return "BLOCKED" if critical else "—"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "BLOCKED" if critical else "—"
    if isinstance(x, str) and x.strip().lower() in (
            "nan", "none", "nat", "inf", "-inf", ""):
        return "BLOCKED" if critical else "—"
    return x


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df.copy().replace([np.inf, -np.inf], np.nan)
    return out.where(pd.notna(out), "—")


# --------------------------------------------------------------------------
# Core analysis — provider-aware. Persistence here is de-duplicated at the
# DB layer (Phase 12), so reruns won't spam the recommendation log.
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def analyze(tickers: tuple[str, ...]) -> pd.DataFrame:
    benches = benchmark_series()
    spy, qqq = benches.get("SPY"), benches.get("QQQ")
    rows = []
    for tk in tickers:
        quote = router.get_quote(tk)          # Finnhub->yfinance->error
        hist_rec = router.get_history(tk)      # yfinance history
        pdat = fetch_ticker(tk) if hist_rec.ok else None

        if pdat is not None and pdat.ok:
            sig = compute_signals(pdat, spy=spy, qqq=qqq)
            risk = score_risk(sig)
            d = decide(pdat, sig, risk)
            db.save_price_point(tk, pdat.last_price, pdat.last_price_date, pdat.source)
            if sig.ok:
                db.save_signal_snapshot(tk, sig.momentum_score, sig.trend_score,
                                        risk.risk_score if risk.ok else None)
            db.save_recommendation(d)
            rows.append({
                "Ticker": tk,
                "Name": pdat.long_name or "—",
                "Type": pdat.quote_type or "—",
                "Price": quote.price if quote.ok else pdat.last_price,
                "Daily %": quote.change_pct,
                "1M %": sig.ret_1m, "3M %": sig.ret_3m,
                "6M %": sig.ret_6m, "12M %": sig.ret_12m,
                "RS vs SPY": sig.rs_vs_spy, "RS vs QQQ": sig.rs_vs_qqq,
                "Vol Anomaly": sig.volume_anomaly,
                "Trend": sig.trend_status,
                "Momentum": sig.momentum_score,
                "Risk": risk.risk_score if risk.ok else None,
                "Decision": d.label, "Reason": d.reason,
                "Provider": quote.provider if quote.ok else pdat.source,
                "Data Time": (quote.timestamp if quote.ok else pdat.last_price_date),
                "Status": quote.status if quote.ok else "OK",
            })
        else:
            reason = quote.error_reason or "Data unavailable."
            rows.append({
                "Ticker": tk, "Name": "—", "Type": "—",
                "Price": None, "Daily %": None,
                "1M %": None, "3M %": None, "6M %": None, "12M %": None,
                "RS vs SPY": None, "RS vs QQQ": None, "Vol Anomaly": None,
                "Trend": "—", "Momentum": None, "Risk": None,
                "Decision": "BLOCKED",
                "Reason": f"Data unavailable — recommendation blocked. ({reason})",
                "Provider": quote.provider, "Data Time": "—",
                "Status": quote.status,
            })
    return pd.DataFrame(rows)


@st.cache_data(ttl=21600, show_spinner=False)  # 6h history cache
def get_history_df(ticker: str, period: str = "2Y"):
    rec = router.get_history(ticker, period="2y")
    if not rec.ok:
        return None
    sessions = PERIOD_SESSIONS.get(period, 504)
    close = rec.history[["Close"]].dropna().tail(sessions)
    return close if not close.empty else None


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def df_to_markdown(df: pd.DataFrame) -> str:
    """Tiny markdown-table builder. Replaces pandas .to_markdown(), which
    requires the optional 'tabulate' package and crashes when it's missing.
    Pure-stdlib; no dependency."""
    if df is None or df.empty:
        return "_(empty)_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if v is None:
                vals.append("—")
            else:
                try:
                    import math
                    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                        vals.append("—")
                        continue
                except Exception:
                    pass
                vals.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def render_active_run_header():
    """Compact header on every main screen — read-only, never recomputes."""
    try:
        run = db.get_active_run()
    except Exception:
        run = None
    if not run:
        st.warning("⚠️ No active Mr. Alpha run. Open 🎩 Mr. Alpha and build a "
                   "plan first — other main screens read from it.")
        return None
    cols = st.columns(6)
    cols[0].metric("Run", f"#{run['id']}")
    cols[1].metric("Horizon", run.get("horizon") or "—")
    cols[2].metric("Risk", run.get("risk_profile") or "—")
    cols[3].metric("Benchmark", run.get("benchmark") or "—")
    alpha = run.get("required_alpha_pct")
    target = run.get("planning_target_pct")
    cols[4].metric("Alpha", f"{alpha:.1f}%" if alpha is not None else "—")
    cols[5].metric("Target", f"{target:.1f}%" if target is not None else "—")
    sub = []
    base = run.get("benchmark_base_pct")
    if base is not None: sub.append(f"Base {base:.1f}%")
    if run.get("scenario_source"): sub.append(f"source: {run['scenario_source']}")
    if run.get("status"): sub.append(f"status: {run['status']}")
    if run.get("last_updated"): sub.append(f"updated: {run['last_updated']}")
    st.caption(" · ".join(sub))
    return run


def normalized_chart(tickers, period: str, title: str):
    """Plotly chart, each ticker normalized to 100 at first date. Skips blocked."""
    fig = go.Figure()
    plotted = 0
    for tk in tickers:
        h = get_history_df(tk, period)
        if h is None or h.empty:
            continue
        base = h["Close"].iloc[0]
        if not base or base <= 0:
            continue
        norm = h["Close"] / base * 100
        fig.add_trace(go.Scatter(x=h.index, y=norm, mode="lines", name=tk))
        plotted += 1
    if plotted < 1:
        return None
    fig.update_layout(title=title, yaxis_title="Indexed to 100",
                      height=420, margin=dict(l=20, r=20, t=40, b=20))
    return fig, plotted


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
try:
    db.get_engine()
except Exception as _db_err:
    st.error("Database initialization failed:")
    st.exception(_db_err)
    st.info("If you recently upgraded, the old database file may conflict "
            "with the new schema. On Streamlit Cloud, rebooting the app "
            "clears /tmp and starts fresh. Locally, delete portfolio.db.")
    st.stop()
st.sidebar.title("📊 Portfolio Monitor")
st.sidebar.caption(f"DB backend: **{db.backend_name()}**")
_fh = "✅ on" if router.finnhub_available() else "⚪ off"
st.sidebar.caption(f"Finnhub: {_fh} · yfinance fallback: ✅")
st.sidebar.caption("Rule-based · real data only · no AI in production")

st.sidebar.markdown("**Main**")
page = st.sidebar.radio("Navigate", [
    "🎩 Mr. Alpha",
    "🔍 Stock Research & Evaluation",
    "📈 Portfolio Monitor",
    "⚖️ Compare & Improve",
    "🧑‍💼 Investment Manager",
    "🔬 Equity Researcher",
    "📚 Symbol Library",
    "🌐 Universe Builder",
    "Market Overview",
    "Risk Dashboard",
    "Watchlist Signals",
    "Rebalancing",
    "📁 Portfolio Sessions",
    "🔌 APIs",
    "Recommendation Log",
    "Export Reports",
    "📄 Investment Reports",
    "Paper Trading Simulator",
    "Stock Search",
    "Compare Stocks",
    "Portfolio Holdings",
], label_visibility="collapsed")
st.sidebar.caption("Main = 4 user screens · the rest = Advanced Tools / Diagnostics")

if not db.get_watchlist():
    for t in DEFAULT_WATCHLIST:
        db.add_to_watchlist(t)


# ==========================================================================
# Page: Market Overview (dynamic + System Health)
# ==========================================================================
if page == "Market Overview":
    st.title("Market Overview")
    txt = st.text_input("Market overview tickers", value="SPY, QQQ, DIA, IWM")
    tickers = parse_tickers(txt) or ["SPY", "QQQ", "DIA", "IWM"]

    with st.spinner("Fetching market data…"):
        df = analyze(tuple(tickers))

    if not df.empty:
        view = df[["Ticker", "Price", "Daily %", "Trend", "Decision",
                   "Provider", "Data Time", "Status"]].copy()
        view["Price"] = view["Price"].apply(
            lambda v: clean_cell(fmt_money(v) if v is not None else None, True))
        view["Daily %"] = view["Daily %"].apply(
            lambda v: clean_cell(fmt_pct(v) if v is not None else None))
        st.dataframe(clean_df(view), use_container_width=True)

    st.divider()
    st.subheader("🩺 System Health")
    stats = router.get_stats()
    blocked = int((df["Decision"] == "BLOCKED").sum()) if not df.empty else 0
    stale = int((df["Status"] == "STALE").sum()) if not df.empty else 0
    c = st.columns(4)
    c[0].metric("Finnhub", "Enabled" if router.finnhub_available() else "Off")
    c[1].metric("Provider OK", stats["finnhub_ok"] + stats["yfinance_ok"])
    c[2].metric("Provider fails", stats["finnhub_fail"] + stats["yfinance_fail"])
    c[3].metric("Blocked tickers", blocked)
    st.caption(f"Stale: {stale} · Last success: "
               f"{clean_cell(stats.get('last_success'))} · "
               "yfinance = Yahoo unofficial, possibly delayed.")


# ==========================================================================
# Page: Stock Search (NEW)
# ==========================================================================
elif page == "Stock Search":
    st.title("Stock Search")
    q = st.text_input("Enter a U.S. ticker", value="AAPL").strip().upper()
    tickers = parse_tickers(q)
    period = st.selectbox("Chart period", ["1M", "3M", "6M", "12M", "2Y"], index=4)

    if not tickers:
        st.info("Enter a valid ticker, e.g. AAPL, NVDA, TSLA, SPY.")
    else:
        tk = tickers[0]
        with st.spinner(f"Analyzing {tk}…"):
            df = analyze((tk,))
        if df.empty:
            st.error("Data unavailable — recommendation blocked.")
        else:
            r = df.iloc[0]
            if r["Decision"] == "BLOCKED":
                st.error(r["Reason"])
            st.subheader("1 · Verified Data")
            a = st.columns(4)
            a[0].metric("Price", clean_cell(fmt_money(r["Price"]) if r["Price"] is not None else None, True))
            a[1].metric("Daily %", clean_cell(fmt_pct(r["Daily %"]) if r["Daily %"] is not None else None))
            a[2].metric("Provider", clean_cell(r["Provider"]))
            a[3].metric("Status", clean_cell(r["Status"]))
            st.caption(f"{clean_cell(r['Name'])} · {clean_cell(r['Type'])} · "
                       f"data time: {clean_cell(r['Data Time'])}")

            st.subheader("2 · Historical Performance")
            h = st.columns(4)
            h[0].metric("1M", clean_cell(fmt_pct(r["1M %"]) if r["1M %"] is not None else None))
            h[1].metric("3M", clean_cell(fmt_pct(r["3M %"]) if r["3M %"] is not None else None))
            h[2].metric("6M", clean_cell(fmt_pct(r["6M %"]) if r["6M %"] is not None else None))
            h[3].metric("12M", clean_cell(fmt_pct(r["12M %"]) if r["12M %"] is not None else None))

            st.subheader("3 · Signals")
            s = st.columns(4)
            s[0].metric("Trend", clean_cell(r["Trend"]))
            s[1].metric("Momentum", clean_cell(fmt_num(r["Momentum"]) if r["Momentum"] is not None else None))
            s[2].metric("RS vs SPY", clean_cell(fmt_pct(r["RS vs SPY"]) if r["RS vs SPY"] is not None else None))
            s[3].metric("RS vs QQQ", clean_cell(fmt_pct(r["RS vs QQQ"]) if r["RS vs QQQ"] is not None else None))

            st.subheader("4 · Risk  →  5 · Recommendation")
            st.write(f"Risk score: {clean_cell(fmt_num(r['Risk']) if r['Risk'] is not None else None)}")
            st.write(f"**Decision: {r['Decision']}** — {r['Reason']}")

            st.subheader("6 · Price History")
            chart = normalized_chart([tk], period, f"{tk} — indexed to 100 ({period})")
            if chart:
                st.plotly_chart(chart[0], use_container_width=True)
            else:
                st.caption("No historical data to chart.")

            if r["Decision"] != "BLOCKED":
                if st.button(f"➕ Add {tk} to Watchlist"):
                    db.add_to_watchlist(tk)
                    st.success(f"{tk} added to watchlist.")


# ==========================================================================
# Page: Compare Stocks (NEW)
# ==========================================================================
elif page == "Compare Stocks":
    st.title("Compare Stocks")
    txt = st.text_area("Paste tickers (comma / space / newline)",
                       value="AAPL, MSFT, NVDA, AMD, AVGO")
    parsed = classify_tokens(txt)
    if parsed["invalid"]:
        st.caption("Ignored invalid: " + ", ".join(parsed["invalid"]))
    tickers = parsed["valid"]
    period = st.selectbox("Chart period", ["1M", "3M", "6M", "12M", "2Y"], index=3)

    if len(tickers) < 1:
        st.info("Enter at least one valid ticker.")
    else:
        with st.spinner(f"Analyzing {len(tickers)} tickers…"):
            df = analyze(tuple(tickers))
        chosen = st.multiselect("Filter by decision", DECISION_LABELS,
                                default=DECISION_LABELS)
        sort_by = st.selectbox("Sort by", ["12M %", "6M %", "3M %", "Momentum",
                                           "Risk", "Decision", "Price", "Ticker"])
        view = df[df["Decision"].isin(chosen)].copy()
        if sort_by in view.columns:
            view = view.sort_values(sort_by, ascending=False, na_position="last")
        st.dataframe(clean_df(view), use_container_width=True, height=420)
        st.download_button("⬇️ Export comparison CSV",
                           df_to_csv_bytes(df), "compare_stocks.csv", "text/csv")

        st.subheader("Normalized performance")
        valid = df[df["Decision"] != "BLOCKED"]["Ticker"].tolist()
        if len(valid) < 2:
            st.warning("Need at least two valid tickers to compare on the chart.")
        else:
            chart = normalized_chart(valid, period, f"Indexed to 100 ({period})")
            if chart:
                st.plotly_chart(chart[0], use_container_width=True)
                if chart[1] < len(valid):
                    st.caption(f"{len(valid) - chart[1]} ticker(s) lacked history "
                               "and were left off the chart.")


# ==========================================================================
# Page: Watchlist Signals (bulk add)
# ==========================================================================
elif page == "Watchlist Signals":
    st.title("Watchlist Signals")
    with st.expander("✏️ Edit watchlist"):
        bulk = st.text_area("Paste tickers to add (bulk)")
        if st.button("Add all to watchlist") and bulk:
            res = classify_tokens(bulk)
            existing = set(db.get_watchlist())
            added, skipped = [], []
            for tk in res["valid"]:
                if tk in existing:
                    skipped.append(tk)
                else:
                    db.add_to_watchlist(tk)
                    added.append(tk)
            msg = []
            if added:
                msg.append("Added: " + ", ".join(added))
            if skipped:
                msg.append("Already there: " + ", ".join(skipped))
            if res["invalid"]:
                msg.append("Invalid: " + ", ".join(res["invalid"]))
            st.success(" · ".join(msg) if msg else "Nothing to add.")
            st.rerun()
        rem = st.selectbox("Remove ticker", [""] + db.get_watchlist())
        if st.button("Remove") and rem:
            db.remove_from_watchlist(rem)
            st.rerun()

    wl = db.get_watchlist()
    if not wl:
        st.warning("Watchlist is empty.")
    else:
        with st.spinner(f"Analyzing {len(wl)} names…"):
            df = analyze(tuple(wl))
        chosen = st.multiselect("Filter by decision", DECISION_LABELS,
                                default=DECISION_LABELS)
        st.dataframe(clean_df(df[df["Decision"].isin(chosen)]),
                     use_container_width=True, height=460)


# ==========================================================================
# Page: Portfolio Holdings
# ==========================================================================
elif page == "Portfolio Holdings":
    st.title("Portfolio Holdings")
    up = st.file_uploader("Upload holdings CSV "
                          "(ticker,quantity,avg_cost,target_weight)", type="csv")
    if up is not None:
        try:
            new_df = pd.read_csv(up)
            db.save_holdings(new_df)
            st.success("Holdings saved.")
        except Exception:
            st.error("Could not read that CSV. Check the columns and try again.")

    with st.expander("➕ Add a holding manually"):
        c = st.columns(4)
        tk = c[0].text_input("Ticker").upper().strip()
        qty = c[1].number_input("Quantity", min_value=0.0, step=1.0)
        cost = c[2].number_input("Avg cost", min_value=0.0, step=1.0)
        tgt = c[3].number_input("Target weight %", min_value=0.0, step=1.0)
        if st.button("Add holding") and tk:
            existing = db.get_holdings()
            row = pd.DataFrame([{"ticker": tk, "quantity": qty,
                                 "avg_cost": cost, "target_weight": tgt}])
            db.save_holdings(pd.concat([existing, row], ignore_index=True))
            st.rerun()

    holdings = db.get_holdings()
    if holdings.empty:
        st.info("No holdings yet.")
    else:
        with st.spinner("Pricing holdings…"):
            prices = fetch_many(holdings["ticker"].tolist())
            valued = value_holdings(holdings, prices)
        total = valued.loc[valued["data_ok"], "current_value"].sum()
        gl = valued.loc[valued["data_ok"], "gain_loss"].sum()
        m = st.columns(3)
        m[0].metric("Portfolio value", fmt_money(total))
        m[1].metric("Total gain/loss", fmt_money(gl))
        m[2].metric("Positions", str(int(valued["data_ok"].sum())))
        show = valued[["ticker", "quantity", "avg_cost", "current_price",
                       "current_value", "gain_loss", "gain_loss_pct",
                       "allocation_pct", "data_ok"]]
        st.dataframe(clean_df(show), use_container_width=True)
        ok_rows = valued[valued["data_ok"] & (valued["current_value"] > 0)]
        if not ok_rows.empty:
            st.subheader("Allocation")
            st.bar_chart(ok_rows.set_index("ticker")["current_value"])


# ==========================================================================
# Page: Rebalancing
# ==========================================================================
elif page == "Rebalancing":
    st.title("Rebalancing")
    holdings = db.get_holdings()
    if holdings.empty:
        st.info("No holdings to rebalance.")
    else:
        prices = fetch_many(holdings["ticker"].tolist())
        valued = value_holdings(holdings, prices)
        reb = rebalance(valued)
        st.dataframe(clean_df(reb[["ticker", "allocation_pct", "target_weight",
                                   "weight_delta", "rebalance_action"]]),
                     use_container_width=True)
        st.caption("ADD/TRIM triggers at >5% deviation from target weight.")


# ==========================================================================
# Page: Risk Dashboard
# ==========================================================================
elif page == "Risk Dashboard":
    st.title("Risk Dashboard")
    holdings = db.get_holdings()
    wl = db.get_watchlist()
    if holdings.empty:
        st.info("Add holdings to see portfolio risk. Showing watchlist risk.")
        if wl:
            df = analyze(tuple(wl))
            st.dataframe(clean_df(df[["Ticker", "Risk", "Trend", "Decision"]]),
                         use_container_width=True)
    else:
        prices = fetch_many(holdings["ticker"].tolist())
        valued = value_holdings(holdings, prices)
        benches = benchmark_series()
        spy, qqq = benches.get("SPY"), benches.get("QQQ")
        decisions, risks = [], []
        for _, row in valued.iterrows():
            pdat = prices.get(row["ticker"])
            if pdat is None:
                continue
            sig = compute_signals(pdat, spy=spy, qqq=qqq)
            risk = score_risk(sig)
            decisions.append(decide(pdat, sig, risk))
            risks.append(risk)
        pr = portfolio_risk(valued[valued["data_ok"]][["ticker", "current_value"]])
        hs = health_score(decisions, risks, pr.n_positions, pr.top_concentration)
        c = st.columns(3)
        c[0].metric("Health score", clean_cell(fmt_num(hs.score, 0) if hs.score else None, True))
        c[1].metric("Regime", clean_cell(hs.regime))
        c[2].metric("Top concentration", clean_cell(fmt_pct(pr.top_concentration) if pr.top_concentration else None))
        if pr.stress_tests:
            st.subheader("Stress tests")
            stress_df = pd.DataFrame(
                [{"Scenario": k, "Estimated P/L": fmt_money(v)}
                 for k, v in pr.stress_tests.items()])
            st.dataframe(clean_df(stress_df), use_container_width=True)
        for note in pr.notes + hs.notes:
            st.caption("• " + note)

        st.divider()
        st.subheader("📲 Telegram alerts")
        if alerts.is_configured():
            if st.button("Run alerts now"):
                wl_all = sorted(set(db.get_watchlist()) | set(valued["ticker"].tolist()))
                p2 = fetch_many(wl_all)
                b2 = benchmark_series()
                dec_all = []
                for tk in wl_all:
                    pdat = p2.get(tk)
                    if pdat is None:
                        continue
                    sg = compute_signals(pdat, spy=b2.get("SPY"), qqq=b2.get("QQQ"))
                    rk = score_risk(sg)
                    dec_all.append(decide(pdat, sg, rk))
                sent = alerts.process_decisions(dec_all, db)
                st.success("Sent: " + "; ".join(sent) if sent else "No changes to alert.")
        else:
            st.caption("Telegram not configured. Set TELEGRAM_BOT_TOKEN and "
                       "TELEGRAM_CHAT_ID to enable.")


# ==========================================================================
# Page: Paper Trading Simulator (NEW — Phase 7)
# ==========================================================================
elif page == "Paper Trading Simulator":
    st.title("🧪 Paper Trading Simulator")
    st.caption("This is a virtual paper-trading simulator. It does not place "
               "real orders and is not financial advice.")

    acct = db.paper_get_or_create_account()
    aid = acct["id"]

    # --- Cash management ---
    with st.expander("💵 Cash management", expanded=False):
        cc = st.columns(2)
        with cc[0]:
            dep = st.number_input("Deposit amount", min_value=0.0, step=100.0,
                                  key="dep_amt")
            if st.button("Add Cash"):
                r = pe.deposit_cash(db, aid, dep)
                (st.success if r.ok else st.error)(r.message)
                st.rerun()
        with cc[1]:
            wd = st.number_input("Withdraw amount", min_value=0.0, step=100.0,
                                 key="wd_amt")
            if st.button("Withdraw Cash"):
                r = pe.withdraw_cash(db, aid, wd)
                (st.success if r.ok else st.error)(r.message)
                st.rerun()

    # --- Buy / Sell ---
    bc = st.columns(2)
    with bc[0]:
        st.subheader("Buy")
        b_tk = st.text_input("Ticker to buy", key="buy_tk").strip().upper()
        b_qty = st.number_input("Quantity", min_value=0.0, step=1.0, key="buy_qty")
        b_mkt = st.checkbox("Use latest market price", value=True, key="buy_mkt")
        b_price = None
        if not b_mkt:
            b_price = st.number_input("Manual price", min_value=0.0, step=1.0, key="buy_px")
        b_fee = st.number_input("Fees", min_value=0.0, step=1.0, key="buy_fee")
        if st.button("Execute Virtual Buy"):
            tks = parse_tickers(b_tk)
            if not tks:
                st.error("Enter a valid ticker.")
            else:
                prov, ts = "manual", "—"
                if b_mkt:
                    q = router.get_quote(tks[0])
                    if not q.ok:
                        st.error("Market data unavailable — virtual trade blocked.")
                        b_price = None
                    else:
                        b_price, prov, ts = q.price, q.provider, q.timestamp
                if b_price is not None:
                    r = pe.execute_buy(db, aid, tks[0], b_qty, b_price, b_fee,
                                       provider=prov, data_ts=ts,
                                       is_manual=not b_mkt)
                    (st.success if r.ok else st.error)(r.message)
                    if r.ok:
                        st.rerun()
    with bc[1]:
        st.subheader("Sell")
        s_tk = st.text_input("Ticker to sell", key="sell_tk").strip().upper()
        s_qty = st.number_input("Quantity to sell", min_value=0.0, step=1.0, key="sell_qty")
        s_mkt = st.checkbox("Use latest market price", value=True, key="sell_mkt")
        s_price = None
        if not s_mkt:
            s_price = st.number_input("Manual price", min_value=0.0, step=1.0, key="sell_px")
        s_fee = st.number_input("Fees", min_value=0.0, step=1.0, key="sell_fee")
        if st.button("Execute Virtual Sell"):
            tks = parse_tickers(s_tk)
            if not tks:
                st.error("Enter a valid ticker.")
            else:
                prov, ts = "manual", "—"
                if s_mkt:
                    q = router.get_quote(tks[0])
                    if not q.ok:
                        st.error("Market data unavailable — virtual trade blocked.")
                        s_price = None
                    else:
                        s_price, prov, ts = q.price, q.provider, q.timestamp
                if s_price is not None:
                    r = pe.execute_sell(db, aid, tks[0], s_qty, s_price, s_fee,
                                        provider=prov, data_ts=ts,
                                        is_manual=not s_mkt)
                    (st.success if r.ok else st.error)(r.message)
                    if r.ok:
                        st.rerun()

    # --- KPIs ---
    st.divider()
    acct = db.paper_get_account(aid)
    positions = db.paper_all_positions(aid)
    market_value, unrealized, realized = 0.0, 0.0, 0.0
    pos_rows = []
    for _, p in positions.iterrows():
        q = router.get_quote(p["ticker"])
        snap = pe.position_snapshot(
            {"quantity": p["quantity"], "average_cost": p["average_cost"],
             "last_buy_price": p["last_buy_price"]},
            q.price if q.ok else None)
        realized += p["realized_pl"] or 0.0
        if snap["unrealized_pl"] is not None:
            market_value += snap["latest_price"] * p["quantity"]
            unrealized += snap["unrealized_pl"]
        pos_rows.append({
            "Ticker": p["ticker"], "Paper Qty": p["quantity"],
            "Avg Cost": fmt_money(p["average_cost"]),
            "Latest Price": clean_cell(fmt_money(snap["latest_price"]) if snap["latest_price"] else None, True),
            "If Sold Now P/L": clean_cell(fmt_money(snap["unrealized_pl"]) if snap["unrealized_pl"] is not None else None),
            "If Sold Now %": clean_cell(fmt_pct(snap["unrealized_pl_pct"]) if snap["unrealized_pl_pct"] is not None else None),
            "Status": snap["status_badge"],
        })
    cash = acct["current_cash"]
    total_equity = cash + market_value
    total_pl = realized + unrealized

    k = st.columns(4)
    k[0].metric("Current Cash", fmt_money(cash))
    k[1].metric("Market Value", fmt_money(market_value))
    k[2].metric("Total Equity", fmt_money(total_equity))
    k[3].metric("Total P/L", fmt_money(total_pl))
    k2 = st.columns(3)
    k2[0].metric("Unrealized P/L", fmt_money(unrealized))
    k2[1].metric("Realized P/L", fmt_money(realized))
    k2[2].metric("Invested %", fmt_pct(market_value / total_equity * 100) if total_equity > 0 else "—")

    st.subheader("Paper positions")
    if pos_rows:
        st.dataframe(clean_df(pd.DataFrame(pos_rows)), use_container_width=True)
    else:
        st.info("No paper positions yet. Use the Buy panel above.")

    st.subheader("Transaction log")
    txns = db.paper_transactions_df(aid)
    if not txns.empty:
        st.dataframe(clean_df(txns), use_container_width=True, height=300)
        st.download_button("⬇️ Export transactions CSV",
                           df_to_csv_bytes(txns),
                           "paper_transactions.csv", "text/csv")
    else:
        st.caption("No transactions yet.")


# ==========================================================================
# Page: Portfolio Sessions (NEW — sessions + benchmark + manual trade log)
# ==========================================================================
elif page == "📁 Portfolio Sessions":
    st.title("📁 Portfolio Sessions")
    st.caption("Decision-support only. The system never places orders — you "
               "execute externally and log trades here. Final decisions are yours.")

    sessions = db.get_sessions()
    with st.expander("➕ Create a new session", expanded=sessions.empty):
        c = st.columns(3)
        s_name = c[0].text_input("Session name", value="My AI Basket")
        s_bench = c[1].text_input("Benchmark", value="SPY")
        s_horizon = c[2].selectbox("Horizon", ["3M", "6M", "12M", "2Y"])
        c2 = st.columns(3)
        s_cash = c2[0].number_input("Starting cash", min_value=0.0, value=20000.0, step=1000.0)
        s_target = c2[1].number_input("Your target return %", value=30.0, step=1.0)
        s_bench_exp = c2[2].number_input("Benchmark expected return % (your outlook)",
                                         value=20.0, step=1.0,
                                         help="Supply from a published institutional outlook. "
                                              "The system will not guess it.")
        if st.button("Create session"):
            req_alpha = s_target - s_bench_exp
            db.create_session(s_name, s_bench.upper(), s_horizon, s_cash,
                              s_target, req_alpha, s_bench_exp, None, "user-defined")
            st.success(f"Session '{s_name}' created.")
            st.rerun()

    sessions = db.get_sessions()
    if sessions.empty:
        st.info("No sessions yet. Create one above.")
    else:
        pick = st.selectbox("Active session", sessions["session_name"].tolist())
        row = sessions[sessions["session_name"] == pick].iloc[0]
        sid = int(row["id"])

        st.subheader("Benchmark assessment")
        assess = be.assess_target(
            row["benchmark"], row["benchmark_expected_return"],
            row["required_alpha"], row["required_return"])
        a = st.columns(4)
        a[0].metric("Benchmark", clean_cell(row["benchmark"]))
        a[1].metric("Bench. expected", clean_cell(fmt_pct(assess.benchmark_expected_return) if assess.benchmark_expected_return is not None else None))
        a[2].metric("Your target", clean_cell(fmt_pct(assess.target_return) if assess.target_return is not None else None))
        a[3].metric("Required return", clean_cell(fmt_pct(assess.required_portfolio_return) if assess.required_portfolio_return is not None else None))
        badge = {"realistic": "🟢", "stretched": "🟡",
                 "unrealistic": "🔴", "unknown": "⚪"}.get(assess.classification, "⚪")
        st.write(f"**{badge} Target is {assess.classification.upper()}** — {assess.note}")

        st.divider()
        st.subheader("Log a trade (executed externally)")
        t = st.columns(4)
        t_tk = t[0].text_input("Ticker").strip().upper()
        t_act = t[1].selectbox("Action", ["BUY", "SELL"])
        t_qty = t[2].number_input("Quantity", min_value=0.0, step=1.0)
        t_px = t[3].number_input("Execution price", min_value=0.0, step=1.0)
        t2 = st.columns(4)
        t_time = t2[0].text_input("Execution time", value="")
        t_broker = t2[1].text_input("Broker", value="")
        t_fees = t2[2].number_input("Fees", min_value=0.0, step=0.5)
        t_notes = t2[3].text_input("Notes", value="")
        if st.button("Log trade"):
            tks = parse_tickers(t_tk)
            if not tks:
                st.error("Enter a valid ticker.")
            elif t_qty <= 0 or t_px <= 0:
                st.error("Quantity and price must be greater than 0.")
            else:
                db.log_trade(sid, tks[0], t_act, t_qty, t_px, t_time,
                             t_broker, t_fees, t_notes)
                st.success(f"Logged: {t_act} {t_qty:g} {tks[0]} @ {fmt_money(t_px)}")
                st.rerun()

        st.subheader("Actual positions")
        pos = db.actual_positions(sid)
        if pos.empty:
            st.info("No trades logged yet.")
        else:
            show = pos.copy()
            show["avg_cost"] = show["avg_cost"].apply(lambda v: clean_cell(fmt_money(v) if v else None))
            show["realized_pl"] = show["realized_pl"].apply(lambda v: clean_cell(fmt_money(v)))
            st.dataframe(clean_df(show), use_container_width=True)

        st.subheader("Trade log")
        trades = db.get_trades(sid)
        if not trades.empty:
            st.dataframe(clean_df(trades), use_container_width=True, height=240)
            st.download_button("⬇️ Export trade log CSV",
                               df_to_csv_bytes(trades),
                               "trade_log.csv", "text/csv")


# ==========================================================================
# Page: 📚 Symbol Library (Phase 2)
# ==========================================================================
elif page == "📚 Symbol Library":
    st.title("📚 Symbol Library")
    st.caption("Dynamic security master. No hardcoded basket — you add and "
               "validate symbols yourself. Missing fields show N/A.")

    tab_add, tab_csv, tab_browse = st.tabs(
        ["➕ Add / Validate", "📂 CSV Upload", "🔎 Browse"])

    with tab_add:
        c = st.columns([3, 1, 1])
        manual = c[0].text_input("Symbols (comma-separated)", value="")
        if c[1].button("Validate & add"):
            tks = parse_tickers(manual)
            added, failed = [], []
            for s in tks:
                q = router.get_quote(s)
                if q.ok:
                    pdat = fetch_ticker(s)
                    db.upsert_instrument(
                        s,
                        name=pdat.long_name if pdat.ok else None,
                        asset_type=pdat.quote_type if pdat.ok else None,
                        sector=pdat.sector if pdat.ok else None,
                        currency=q.currency or "USD",
                        price=q.price,
                        pe=pdat.trailing_pe if pdat.ok else None,
                        market_cap=pdat.market_cap if pdat.ok else None,
                        avg_volume=pdat.avg_volume if pdat.ok else None,
                        provider_source=q.provider,
                        validation_status="valid",
                        source_notes="manual entry",
                    )
                    added.append(s)
                else:
                    db.upsert_instrument(
                        s, validation_status="invalid",
                        provider_source=q.provider,
                        source_notes=f"validation failed: {q.error_reason}")
                    failed.append(s)
            msg = []
            if added:
                msg.append(f"✓ Validated & added: {', '.join(added)}")
            if failed:
                msg.append(f"✗ Failed: {', '.join(failed)}")
            (st.success if added else st.error)(" · ".join(msg))

    with tab_csv:
        st.caption("CSV columns accepted: symbol (required), name, asset_type, "
                   "exchange, sector, industry, country, currency. Unknown "
                   "fields will be enriched from providers on validation.")
        up = st.file_uploader("Upload symbols CSV", type="csv")
        if up is not None:
            try:
                df = pd.read_csv(up)
                if "symbol" not in df.columns:
                    st.error("CSV must contain a 'symbol' column.")
                else:
                    added = 0
                    for _, row in df.iterrows():
                        sym = str(row["symbol"]).strip().upper()
                        if not sym:
                            continue
                        db.upsert_instrument(
                            sym,
                            name=row.get("name") if "name" in df.columns else None,
                            asset_type=row.get("asset_type") if "asset_type" in df.columns else None,
                            exchange=row.get("exchange") if "exchange" in df.columns else None,
                            sector=row.get("sector") if "sector" in df.columns else None,
                            industry=row.get("industry") if "industry" in df.columns else None,
                            country=row.get("country") if "country" in df.columns else None,
                            currency=row.get("currency") if "currency" in df.columns else None,
                            provider_source="csv-import",
                            validation_status="unverified",
                            source_notes="imported from CSV")
                        added += 1
                    st.success(f"Imported {added} symbols (unverified — "
                               "click 'Validate selected' to validate via provider).")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    with tab_browse:
        df = db.get_instruments()
        if df.empty:
            st.info("No instruments yet. Add some on the other tabs.")
        else:
            f = st.columns(3)
            q_sym = f[0].text_input("Filter symbol contains")
            q_type = f[1].text_input("Filter asset_type")
            q_sector = f[2].text_input("Filter sector")
            view = df.copy()
            if q_sym:
                view = view[view["symbol"].str.contains(q_sym.upper(), na=False)]
            if q_type:
                view = view[view["asset_type"].astype(str).str.contains(q_type, case=False, na=False)]
            if q_sector:
                view = view[view["sector"].astype(str).str.contains(q_sector, case=False, na=False)]
            st.dataframe(clean_df(view), use_container_width=True, height=420)
            st.download_button("⬇️ Export library CSV",
                               df_to_csv_bytes(view),
                               "symbol_library.csv", "text/csv")
            st.caption(f"{len(view)} of {len(df)} symbols shown. "
                       "N/A = field unavailable from provider.")


# ==========================================================================
# Page: 🌐 Universe Builder (Phase 3)
# ==========================================================================
elif page == "🌐 Universe Builder":
    st.title("🌐 Universe Builder")
    st.caption("Save a named set of symbols, optionally link it to a portfolio "
               "session, and pass it to the agents.")

    inst = db.get_instruments()
    if inst.empty:
        st.info("Add symbols in 📚 Symbol Library first, then come back here.")
    else:
        valid = inst[inst["validation_status"].isin(["valid", "unverified"])]
        with st.expander("➕ Create / update universe", expanded=True):
            u_name = st.text_input("Universe name", value="My Universe")
            u_desc = st.text_input("Description (optional)")
            picks = st.multiselect("Pick symbols", valid["symbol"].tolist())
            if st.button("Save universe") and picks:
                uid = db.create_universe(u_name, u_desc, picks, "manual")
                st.success(f"Saved universe '{u_name}' with {len(picks)} symbols (id={uid}).")
                st.rerun()

        st.subheader("Saved universes")
        uni = db.list_universes()
        if uni.empty:
            st.info("No saved universes yet.")
        else:
            st.dataframe(clean_df(uni), use_container_width=True)
            pick = st.selectbox("Inspect / link", uni["name"].tolist())
            row = uni[uni["name"] == pick].iloc[0]
            uid = int(row["id"])
            syms = db.get_universe_symbols(uid)
            st.write(f"**Symbols ({len(syms)}):** {', '.join(syms)}")

            sessions = db.get_sessions()
            if not sessions.empty:
                link_pick = st.selectbox("Link to session",
                                         [""] + sessions["session_name"].tolist())
                if st.button("Link") and link_pick:
                    sid = int(sessions[sessions["session_name"] == link_pick].iloc[0]["id"])
                    db.link_universe_to_session(uid, sid)
                    st.success(f"Linked universe '{pick}' to session '{link_pick}'.")
            if st.button("🗑 Delete universe"):
                db.delete_universe(uid)
                st.success("Deleted.")
                st.rerun()


# ==========================================================================
# Page: 🔬 Equity Researcher (Phase 4)
# ==========================================================================
elif page == "🔬 Equity Researcher":
    st.title("🔬 Equity Researcher")
    st.caption("Rule-based research report from real market data. "
               "No BUY/SELL recommendation, no invented targets.")

    mode = st.radio("Input mode",
                    ["Single ticker", "From Symbol Library", "From Universe"],
                    horizontal=True)
    symbols = []
    if mode == "Single ticker":
        t = st.text_input("Ticker", value="NVDA").strip().upper()
        symbols = parse_tickers(t)
    elif mode == "From Symbol Library":
        inst = db.get_instruments()
        if not inst.empty:
            symbols = st.multiselect("Pick symbols", inst["symbol"].tolist())
        else:
            st.info("Symbol Library is empty.")
    else:
        uni = db.list_universes()
        if not uni.empty:
            up = st.selectbox("Pick universe", uni["name"].tolist())
            uid = int(uni[uni["name"] == up].iloc[0]["id"])
            symbols = db.get_universe_symbols(uid)
            st.caption(f"{len(symbols)} symbols loaded.")
        else:
            st.info("No saved universes yet.")

    if symbols and st.button("Generate report(s)"):
        for sym in symbols[:10]:  # cap to 10 per click to avoid hammering
            with st.spinner(f"Researching {sym}…"):
                r = er.generate_report(sym)
                rid = db.save_research_report(
                    r["symbol"], r["mode"], r["markdown"], r["sources"])
                with st.expander(f"📄 {sym} report (id={rid})", expanded=False):
                    st.markdown(r["markdown"])
                    st.download_button(f"⬇️ {sym} report (Markdown)",
                                       r["markdown"].encode("utf-8"),
                                       f"{sym}_research.md", "text/markdown",
                                       key=f"dl_{rid}")

    st.divider()
    st.subheader("Recent reports")
    reps = db.list_research_reports()
    if reps.empty:
        st.caption("No reports yet.")
    else:
        st.dataframe(clean_df(reps.head(20)), use_container_width=True)


# ==========================================================================
# Page: 🎩 Mr. Alpha — Chief Portfolio Orchestrator
# ==========================================================================
elif page == "🎩 Mr. Alpha":
    st.title("🎩 Mr. Alpha")
    st.caption("Chief Portfolio Orchestrator. Enter your mandate · review the "
               "benchmark scenario built from real historical data · accept or "
               "revise the Decision Brief. Decision-support only — never executes trades.")

    # ----- STEP 1: 5-field mandate -----
    st.subheader("Step 1 · Mandate")
    c1 = st.columns(3)
    cash = c1[0].number_input("Starting cash ($)", min_value=100.0,
                              value=20000.0, step=1000.0, key="ma_cash")
    horizon = c1[1].selectbox("Investment horizon",
                              ["1M", "3M", "6M", "12M", "2Y"], index=1, key="ma_h")
    risk_profile = c1[2].selectbox("Risk profile",
                                   ["Conservative", "Balanced", "Aggressive"],
                                   index=1, key="ma_rp")
    c2 = st.columns(2)
    asset_pref = c2[0].selectbox("Asset preference",
                                 ["ETFs only", "Stocks only", "Stocks + ETFs",
                                  "Manager's pick"], index=3, key="ma_ap")
    focus = c2[1].selectbox("Investment focus",
                            ["AI/Tech", "Diversified", "Defensive", "Income",
                             "Custom"], index=1, key="ma_focus")

    with st.expander("🎛️ Portfolio Constraints & Preferences"):
        ac = st.columns(3)
        benchmark_override = ac[0].text_input(
            "Benchmark override", value="",
            help="Leave blank to use the smart default for your risk profile.")
        required_alpha_in = ac[1].number_input(
            "Required alpha % (over benchmark base case)",
            value=2.0, step=0.5,
            help="The excess return you want over the benchmark's base case. "
                 "Total target = base case + this.")
        position_cap_in = ac[2].number_input(
            "Position cap %", value=0.0, step=1.0,
            help="0 = use risk-profile default.")
        ac2 = st.columns(2)
        cash_reserve_in = ac2[0].number_input(
            "Cash reserve %", value=0.0, step=1.0,
            help="0 = use risk-profile default.")
        custom_in = st.text_input("Custom tickers (comma-separated, for "
                                  "focus=Custom)", value="", key="ma_custom")
        excluded_in = st.text_input("Excluded tickers", value="", key="ma_excl")

    # Resolve effective benchmark
    effective_benchmark = (benchmark_override.strip().upper() or
                          mo.RISK_DEFAULTS[risk_profile]["benchmark"])

    # ----- STEP 2: Build button + live progress feed -----
    st.subheader("Step 2 · Build My Portfolio Plan")
    build = st.button("🚀 Build My Portfolio Plan", type="primary",
                      use_container_width=True, key="ma_build")

    plan = st.session_state.get("ma_plan")
    if build:
        progress_box = st.empty()
        feed = []
        def cb(step, msg):
            feed.append(f"  • {msg}")
            progress_box.code("\n".join(feed[-14:]))

        with st.spinner("Mr. Alpha is working…"):
            try:
                cb("mandate", "Building mandate object…")
                mandate = mo.Mandate(
                    starting_cash=float(cash), horizon=horizon,
                    risk_profile=risk_profile, asset_pref=asset_pref,
                    focus=focus, custom_tickers=parse_tickers(custom_in),
                    excluded=parse_tickers(excluded_in),
                    required_alpha=float(required_alpha_in),
                    target_return=None,
                    position_cap=float(position_cap_in) if position_cap_in else None,
                    cash_reserve=float(cash_reserve_in) if cash_reserve_in else None,
                )

                # ---- Phase 8: Macro & Cross-Asset Factor Engine ----
                cb("macro", "Building macro & cross-asset factor regime…")
                from src import macro_engine as me
                macro = me.build_regime()
                cb("macro", f"Macro regime: confidence={macro.confidence} · "
                            f"bonds={macro.bond_market_signal} · "
                            f"vix={macro.volatility_signal}")

                # ---- Phase 9/10: Forward Market Outlook (stub if no key) ----
                from src import forward_outlook as fo
                if fo.search_provider_configured():
                    cb("outlook", "Search provider detected — "
                                  "Institutional Outlook Collector pending.")
                else:
                    cb("outlook", "Web research unavailable — no search "
                                  "provider configured · historical-only mode.")
                forward = fo.build_outlook(effective_benchmark, horizon,
                                            macro_regime=macro)

                # ---- Phase 7: Historical Benchmark Scenario ----
                cb("scenario", f"Building benchmark scenario for {effective_benchmark} "
                               f"over {horizon} from historical data…")
                scenario = bs.build_scenario(effective_benchmark, horizon)
                if scenario.confidence == "insufficient_data":
                    cb("scenario", f"⚠️ Insufficient data: {', '.join(scenario.missing_data)}")
                else:
                    cb("scenario",
                       f"Scenario ready: Bear {scenario.bear_case_return_pct}% · "
                       f"Base {scenario.base_case_return_pct}% · "
                       f"Bull {scenario.bull_case_return_pct}% "
                       f"(confidence: {scenario.confidence})")

                # ---- Phase 6: orchestrator builds the plan ----
                plan = mo.build_plan(mandate, cb, scenario=scenario)

                # ---- Phase 6: validation ----
                if (plan.benchmark_expected_return is not None and
                    plan.target_return is not None):
                    expected = plan.benchmark_expected_return + float(required_alpha_in)
                    if abs(plan.target_return - expected) > 0.01:
                        st.error(
                            f"Internal validation failed: planning_target "
                            f"({plan.target_return:.4f}) ≠ base "
                            f"({plan.benchmark_expected_return:.4f}) + alpha "
                            f"({required_alpha_in:.4f}). Rebuild the plan.")
                        plan = None

                # ---- Phase 11: Governance check ----
                if plan is not None:
                    from src import governance as gov
                    g_check = gov.check_coherence(plan, mandate, macro=macro)
                    cb("governance",
                       f"Governance: {g_check.coherence_status} · "
                       f"thesis alignment {g_check.thesis_alignment_score}/100")
                    plan.governance = g_check
                    plan.macro = macro
                    plan.forward = forward

                # ---- Phase 1: persist as active run ----
                if plan is not None:
                    alloc_json = plan.allocation[["symbol","role",
                                                  "allocation_pct","dollar_amount"]
                                                ].to_dict(orient="records")
                    run_id = db.save_mr_alpha_run({
                        "starting_cash": plan.mandate.starting_cash,
                        "horizon": plan.mandate.horizon,
                        "risk_profile": plan.mandate.risk_profile,
                        "asset_pref": plan.mandate.asset_pref,
                        "focus": plan.mandate.focus,
                        "custom_tickers_json": plan.mandate.custom_tickers,
                        "excluded_tickers_json": plan.mandate.excluded,
                        "force_include_json": [],
                        "benchmark": plan.benchmark,
                        "benchmark_base_pct": plan.benchmark_expected_return,
                        "benchmark_bear_pct": getattr(scenario, "bear_case_return_pct", None),
                        "benchmark_bull_pct": getattr(scenario, "bull_case_return_pct", None),
                        "benchmark_confidence": getattr(scenario, "confidence", None),
                        "scenario_source": "historical_only" if not forward.available else "blended",
                        "required_alpha_pct": float(required_alpha_in),
                        "planning_target_pct": plan.target_return,
                        "realism_classification": plan.realism.get("classification"),
                        "realism_note": plan.realism.get("note"),
                        "allocation_json": alloc_json,
                        "macro_regime_json": macro.__dict__,
                        "forward_outlook_json": forward.__dict__,
                        "governance_json": g_check.__dict__,
                        "audit_json": [],
                    })
                    db.write_audit(run_id, "build", {"mandate": plan.mandate.__dict__})
                    cb("save", f"Saved as Mr. Alpha run #{run_id} (active).")
                    plan.run_id = run_id
                    st.session_state["ma_plan"] = plan
                    st.session_state["ma_history"] = [plan]
                    st.success(f"Plan built · saved as active run #{run_id}.")
            except Exception as exc:
                st.error("Building the plan failed.")
                st.exception(exc)
                plan = None

    # ----- STEP 3: Decision Brief -----
    if plan is not None:
        st.divider()
        st.subheader("Step 3 · Decision Brief")
        sc = plan.scenario

        # Mandate card
        with st.expander("📋 Mandate Card", expanded=False):
            st.write(f"**Cash:** {fmt_money(plan.mandate.starting_cash)} · "
                     f"**Horizon:** {plan.mandate.horizon} · "
                     f"**Risk:** {plan.mandate.risk_profile} · "
                     f"**Asset pref:** {plan.mandate.asset_pref} · "
                     f"**Focus:** {plan.mandate.focus}")
            if plan.mandate.excluded:
                st.write(f"**Excluded:** {', '.join(plan.mandate.excluded)}")

        # Benchmark scenario card
        st.markdown("#### 📊 Benchmark Scenario Card")
        if sc is None or sc.confidence == "insufficient_data":
            st.warning("Benchmark scenario could not be built — N/A.")
        else:
            sc_cols = st.columns(4)
            sc_cols[0].metric(f"Bear ({sc.benchmark_symbol})",
                              f"{sc.bear_case_return_pct}%")
            sc_cols[1].metric("Base", f"{sc.base_case_return_pct}%")
            sc_cols[2].metric("Bull", f"{sc.bull_case_return_pct}%")
            sc_cols[3].metric("Confidence", sc.confidence)
            st.caption(f"**Method:** {sc.method_used}")
            st.caption(f"**Sample:** {sc.sample_size} rolling {sc.horizon} windows "
                       f"over {sc.lookback_period_days} trading days · "
                       f"**Source:** {', '.join(sc.data_sources)} · "
                       f"**Updated:** {sc.last_updated}")
            if sc.realized_volatility_annual:
                st.caption(f"**Realized annual volatility:** "
                           f"{sc.realized_volatility_annual}% · "
                           f"**Trend regime:** {sc.trend_regime}")
            for w in sc.warnings:
                st.warning(w)

        # ---- Phase 8: Macro & Cross-Asset Factors Card ----
        macro = getattr(plan, "macro", None)
        if macro is not None:
            st.markdown("#### 🌍 Macro & Cross-Asset Factors Card")
            mc = st.columns(4)
            mc[0].metric("Bonds", macro.bond_market_signal)
            mc[1].metric("Gold", macro.gold_signal)
            mc[2].metric("VIX", macro.volatility_signal)
            mc[3].metric("Confidence", macro.confidence)
            if macro.portfolio_implications:
                for imp in macro.portfolio_implications:
                    st.caption(f"• {imp}")
            if macro.missing_data:
                st.caption(f"Missing data: {', '.join(macro.missing_data)}")

        # ---- Phase 7/10: Forward Market Outlook Card ----
        forward = getattr(plan, "forward", None)
        if forward is not None:
            st.markdown("#### 🔮 Forward Market Outlook Card")
            if forward.available:
                fc = st.columns(4)
                fc[0].metric("Bear", f"{forward.forward_bear_pct}%" if forward.forward_bear_pct is not None else "—")
                fc[1].metric("Base", f"{forward.forward_base_pct}%" if forward.forward_base_pct is not None else "—")
                fc[2].metric("Bull", f"{forward.forward_bull_pct}%" if forward.forward_bull_pct is not None else "—")
                fc[3].metric("Forecast confidence", forward.forecast_confidence)
            else:
                st.info(f"Forward outlook unavailable or low confidence — "
                        "historical scenario only used. "
                        f"Forecast confidence: **{forward.forecast_confidence}**.")
                if forward.missing_components:
                    st.caption("Missing components:")
                    for m in forward.missing_components:
                        st.caption(f"• {m}")

        # Reality check banner (separated from risk profile — Phase 6)
        st.markdown("#### 🎯 Reality Check (Target Ambition)")
        st.caption("This evaluates **target ambition vs historical distribution** — "
                   "it does NOT change your user-selected risk profile.")
        cls = plan.realism["classification"]
        badge_map = {"realistic":"🟢", "stretched":"🟡",
                     "aggressive_high_risk":"🔴",
                     "insufficient_data":"⚪", "unknown":"⚪"}
        badge = badge_map.get(cls, "⚪")
        rc = st.columns(4)
        rc[0].metric("Risk profile (you chose)", plan.mandate.risk_profile)
        if plan.benchmark_expected_return is not None:
            rc[1].metric(f"{plan.benchmark} base case",
                         f"{plan.benchmark_expected_return:.1f}%")
        else:
            rc[1].metric(f"{plan.benchmark} base case", "N/A")
        if plan.target_return is not None:
            rc[2].metric("Planning target", f"{plan.target_return:.1f}%")
        else:
            rc[2].metric("Planning target", "N/A")
        rc[3].metric("Target ambition", f"{badge} {cls.upper().replace('_',' ')}")
        st.caption(f"**Formula:** Planning target = benchmark base case + "
                   f"required alpha ({required_alpha_in:.1f}%) · "
                   f"Run #{getattr(plan,'run_id','—')} · Horizon: {plan.mandate.horizon}")
        st.info(plan.realism["note"])

        # ---- Phase 11: Portfolio Logic & Governance Card ----
        governance = getattr(plan, "governance", None)
        if governance is not None:
            st.markdown("#### 🛡️ Portfolio Logic & Governance Card")
            gc = st.columns(3)
            gc[0].metric("Coherence", governance.coherence_status)
            gc[1].metric("Thesis alignment", f"{governance.thesis_alignment_score}/100")
            gc[2].metric("Diversification", governance.diversification_quality)
            if governance.contradiction_flags:
                st.error("Contradictions:")
                for f in governance.contradiction_flags:
                    st.caption(f"🔴 {f}")
            if governance.warnings:
                st.warning("Warnings:")
                for w in governance.warnings:
                    st.caption(f"⚠️ {w}")
            if governance.hedge_positions:
                st.info("Identified hedges:")
                for h in governance.hedge_positions:
                    st.caption(f"🛡 {h}")
            if governance.recommended_adjustments:
                st.caption("**Recommended adjustments:**")
                for a in governance.recommended_adjustments:
                    st.caption(f"• {a}")

        # Allocation
        st.markdown("#### 1) Proposed Allocation")
        alloc = plan.allocation.copy()
        disp = pd.DataFrame({
            "Symbol": alloc["symbol"],
            "Asset type": alloc.get("asset_type", "—").astype(str),
            "Allocation %": alloc["allocation_pct"].round(1),
            "Dollar amount": alloc["dollar_amount"].round(0),
            "Role": alloc["role"],
            "Reason": alloc.get("reason",
                                alloc.get("trend", pd.Series(["—"] * len(alloc)))).fillna("—"),
        })
        st.dataframe(clean_df(disp), use_container_width=True)

        # What to do now
        st.markdown("#### 2) What to do now")
        non_cash = alloc[alloc["role"] != "Reserve"]
        buys = non_cash[non_cash["role"].isin(["Core", "Satellite",
                                                "Satellite (fallback)"])]
        if not buys.empty:
            st.write(f"**Candidates for allocation ({len(buys)}):** " +
                     ", ".join(buys["symbol"].tolist()))
        if not plan.watch.empty:
            st.write(f"**Watch ({len(plan.watch)}):** " +
                     ", ".join(plan.watch["symbol"].tolist()))
        if not plan.rejected.empty:
            st.write(f"**Avoid ({len(plan.rejected)}):** " +
                     ", ".join(plan.rejected["symbol"].head(15).tolist()))
        if not plan.blocked.empty:
            st.write(f"**Need more data ({len(plan.blocked)}):** " +
                     ", ".join(plan.blocked["symbol"].tolist()))

        # Why this plan
        st.markdown("#### 3) Why this plan")
        if buys.empty:
            st.caption("No top picks to explain.")
        else:
            for _, p in buys.head(5).iterrows():
                with st.expander(f"📌 {p['symbol']} — {p['role']}"):
                    st.write(f"**Evidence:** trend = {p.get('trend','N/A')}, "
                             f"momentum = {fmt_num(p.get('momentum'))}, "
                             f"RS vs SPY = {fmt_pct(p.get('rs_spy')) if pd.notna(p.get('rs_spy')) else 'N/A'}, "
                             f"3M return = {fmt_pct(p.get('ret_3m')) if pd.notna(p.get('ret_3m')) else 'N/A'}")
                    st.write(f"**Risk:** volatility = "
                             f"{fmt_pct(p.get('volatility')) if pd.notna(p.get('volatility')) else 'N/A'}, "
                             f"max drawdown = "
                             f"{fmt_pct(p.get('drawdown')) if pd.notna(p.get('drawdown')) else 'N/A'}, "
                             f"risk score = {fmt_num(p.get('risk_score'))}")
                    st.write(f"**Data source:** yfinance / Finnhub · "
                             f"**Generated:** {plan.generated_at}")
                    st.write(f"**Alternative scenario:** if {plan.benchmark} "
                             f"delivers only the bear case "
                             f"({sc.bear_case_return_pct if sc else 'N/A'}%), "
                             "expect this position to lag accordingly.")

        # Actions
        st.markdown("#### 4) User actions")
        ac1, ac2, ac3 = st.columns(3)
        accepted = ac1.button("✅ Accept Plan", key="ma_acc")
        safer = ac2.button("🛡️ Make Safer", key="ma_safer")
        bolder = ac3.button("⚡ Make More Aggressive", key="ma_bold")
        ac4, ac5, ac6 = st.columns(3)
        more_etf = ac4.button("📊 Add More ETFs", key="ma_etf")
        less_single = ac5.button("🪓 Reduce Single Stocks", key="ma_red")
        save_watch = ac6.button("👁 Save as Watchlist", key="ma_wl")

        def _rebuild_with(new_mandate, label):
            with st.spinner(f"Rebuilding with: {label}…"):
                new_plan = mo.build_plan(new_mandate, scenario=sc)
            old = st.session_state["ma_plan"]
            st.session_state["ma_plan"] = new_plan
            st.session_state["ma_history"].append(new_plan)
            old_syms = set(old.allocation[old.allocation["role"]!="Reserve"]["symbol"])
            new_syms = set(new_plan.allocation[new_plan.allocation["role"]!="Reserve"]["symbol"])
            removed = old_syms - new_syms
            added = new_syms - old_syms
            kept = old_syms & new_syms
            st.success(f"Applied: {label}")
            cdiff = []
            if removed: cdiff.append(f"✗ **Removed:** {', '.join(sorted(removed))}")
            if added: cdiff.append(f"✓ **Added:** {', '.join(sorted(added))}")
            for s in sorted(kept):
                o_w = float(old.allocation[old.allocation["symbol"]==s]["allocation_pct"].iloc[0])
                n_w = float(new_plan.allocation[new_plan.allocation["symbol"]==s]["allocation_pct"].iloc[0])
                if abs(o_w - n_w) >= 0.5:
                    arrow = "↓" if n_w < o_w else "↑"
                    cdiff.append(f"{arrow} **{s}**: {o_w:.1f}% → {n_w:.1f}%")
            st.markdown("\n".join(cdiff) if cdiff else "_No structural change._")
            st.rerun()

        if accepted:
            md = (f"# Mr. Alpha Decision Brief — Accepted\n\n"
                  f"Generated: {plan.generated_at}\n\n"
                  f"**Mandate:** {plan.mandate}\n\n"
                  f"## Benchmark Scenario ({plan.benchmark})\n"
                  f"- Bear: {sc.bear_case_return_pct if sc else 'N/A'}%\n"
                  f"- Base: {sc.base_case_return_pct if sc else 'N/A'}%\n"
                  f"- Bull: {sc.bull_case_return_pct if sc else 'N/A'}%\n"
                  f"- Method: {sc.method_used if sc else 'N/A'}\n\n"
                  f"## Allocation\n"
                  + df_to_markdown(plan.allocation[["symbol","role",
                       "allocation_pct","dollar_amount"]]))
            db.save_portfolio_review(None, None, "rule-based", md)
            rid = getattr(plan, "run_id", None)
            if rid:
                db.accept_run(rid)
                db.write_audit(rid, "accept", {"by": "user"})
                st.success(f"Plan accepted · run #{rid} marked accepted.")
            else:
                st.success("Plan accepted and saved to Investment Reports.")
        if safer:
            tier = {"Aggressive":"Balanced","Balanced":"Conservative",
                    "Conservative":"Conservative"}[plan.mandate.risk_profile]
            new_m = mo.Mandate(**{**plan.mandate.__dict__, "risk_profile": tier})
            _rebuild_with(new_m, f"risk profile → {tier}")
        if bolder:
            tier = {"Conservative":"Balanced","Balanced":"Aggressive",
                    "Aggressive":"Aggressive"}[plan.mandate.risk_profile]
            new_m = mo.Mandate(**{**plan.mandate.__dict__, "risk_profile": tier})
            _rebuild_with(new_m, f"risk profile → {tier}")
        if more_etf:
            new_m = mo.Mandate(**{**plan.mandate.__dict__, "asset_pref":"ETFs only"})
            _rebuild_with(new_m, "ETFs only")
        if less_single:
            cur_cap = plan.mandate.position_cap or mo.RISK_DEFAULTS[plan.mandate.risk_profile]["position_cap"]
            new_cap = max(5.0, cur_cap - 5.0)
            new_m = mo.Mandate(**{**plan.mandate.__dict__, "position_cap": new_cap})
            _rebuild_with(new_m, f"position cap → {new_cap:.0f}%")
        if save_watch:
            for s in buys["symbol"].tolist():
                if s != "CASH":
                    db.add_to_watchlist(s)
            st.success(f"Added {len(buys)} symbols to Watchlist. "
                       "Open Watchlist Signals to view live signals.")

        # Export
        st.divider()
        ex_md = (f"# Mr. Alpha Decision Brief\n\n"
                 f"Generated: {plan.generated_at}\n\n"
                 f"## Mandate\n{plan.mandate}\n\n"
                 f"## Benchmark Scenario\n"
                 f"- Benchmark: {plan.benchmark}\n"
                 f"- Bear: {sc.bear_case_return_pct if sc else 'N/A'}%\n"
                 f"- Base: {sc.base_case_return_pct if sc else 'N/A'}%\n"
                 f"- Bull: {sc.bull_case_return_pct if sc else 'N/A'}%\n"
                 f"- Confidence: {sc.confidence if sc else 'N/A'}\n"
                 f"- Method: {sc.method_used if sc else 'N/A'}\n\n"
                 f"## Reality Check\n"
                 f"{plan.realism['classification'].upper()}: {plan.realism['note']}\n\n"
                 f"## Allocation\n"
                 + df_to_markdown(plan.allocation[["symbol","role",
                      "allocation_pct","dollar_amount"]]))
        st.download_button("⬇️ Export Brief (Markdown)",
                           ex_md.encode("utf-8"),
                           "mr_alpha_brief.md", "text/markdown")
        st.download_button("⬇️ Export Allocation (CSV)",
                           df_to_csv_bytes(plan.allocation),
                           "allocation.csv", "text/csv")


# ==========================================================================
# Page: 🔍 Stock Research & Evaluation (Phase 3 main screen)
# ==========================================================================
elif page == "🔍 Stock Research & Evaluation":
    st.title("🔍 Stock Research & Evaluation")
    st.caption("**For:** User · **Reads from:** active Mr. Alpha run + your "
               "selected symbol. Decision-support only.")
    render_active_run_header()
    st.divider()
    sym_in = st.text_input("Symbol (Smart Symbol Picker — Phase 4 stub; type "
                           "any validated symbol)", value="").strip().upper()
    if sym_in:
        with st.spinner(f"Researching {sym_in}…"):
            try:
                rep = er.generate_report(sym_in)
                # Classification language: no BUY/SELL
                st.info("Classification language used: Strong Candidate · "
                        "Candidate for Allocation · Watchlist · Neutral · "
                        "Weak · Avoid · Blocked")
                st.markdown(rep["markdown"])
                st.download_button("⬇️ Export research (Markdown)",
                                   rep["markdown"].encode("utf-8"),
                                   f"{sym_in}_research.md", "text/markdown")
            except Exception as exc:
                st.error("Could not generate research report.")
                st.exception(exc)
    else:
        st.info("Enter a symbol above to evaluate it.")


# ==========================================================================
# Page: 📈 Portfolio Monitor (Phase 3 + Phase 13)
# ==========================================================================
elif page == "📈 Portfolio Monitor":
    st.title("📈 Portfolio Monitor")
    st.caption("**For:** User · **Reads from:** accepted Mr. Alpha plan + "
               "manual trade log. **Does NOT build new plans.**")
    run = render_active_run_header()
    st.divider()
    if not run:
        st.info("Build & accept a Mr. Alpha plan first.")
    else:
        target_alloc = run.get("allocation") or []
        st.subheader("Accepted target weights")
        if target_alloc:
            st.dataframe(clean_df(pd.DataFrame(target_alloc)),
                         use_container_width=True)
        else:
            st.caption("No allocation in active run.")

        sessions = db.get_sessions()
        if sessions.empty:
            st.caption("Create a portfolio session in 📁 Portfolio Sessions to "
                       "log actual trades.")
        else:
            pick = st.selectbox("Session for trade log",
                                sessions["session_name"].tolist())
            sid = int(sessions[sessions["session_name"] == pick].iloc[0]["id"])
            actual = db.actual_positions(sid)

            st.subheader("Actual holdings (from trade log)")
            if actual.empty:
                st.caption("No trades logged yet.")
            else:
                st.dataframe(clean_df(actual), use_container_width=True)
                realized_total = float(actual["realized_pl"].sum())
                st.metric("Total realized P&L (from log)",
                          f"${realized_total:,.2f}")

            st.subheader("Drift vs accepted plan")
            if target_alloc and not actual.empty:
                target_df = pd.DataFrame(target_alloc)
                total_cost = float((actual["quantity"] * actual["avg_cost"]).sum())
                rows = []
                for _, t in target_df.iterrows():
                    sym = str(t.get("symbol", "")).upper()
                    if sym == "CASH": continue
                    target_w = float(t.get("allocation_pct", 0) or 0)
                    act_row = actual[actual["ticker"] == sym]
                    actual_w = 0.0
                    if not act_row.empty and total_cost > 0:
                        cost = float(act_row.iloc[0]["quantity"]) * float(act_row.iloc[0]["avg_cost"])
                        actual_w = cost / total_cost * 100
                    drift = actual_w - target_w
                    flag = ("🟢" if abs(drift) < 2 else
                            "🟡" if abs(drift) < 5 else "🔴")
                    status = ("Aligned" if abs(drift) < 2 else
                              "Underweight" if drift < 0 else "Overweight")
                    rows.append({"flag": flag, "symbol": sym,
                                 "target_%": round(target_w, 1),
                                 "actual_%": round(actual_w, 1),
                                 "drift_pp": round(drift, 1),
                                 "status": status})
                # Missing planned trades = target rows with 0 actual
                planned_syms = {r["symbol"] for r in rows
                                if r["status"] == "Underweight" and r["actual_%"] < 1}
                if planned_syms:
                    st.warning(f"📋 Planned trades not yet executed: "
                               f"{', '.join(sorted(planned_syms))}")
                st.dataframe(clean_df(pd.DataFrame(rows)),
                             use_container_width=True)
            else:
                st.caption("Drift comparison needs both a plan and trades.")


# ==========================================================================
# Page: ⚖️ Compare & Improve (Phase 3 + Phase 12)
# ==========================================================================
elif page == "⚖️ Compare & Improve":
    st.title("⚖️ Compare & Improve")
    st.caption("**For:** User · **Reads from:** active Mr. Alpha run. "
               "Compare current vs improved portfolio under the same scenario.")
    run = render_active_run_header()
    st.divider()
    if not run:
        st.info("Build a Mr. Alpha plan first.")
    else:
        st.subheader("Comparison Setup")
        st.write(f"Active run **#{run['id']}** · Benchmark **{run['benchmark']}** "
                 f"· Horizon **{run['horizon']}** · Scenario source: "
                 f"**{run.get('scenario_source','—')}**")

        bear = run.get("benchmark_bear_pct")
        base = run.get("benchmark_base_pct")
        bull = run.get("benchmark_bull_pct")
        cash = run.get("starting_cash") or 0
        target_alloc = run.get("allocation") or []

        if all(v is not None for v in (bear, base, bull, cash)) and target_alloc:
            # Scenario values: current = all-cash; improved = the plan
            st.subheader("Portfolio Value Scenarios")
            st.warning("⚠️ Scenario-based estimate, not guaranteed.")
            # Crude assumption: plan ≈ benchmark return for these scenarios
            # (no symbol-by-symbol forecast — that would be fabrication).
            rows = []
            for label, ret in [("Bear", bear), ("Base", base), ("Bull", bull)]:
                current_val = cash   # current = all cash, no market exposure
                improved_val = cash * (1 + ret/100)
                rows.append({
                    "Scenario": label,
                    f"{run['benchmark']} return %": ret,
                    "Current (all cash) $": round(current_val, 0),
                    "Improved (per plan) $": round(improved_val, 0),
                    "Difference $": round(improved_val - current_val, 0),
                })
            st.dataframe(clean_df(pd.DataFrame(rows)),
                         use_container_width=True)

            # Improvement Actions Table — derived from the accepted plan
            st.subheader("Improvement Actions Table")
            actions = []
            for i, p in enumerate(target_alloc):
                sym = str(p.get("symbol", "")).upper()
                if sym == "CASH": continue
                role = p.get("role", "")
                w = p.get("allocation_pct", 0)
                priority = ("Must Fix" if role == "Core" else
                            "Should Improve" if role.startswith("Satellite") else
                            "Optional")
                action_label = ("Add candidate" if role in ("Core","Satellite")
                                else "Hold / Watch")
                actions.append({
                    "Priority": priority,
                    "Action": action_label,
                    "Symbol": sym,
                    "Current weight %": 0,
                    "Target weight %": round(w, 1),
                    "Change pp": round(w, 1),
                    "Reason": p.get("reason", "Per accepted plan"),
                    "Risk impact": "Adds market exposure",
                    "Coherence impact": "Aligned with plan",
                })
            if actions:
                st.dataframe(clean_df(pd.DataFrame(actions)),
                             use_container_width=True)
            st.caption("Action language: Add candidate / Increase candidate / "
                       "Reduce exposure candidate / Exit candidate / Hold / "
                       "Watch. No direct BUY/SELL.")

            # Apply options
            st.subheader("Apply options")
            c = st.columns(4)
            if c[0].button("📤 Export comparison (Markdown)"):
                md = (f"# Compare & Improve · Run #{run['id']}\n\n"
                      f"Scenario source: {run.get('scenario_source','—')}\n\n"
                      f"## Portfolio Value Scenarios\n"
                      + df_to_markdown(pd.DataFrame(rows))
                      + "\n\n## Improvement Actions\n"
                      + df_to_markdown(pd.DataFrame(actions)))
                st.download_button("⬇️ Download", md.encode("utf-8"),
                                   f"compare_run{run['id']}.md",
                                   "text/markdown")
            if c[1].button("👁 Add changes to watchlist"):
                for a in actions:
                    db.add_to_watchlist(a["Symbol"])
                st.success(f"Added {len(actions)} symbols to Watchlist.")
        else:
            st.caption("Active run missing scenario or allocation — rebuild.")


# ==========================================================================
# Page: 🧑‍💼 Investment Manager — Main workflow (3 steps)
# ==========================================================================
elif page == "🧑‍💼 Investment Manager":
    st.title("🧑‍💼 Allocation Engine Diagnostics")
    st.warning("⚙️ **Diagnostic view.** This page shows allocation engine "
               "outputs for testing. The main workflow is **🎩 Mr. Alpha** — "
               "Accept / Make Safer / Export live there.")
    st.caption("Read-only allocation engine diagnostic.")

    # ----- STEP 1: Simple Mandate -----
    st.subheader("Step 1 · Your Mandate")
    c1 = st.columns(3)
    cash = c1[0].number_input("Starting cash ($)", min_value=100.0,
                              value=20000.0, step=1000.0)
    horizon = c1[1].selectbox("Investment horizon", ["3M", "6M", "12M", "2Y"], index=2)
    risk_profile = c1[2].selectbox("Risk profile",
                                   ["Conservative", "Balanced", "Aggressive"],
                                   index=1)
    c2 = st.columns(2)
    asset_pref = c2[0].selectbox("Asset preference",
                                 ["ETFs only", "Stocks only", "Stocks + ETFs",
                                  "Manager's pick"], index=3,
                                 help="Manager's pick = ETFs-heavy for "
                                      "Conservative, stocks-heavy for Aggressive.")
    focus = c2[1].selectbox("Investment focus",
                            ["AI/Tech", "Diversified", "Defensive", "Income",
                             "Custom"], index=1)

    with st.expander("🎛️ Portfolio Constraints & Preferences"):
        ac = st.columns(3)
        target_return_in = ac[0].number_input(
            "Custom target return % (over horizon)", value=0.0, step=1.0,
            help="0 = use smart default (benchmark + 2pp).")
        position_cap_in = ac[1].number_input(
            "Position cap %", value=0.0, step=1.0,
            help="0 = use risk-profile default.")
        cash_reserve_in = ac[2].number_input(
            "Cash reserve %", value=0.0, step=1.0,
            help="0 = use risk-profile default.")
        custom_in = st.text_input("Custom tickers (comma-separated, for "
                                  "focus=Custom)", value="")
        excluded_in = st.text_input("Excluded tickers", value="")

    # Build the mandate object
    mandate = mo.Mandate(
        starting_cash=float(cash), horizon=horizon, risk_profile=risk_profile,
        asset_pref=asset_pref, focus=focus,
        custom_tickers=parse_tickers(custom_in),
        excluded=parse_tickers(excluded_in),
        target_return=float(target_return_in) if target_return_in else None,
        position_cap=float(position_cap_in) if position_cap_in else None,
        cash_reserve=float(cash_reserve_in) if cash_reserve_in else None,
    )

    # ----- STEP 2: Build button + live progress -----
    st.subheader("Step 2 · Build My Portfolio Plan")
    build = st.button("🚀 Build My Portfolio Plan", type="primary",
                      use_container_width=True)

    plan = st.session_state.get("im_plan")
    if build:
        progress_box = st.empty()
        feed = []
        def cb(step, msg):
            feed.append(f"  • {msg}")
            progress_box.code("\n".join(feed[-12:]))  # last 12 lines

        with st.spinner("Researching candidates and building your plan…"):
            try:
                plan = mo.build_plan(mandate, cb)
                st.session_state["im_plan"] = plan
                st.session_state["im_history"] = [plan]   # for diff comparison
                st.success("Plan built.")
            except Exception as exc:
                st.error("Building the plan failed.")
                st.exception(exc)
                plan = None

    # ----- STEP 3: Decision Brief -----
    if plan is not None:
        st.divider()
        st.subheader("Step 3 · Decision Brief")

        # Realism banner
        cls = plan.realism["classification"]
        badge = {"realistic": "🟢", "stretched": "🟡",
                 "unrealistic": "🔴", "unknown": "⚪"}.get(cls, "⚪")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Benchmark",
                     f"{plan.benchmark} · {plan.benchmark_expected_return:.1f}%")
        col_b.metric("Target return", f"{plan.target_return:.1f}%")
        col_c.metric("Realism",
                     f"{badge} {cls.upper()}")
        st.caption(plan.realism["note"])

        # 1. Proposed Allocation
        st.markdown("#### 1) Proposed Allocation")
        alloc = plan.allocation.copy()
        # Build display columns
        disp = pd.DataFrame({
            "Symbol": alloc["symbol"],
            "Asset type": alloc.get("asset_type", "—").astype(str),
            "Allocation %": alloc["allocation_pct"].round(1),
            "Dollar amount": alloc["dollar_amount"].round(0),
            "Role": alloc["role"],
            "Reason": alloc.get("reason",
                                alloc.get("trend", pd.Series(["—"] * len(alloc)))).fillna("—"),
        })
        st.dataframe(clean_df(disp), use_container_width=True)

        # 2. What to do now
        st.markdown("#### 2) What to do now")
        non_cash = alloc[alloc["role"] != "Reserve"]
        buys = non_cash[non_cash["role"].isin(["Core", "Satellite",
                                                "Satellite (fallback)"])]
        if buys.empty:
            st.info("No buy/add candidates emerged under your mandate.")
        else:
            st.write(f"**Suggested Buy/Add ({len(buys)}):** " +
                     ", ".join(buys["symbol"].tolist()))
        if not plan.watch.empty:
            st.write(f"**Watch ({len(plan.watch)}):** " +
                     ", ".join(plan.watch["symbol"].tolist()))
        if not plan.rejected.empty:
            st.write(f"**Avoid ({len(plan.rejected)}):** " +
                     ", ".join(plan.rejected["symbol"].head(15).tolist()))
        if not plan.blocked.empty:
            st.write(f"**Need more data ({len(plan.blocked)}):** " +
                     ", ".join(plan.blocked["symbol"].tolist()))

        # 3. Why this plan
        st.markdown("#### 3) Why this plan")
        if buys.empty:
            st.caption("No top picks to explain.")
        else:
            for _, p in buys.head(5).iterrows():
                with st.expander(f"📌 {p['symbol']} — {p['role']}"):
                    st.write(f"**Evidence:** trend = {p.get('trend','N/A')}, "
                             f"momentum = {fmt_num(p.get('momentum'))}, "
                             f"RS vs SPY = {fmt_pct(p.get('rs_spy')) if pd.notna(p.get('rs_spy')) else 'N/A'}, "
                             f"3M return = {fmt_pct(p.get('ret_3m')) if pd.notna(p.get('ret_3m')) else 'N/A'}")
                    st.write(f"**Risk:** volatility = "
                             f"{fmt_pct(p.get('volatility')) if pd.notna(p.get('volatility')) else 'N/A'}, "
                             f"max drawdown = "
                             f"{fmt_pct(p.get('drawdown')) if pd.notna(p.get('drawdown')) else 'N/A'}, "
                             f"risk score = {fmt_num(p.get('risk_score'))}")
                    st.write(f"**Data source:** yfinance / Finnhub · "
                             f"**Generated:** {plan.generated_at}")
                    st.write(f"**Alternative scenario:** if "
                             f"{plan.benchmark} delivers only half of "
                             f"{plan.benchmark_expected_return:.1f}%, "
                             f"expect this position to lag accordingly. "
                             "Re-review at horizon mid-point.")

        # User actions (Accept, Make Safer, Export, etc.) removed —
        # they belong exclusively to 🎩 Mr. Alpha.
        st.divider()
        st.info("To **Accept**, **Make Safer / More Aggressive**, **Save as "
                "Watchlist**, or **Export** this plan, open the 🎩 Mr. Alpha page.")


# ==========================================================================
# Page: 📄 Investment Reports (Phase 6)
# ==========================================================================
elif page == "📄 Investment Reports":
    st.title("📄 Investment Reports")
    st.caption("Export research, portfolio reviews, and recommendations. "
               "Markdown + CSV supported.")

    st.subheader("Equity research reports")
    reps = db.list_research_reports()
    if reps.empty:
        st.caption("No research reports yet.")
    else:
        st.dataframe(clean_df(reps.head(20)), use_container_width=True)
        if not reps.empty:
            pick = st.selectbox("Export report", reps["id"].tolist())
            rep = db.get_research_report(int(pick))
            if rep:
                st.download_button(f"⬇️ {rep['symbol']} (Markdown)",
                                   rep["report_md"].encode("utf-8"),
                                   f"{rep['symbol']}_research.md",
                                   "text/markdown")
        st.download_button("⬇️ All research metadata (CSV)",
                           df_to_csv_bytes(reps),
                           "research_index.csv", "text/csv")

    st.subheader("Portfolio reviews")
    pr = db.list_portfolio_reviews()
    if pr.empty:
        st.caption("No portfolio reviews yet.")
    else:
        st.dataframe(clean_df(pr.head(20)), use_container_width=True)
        if not pr.empty:
            ppick = st.selectbox("Export review", pr["id"].tolist())
            review = db.get_portfolio_review(int(ppick))
            if review:
                st.download_button("⬇️ Review (Markdown)",
                                   review["review_md"].encode("utf-8"),
                                   "portfolio_review.md", "text/markdown")
        st.download_button("⬇️ All review metadata (CSV)",
                           df_to_csv_bytes(pr),
                           "review_index.csv", "text/csv")

    st.caption("Decision-support disclaimer: All reports are rule-based "
               "aggregations of real market data. They are not financial "
               "advice. Final investment decisions are yours.")


# ==========================================================================
# Page: APIs & Data Providers (NEW — Phase 1)
# ==========================================================================
elif page == "🔌 APIs":
    st.title("🔌 APIs & Data Providers")

    key, source = get_finnhub_api_key()
    enabled = key is not None

    c = st.columns(3)
    c[0].metric("Finnhub", "On" if enabled else "Off")
    c[1].metric("Key source", source)
    c[2].metric("yfinance fallback", "Enabled")

    st.caption("Provider priority: 1) Finnhub if available  2) yfinance fallback "
               "(Yahoo, unofficial / possibly delayed).  If both fail → BLOCKED.")

    st.divider()
    st.subheader("Runtime API key (this session only)")
    runtime = st.text_input(
        "Finnhub API Key", type="password",
        help="Paste your Finnhub key here for this session. For production, "
             "use Streamlit secrets.")
    cc = st.columns(3)
    if cc[0].button("Save runtime key") and runtime:
        st.session_state["FINNHUB_API_KEY_RUNTIME"] = runtime.strip()
        st.success("Runtime key saved for this session.")
        st.rerun()
    if cc[1].button("Test Finnhub Connection"):
        ok, msg = test_connection()
        st.session_state["finnhub_last_test"] = (
            datetime.now(timezone.utc).replace(microsecond=0).isoformat(), ok, msg)
        (st.success if ok else st.error)(msg)
    if cc[2].button("Clear Runtime API Key"):
        st.session_state.pop("FINNHUB_API_KEY_RUNTIME", None)
        st.success("Runtime key cleared.")
        st.rerun()

    last = st.session_state.get("finnhub_last_test")
    if last:
        st.caption(f"Last test: {last[0]} · result: "
                   f"{'success' if last[1] else 'failed'} · {last[2]}")

    st.warning("Runtime API keys entered here are temporary and reset when the "
               "app restarts. For production, configure Streamlit secrets.")

    st.divider()
    st.subheader("Production setup (Streamlit Cloud)")
    st.code('FINNHUB_API_KEY = "your_key_here"', language="toml")
    st.caption("App settings → Secrets → paste the line above. The key is read "
               "automatically; it is never displayed or stored in the database.")


# ==========================================================================
# Page: Recommendation Log
# ==========================================================================
elif page == "Recommendation Log":
    st.title("Recommendation Log")
    hist = db.get_recommendation_history()
    if hist.empty:
        st.info("No recommendations recorded yet.")
    else:
        st.dataframe(clean_df(hist), use_container_width=True, height=520)
        st.caption("De-duplicated: identical ticker+decision+price+timestamp "
                   "is logged once.")


# ==========================================================================
# Page: Export Reports
# ==========================================================================
elif page == "Export Reports":
    st.title("Export Reports")
    gen = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    wl = db.get_watchlist()
    if wl:
        sig_df = analyze(tuple(wl))
        sig_df["generated_at"] = gen
        st.download_button("⬇️ Watchlist signals CSV",
                           df_to_csv_bytes(sig_df),
                           "watchlist_signals.csv", "text/csv")
    holdings = db.get_holdings()
    if not holdings.empty:
        prices = fetch_many(holdings["ticker"].tolist())
        valued = value_holdings(holdings, prices)
        valued["generated_at"] = gen
        st.download_button("⬇️ Portfolio report CSV",
                           df_to_csv_bytes(valued),
                           "portfolio_report.csv", "text/csv")
        st.download_button("⬇️ Rebalancing report CSV",
                           df_to_csv_bytes(rebalance(valued)),
                           "rebalancing_report.csv", "text/csv")
    hist = db.get_recommendation_history()
    if not hist.empty:
        st.download_button("⬇️ Recommendation history CSV",
                           df_to_csv_bytes(hist),
                           "recommendation_history.csv", "text/csv")
    st.caption(f"Generated at {gen}. Exports include provider, timestamp, "
               "status, decision, and reason where applicable.")


# --------------------------------------------------------------------------
# Fallback: if the selected page is somehow unknown/None, show a safe message
# instead of a blank screen.
# --------------------------------------------------------------------------
else:
    st.title("Market Overview")
    st.info("Page not recognized — showing a safe default. "
            "Use the sidebar to navigate.")
