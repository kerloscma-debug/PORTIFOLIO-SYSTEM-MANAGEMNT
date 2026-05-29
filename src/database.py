"""
database.py
-----------
Persistence layer.

  - Local default: SQLite file (portfolio.db).
  - Railway: if DATABASE_URL is set, use PostgreSQL instead.

We use SQLAlchemy Core so the same code targets both engines. Tables:
  watchlist, holdings, price_history, signal_history,
  recommendations, system_logs.

Every recommendation is saved with the full audit fields the spec requires
(ticker, timestamp, price, momentum/trend/risk scores, decision, reason,
data source, data timestamp).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

import pandas as pd
from sqlalchemy import (
    create_engine, MetaData, Table, Column, Integer, String, Float, Text,
    DateTime, insert, select, delete, update,
)
from sqlalchemy.engine import Engine

from .decision_engine import Decision
from .utils import safe_float


def _database_url() -> str:
    """
    Resolve the DB URL. Railway/Heroku style 'postgres://' is normalized to
    the SQLAlchemy-required 'postgresql://'.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        import tempfile
        sqlite_path = os.environ.get(
            "SQLITE_PATH",
            os.path.join(tempfile.gettempdir(), "portfolio.db"))
        return f"sqlite:///{sqlite_path}"
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


_engine: Optional[Engine] = None
_metadata = MetaData()

watchlist = Table(
    "watchlist", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(20), unique=True, nullable=False),
    Column("added_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

holdings = Table(
    "holdings", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(20), nullable=False),
    Column("quantity", Float),
    Column("avg_cost", Float),
    Column("target_weight", Float),
    Column("updated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

price_history = Table(
    "price_history", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(20), nullable=False),
    Column("price", Float),
    Column("data_timestamp", String(40)),
    Column("source", String(40)),
    Column("recorded_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

signal_history = Table(
    "signal_history", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(20), nullable=False),
    Column("momentum_score", Float),
    Column("trend_score", Float),
    Column("risk_score", Float),
    Column("recorded_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

recommendations = Table(
    "recommendations", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(20), nullable=False),
    Column("decision", String(20)),
    Column("reason", Text),
    Column("rule_fired", Text),
    Column("price", Float),
    Column("momentum_score", Float),
    Column("trend_score", Float),
    Column("risk_score", Float),
    Column("source", String(40)),
    Column("data_timestamp", String(40)),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

alert_state = Table(
    # Remembers the last decision label we ALERTED on per ticker, so the
    # Telegram layer can fire only on changes (HOLD -> EXIT) rather than
    # re-sending the same message every run. Optional feature; harmless if unused.
    "alert_state", _metadata,
    Column("ticker", String(20), primary_key=True),
    Column("last_label", String(20)),
    Column("updated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

paper_accounts = Table(
    "paper_accounts", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(80), unique=True),
    Column("base_currency", String(8), default="USD"),
    Column("starting_cash", Float, default=0.0),
    Column("current_cash", Float, default=0.0),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("updated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

paper_transactions = Table(
    "paper_transactions", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("account_id", Integer),
    Column("timestamp", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("action", String(20)),  # CASH_DEPOSIT/CASH_WITHDRAWAL/BUY/SELL
    Column("ticker", String(20)),
    Column("quantity", Float),
    Column("price", Float),
    Column("gross_amount", Float),
    Column("fees", Float),
    Column("net_amount", Float),
    Column("provider", String(40)),
    Column("data_timestamp", String(40)),
    Column("is_manual_price", Integer, default=0),
    Column("notes", Text),
)

paper_positions = Table(
    "paper_positions", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("account_id", Integer),
    Column("ticker", String(20)),
    Column("quantity", Float, default=0.0),
    Column("average_cost", Float, default=0.0),
    Column("total_cost", Float, default=0.0),
    Column("realized_pl", Float, default=0.0),
    Column("last_buy_price", Float),
    Column("updated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

portfolio_sessions = Table(
    "portfolio_sessions", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_name", String(120), unique=True),
    Column("benchmark", String(20), default="SPY"),
    Column("investment_horizon", String(40)),     # e.g. "3M","12M","2Y"
    Column("starting_cash", Float, default=0.0),
    Column("required_return", Float),               # % over horizon
    Column("required_alpha", Float),                # % over benchmark
    Column("benchmark_expected_return", Float),     # % (user-supplied outlook)
    Column("max_drawdown", Float),
    Column("risk_profile", String(40)),
    Column("status", String(20), default="ACTIVE"), # ACTIVE/CLOSED/PAUSED
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

trade_log = Table(
    # Manual Trade Logging — the user records trades executed OUTSIDE the
    # platform. The platform NEVER places orders; it only tracks what the
    # user reports here, to compute actual portfolio + performance.
    "trade_log", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", Integer),
    Column("ticker", String(20)),
    Column("action", String(8)),                    # BUY / SELL
    Column("quantity", Float),
    Column("execution_price", Float),
    Column("execution_time", String(40)),
    Column("broker", String(60)),
    Column("fees", Float, default=0.0),
    Column("notes", Text),
    Column("logged_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

instruments = Table(
    "instruments", _metadata,
    Column("symbol", String(20), primary_key=True),
    Column("name", String(200)),
    Column("asset_type", String(20)),     # Stock / ETF / Index / Crypto / FX
    Column("exchange", String(40)),
    Column("country", String(40)),
    Column("currency", String(8)),
    Column("sector", String(80)),
    Column("industry", String(80)),
    Column("market_cap", Float),
    Column("avg_volume", Float),
    Column("price", Float),
    Column("pe", Float),
    Column("pb", Float),
    Column("dividend_yield", Float),
    Column("etf_category", String(80)),
    Column("etf_expense_ratio", Float),
    Column("etf_aum", Float),
    Column("provider_source", String(40)),
    Column("validation_status", String(20)),  # valid / invalid / unverified
    Column("last_updated", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("source_notes", Text),              # how user added it
)

saved_universes = Table(
    "saved_universes", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(120), unique=True),
    Column("description", Text),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("last_refreshed", DateTime),
    Column("provider_used", String(40)),
    Column("session_id", Integer),             # optional link to portfolio session
)

universe_members = Table(
    "universe_members", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("universe_id", Integer),
    Column("symbol", String(20)),
)

research_reports = Table(
    "research_reports", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(20)),
    Column("mode", String(20)),                # data-only / rule-based / ai-assisted
    Column("report_md", Text),                  # markdown body
    Column("data_sources", String(120)),
    Column("generated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

portfolio_reviews = Table(
    "portfolio_reviews", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("session_id", Integer),
    Column("universe_id", Integer),
    Column("mode", String(20)),
    Column("review_md", Text),
    Column("generated_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

mr_alpha_runs = Table(
    "mr_alpha_runs", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("status", String(20), default="active"),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("last_updated", DateTime, default=lambda: datetime.now(timezone.utc)),
    Column("starting_cash", Float),
    Column("horizon", String(8)),
    Column("risk_profile", String(20)),
    Column("asset_pref", String(40)),
    Column("focus", String(40)),
    Column("custom_tickers_json", Text),
    Column("excluded_tickers_json", Text),
    Column("force_include_json", Text),
    Column("benchmark", String(20)),
    Column("benchmark_base_pct", Float),
    Column("benchmark_bear_pct", Float),
    Column("benchmark_bull_pct", Float),
    Column("benchmark_confidence", String(20)),
    Column("scenario_source", String(40)),
    Column("required_alpha_pct", Float),
    Column("planning_target_pct", Float),
    Column("realism_classification", String(40)),
    Column("realism_note", Text),
    Column("allocation_json", Text),
    Column("macro_regime_json", Text),
    Column("forward_outlook_json", Text),
    Column("governance_json", Text),
    Column("decision_brief_md", Text),
    Column("audit_json", Text),
)

audit_log = Table(
    "audit_log", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", Integer),
    Column("event", String(80)),
    Column("payload_json", Text),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

system_logs = Table(
    "system_logs", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("level", String(10)),
    Column("message", Text),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)


def get_engine() -> Engine:
    """
    Create engine + ensure tables exist. Per-table creation with checkfirst,
    so a single problematic table can't crash the whole app boot. Any table
    that fails to create is logged but the rest proceed — the app stays up.
    """
    global _engine
    if _engine is None:
        url = _database_url()
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        _engine = create_engine(url, connect_args=connect_args, future=True)
        # Create each table individually with checkfirst=True. If one fails
        # (e.g. legacy schema conflict), continue with the others.
        failed = []
        for table in _metadata.sorted_tables:
            try:
                table.create(_engine, checkfirst=True)
            except Exception as exc:
                failed.append(f"{table.name}: {exc}")
        if failed:
            # Log to stderr so it shows up in Streamlit Cloud logs, but
            # never crash. App will still run; pages that depend on the
            # failed table will degrade gracefully.
            import sys
            print(f"[database] table creation issues (continuing): {failed}",
                  file=sys.stderr)
    return _engine


def backend_name() -> str:
    return "PostgreSQL" if _database_url().startswith("postgresql") else "SQLite"


# ---------- watchlist ----------
def add_to_watchlist(ticker: str) -> None:
    eng = get_engine()
    ticker = ticker.strip().upper()
    with eng.begin() as conn:
        exists = conn.execute(
            select(watchlist.c.id).where(watchlist.c.ticker == ticker)
        ).first()
        if not exists:
            conn.execute(insert(watchlist).values(ticker=ticker))


def remove_from_watchlist(ticker: str) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(delete(watchlist).where(watchlist.c.ticker == ticker.upper()))


def get_watchlist() -> list[str]:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(watchlist.c.ticker).order_by(watchlist.c.ticker)).all()
    return [r[0] for r in rows]


# ---------- holdings ----------
def save_holdings(df: pd.DataFrame) -> None:
    """Replace the holdings table with the provided DataFrame."""
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(delete(holdings))
        for _, row in df.iterrows():
            conn.execute(insert(holdings).values(
                ticker=str(row.get("ticker", "")).upper().strip(),
                quantity=row.get("quantity"),
                avg_cost=row.get("avg_cost"),
                target_weight=row.get("target_weight"),
            ))


def get_holdings() -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            holdings.c.ticker, holdings.c.quantity,
            holdings.c.avg_cost, holdings.c.target_weight,
        )).all()
    if not rows:
        return pd.DataFrame(columns=["ticker", "quantity", "avg_cost", "target_weight"])
    return pd.DataFrame(rows, columns=["ticker", "quantity", "avg_cost", "target_weight"])


# ---------- recommendations & history ----------
def save_recommendation(d: Decision) -> None:
    """
    Insert a recommendation, with de-duplication (Phase 12).

    Streamlit reruns can call this repeatedly. To keep the log clean, we skip
    the insert if an identical recommendation (same ticker + decision + price +
    same data_timestamp) already exists. This prevents the log from filling
    with duplicates while still capturing every genuine change.
    """
    eng = get_engine()
    with eng.begin() as conn:
        dup = conn.execute(
            select(recommendations.c.id).where(
                (recommendations.c.ticker == d.ticker) &
                (recommendations.c.decision == d.label) &
                (recommendations.c.data_timestamp == d.data_timestamp) &
                (recommendations.c.price == d.price_used)
            ).limit(1)
        ).first()
        if dup:
            return  # identical row already logged; skip
        conn.execute(insert(recommendations).values(
            ticker=d.ticker, decision=d.label, reason=d.reason,
            rule_fired=d.rule_fired, price=d.price_used,
            momentum_score=d.momentum_score, trend_score=d.trend_score,
            risk_score=d.risk_score, source=d.source,
            data_timestamp=d.data_timestamp,
        ))


def save_signal_snapshot(ticker: str, mom, trend, risk) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(insert(signal_history).values(
            ticker=ticker, momentum_score=mom, trend_score=trend, risk_score=risk,
        ))


def save_price_point(ticker: str, price, data_ts, source) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(insert(price_history).values(
            ticker=ticker, price=price, data_timestamp=data_ts, source=source,
        ))


def get_recommendation_history(limit: int = 500) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(
            select(
                recommendations.c.created_at, recommendations.c.ticker,
                recommendations.c.decision, recommendations.c.price,
                recommendations.c.momentum_score, recommendations.c.trend_score,
                recommendations.c.risk_score, recommendations.c.reason,
                recommendations.c.source, recommendations.c.data_timestamp,
            ).order_by(recommendations.c.created_at.desc()).limit(limit)
        ).all()
    cols = ["created_at", "ticker", "decision", "price", "momentum_score",
            "trend_score", "risk_score", "reason", "source", "data_timestamp"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_last_alert_label(ticker: str) -> Optional[str]:
    """Last decision label we alerted on for this ticker, or None."""
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(
            select(alert_state.c.last_label).where(
                alert_state.c.ticker == ticker.upper())
        ).first()
    return row[0] if row else None


def set_last_alert_label(ticker: str, label: str) -> None:
    """Upsert the last alerted label for a ticker."""
    eng = get_engine()
    ticker = ticker.upper()
    with eng.begin() as conn:
        exists = conn.execute(
            select(alert_state.c.ticker).where(alert_state.c.ticker == ticker)
        ).first()
        if exists:
            conn.execute(
                update(alert_state).where(alert_state.c.ticker == ticker).values(
                    last_label=label, updated_at=datetime.now(timezone.utc))
            )
        else:
            conn.execute(insert(alert_state).values(ticker=ticker, last_label=label))


# ---------- paper trading (Phase 7-8) ----------
def paper_get_or_create_account(name: str = "Default Simulation") -> dict:
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(select(
            paper_accounts.c.id, paper_accounts.c.name,
            paper_accounts.c.current_cash, paper_accounts.c.starting_cash
        ).where(paper_accounts.c.name == name)).first()
        if row:
            return {"id": row[0], "name": row[1], "current_cash": row[2] or 0.0,
                    "starting_cash": row[3] or 0.0}
        res = conn.execute(insert(paper_accounts).values(
            name=name, base_currency="USD", starting_cash=0.0, current_cash=0.0))
        acct_id = res.inserted_primary_key[0]
    return {"id": acct_id, "name": name, "current_cash": 0.0, "starting_cash": 0.0}


def paper_get_account(account_id: int) -> dict:
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(select(
            paper_accounts.c.id, paper_accounts.c.name,
            paper_accounts.c.current_cash, paper_accounts.c.starting_cash
        ).where(paper_accounts.c.id == account_id)).first()
    return {"id": row[0], "name": row[1], "current_cash": row[2] or 0.0,
            "starting_cash": row[3] or 0.0} if row else {}


def paper_adjust_cash(account_id: int, delta: float) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        acct = conn.execute(select(paper_accounts.c.current_cash).where(
            paper_accounts.c.id == account_id)).first()
        cur = (acct[0] or 0.0) if acct else 0.0
        conn.execute(update(paper_accounts).where(
            paper_accounts.c.id == account_id).values(
            current_cash=cur + delta,
            updated_at=datetime.now(timezone.utc)))


def paper_get_position(account_id: int, ticker: str) -> Optional[dict]:
    eng = get_engine()
    ticker = ticker.upper()
    with eng.begin() as conn:
        row = conn.execute(select(
            paper_positions.c.quantity, paper_positions.c.average_cost,
            paper_positions.c.total_cost, paper_positions.c.realized_pl,
            paper_positions.c.last_buy_price
        ).where((paper_positions.c.account_id == account_id) &
                (paper_positions.c.ticker == ticker))).first()
    if not row:
        return None
    return {"quantity": row[0] or 0.0, "average_cost": row[1] or 0.0,
            "total_cost": row[2] or 0.0, "realized_pl": row[3] or 0.0,
            "last_buy_price": row[4]}


def paper_upsert_position(account_id: int, ticker: str, quantity: float,
                          average_cost: float, total_cost: float,
                          realized_add: float = 0.0,
                          last_buy_price=None) -> None:
    eng = get_engine()
    ticker = ticker.upper()
    with eng.begin() as conn:
        existing = conn.execute(select(
            paper_positions.c.id, paper_positions.c.realized_pl
        ).where((paper_positions.c.account_id == account_id) &
                (paper_positions.c.ticker == ticker))).first()
        if existing:
            prior_realized = existing[1] or 0.0
            conn.execute(update(paper_positions).where(
                paper_positions.c.id == existing[0]).values(
                quantity=quantity, average_cost=average_cost,
                total_cost=total_cost,
                realized_pl=prior_realized + realized_add,
                last_buy_price=last_buy_price,
                updated_at=datetime.now(timezone.utc)))
        else:
            conn.execute(insert(paper_positions).values(
                account_id=account_id, ticker=ticker, quantity=quantity,
                average_cost=average_cost, total_cost=total_cost,
                realized_pl=realized_add, last_buy_price=last_buy_price))


def paper_log_txn(account_id, action, ticker, quantity, price, gross, fees,
                  net, provider, data_ts, manual, notes) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(insert(paper_transactions).values(
            account_id=account_id, action=action, ticker=ticker,
            quantity=quantity, price=price, gross_amount=gross, fees=fees,
            net_amount=net, provider=provider, data_timestamp=data_ts,
            is_manual_price=1 if manual else 0, notes=notes))


def paper_all_positions(account_id: int) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            paper_positions.c.ticker, paper_positions.c.quantity,
            paper_positions.c.average_cost, paper_positions.c.realized_pl,
            paper_positions.c.last_buy_price
        ).where((paper_positions.c.account_id == account_id) &
                (paper_positions.c.quantity > 0))).all()
    cols = ["ticker", "quantity", "average_cost", "realized_pl", "last_buy_price"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def paper_transactions_df(account_id: int) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            paper_transactions.c.timestamp, paper_transactions.c.action,
            paper_transactions.c.ticker, paper_transactions.c.quantity,
            paper_transactions.c.price, paper_transactions.c.gross_amount,
            paper_transactions.c.fees, paper_transactions.c.net_amount,
            paper_transactions.c.provider, paper_transactions.c.data_timestamp,
            paper_transactions.c.is_manual_price, paper_transactions.c.notes
        ).where(paper_transactions.c.account_id == account_id
                ).order_by(paper_transactions.c.timestamp.desc())).all()
    cols = ["timestamp", "action", "ticker", "quantity", "price", "gross_amount",
            "fees", "net_amount", "provider", "data_timestamp",
            "is_manual_price", "notes"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


# ---------- portfolio sessions + manual trade logging (Phase 1) ----------
def create_session(name, benchmark, horizon, starting_cash, required_return,
                   required_alpha, benchmark_expected_return, max_drawdown,
                   risk_profile) -> int:
    eng = get_engine()
    with eng.begin() as conn:
        existing = conn.execute(select(portfolio_sessions.c.id).where(
            portfolio_sessions.c.session_name == name)).first()
        if existing:
            return existing[0]
        res = conn.execute(insert(portfolio_sessions).values(
            session_name=name, benchmark=benchmark, investment_horizon=horizon,
            starting_cash=starting_cash, required_return=required_return,
            required_alpha=required_alpha,
            benchmark_expected_return=benchmark_expected_return,
            max_drawdown=max_drawdown, risk_profile=risk_profile,
            status="ACTIVE"))
        return res.inserted_primary_key[0]


def get_sessions() -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            portfolio_sessions.c.id, portfolio_sessions.c.session_name,
            portfolio_sessions.c.benchmark, portfolio_sessions.c.investment_horizon,
            portfolio_sessions.c.starting_cash, portfolio_sessions.c.required_return,
            portfolio_sessions.c.required_alpha,
            portfolio_sessions.c.benchmark_expected_return,
            portfolio_sessions.c.status)).all()
    cols = ["id", "session_name", "benchmark", "horizon", "starting_cash",
            "required_return", "required_alpha", "benchmark_expected_return",
            "status"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def log_trade(session_id, ticker, action, quantity, execution_price,
              execution_time, broker, fees, notes) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(insert(trade_log).values(
            session_id=session_id, ticker=ticker.upper(), action=action.upper(),
            quantity=quantity, execution_price=execution_price,
            execution_time=execution_time, broker=broker, fees=fees or 0.0,
            notes=notes))


def get_trades(session_id: int) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            trade_log.c.execution_time, trade_log.c.ticker, trade_log.c.action,
            trade_log.c.quantity, trade_log.c.execution_price, trade_log.c.fees,
            trade_log.c.broker, trade_log.c.notes
        ).where(trade_log.c.session_id == session_id
                ).order_by(trade_log.c.logged_at.desc())).all()
    cols = ["execution_time", "ticker", "action", "quantity",
            "execution_price", "fees", "broker", "notes"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def actual_positions(session_id: int) -> pd.DataFrame:
    """
    Reconstruct actual holdings from the manual trade log (BUY adds, SELL
    reduces; weighted average cost). Pure aggregation of what the user
    reported — no market calls here.
    """
    trades = get_trades(session_id)
    if trades.empty:
        return pd.DataFrame(columns=["ticker", "quantity", "avg_cost",
                                     "realized_pl"])
    book: dict[str, dict] = {}
    # process oldest-first for correct cost basis
    for _, t in trades.iloc[::-1].iterrows():
        tk = str(t["ticker"]).upper()
        qty = safe_float(t["quantity"]) or 0.0
        px = safe_float(t["execution_price"]) or 0.0
        fee = safe_float(t["fees"]) or 0.0
        b = book.setdefault(tk, {"qty": 0.0, "cost": 0.0, "realized": 0.0})
        if str(t["action"]).upper() == "BUY":
            b["cost"] += qty * px + fee
            b["qty"] += qty
        else:  # SELL
            if b["qty"] > 0:
                avg = b["cost"] / b["qty"]
                sell_qty = min(qty, b["qty"])
                b["realized"] += (px - avg) * sell_qty - fee
                b["cost"] -= avg * sell_qty
                b["qty"] -= sell_qty
    rows = []
    for tk, b in book.items():
        if b["qty"] > 1e-9:
            rows.append({"ticker": tk, "quantity": round(b["qty"], 4),
                         "avg_cost": round(b["cost"] / b["qty"], 4),
                         "realized_pl": round(b["realized"], 2)})
        elif abs(b["realized"]) > 1e-9:
            rows.append({"ticker": tk, "quantity": 0.0, "avg_cost": 0.0,
                         "realized_pl": round(b["realized"], 2)})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["ticker", "quantity", "avg_cost", "realized_pl"])


# ---------- instruments / symbol library (Phase 2) ----------
def upsert_instrument(symbol: str, **fields) -> None:
    eng = get_engine()
    symbol = symbol.strip().upper()
    fields["last_updated"] = datetime.now(timezone.utc)
    with eng.begin() as conn:
        exists = conn.execute(select(instruments.c.symbol).where(
            instruments.c.symbol == symbol)).first()
        if exists:
            conn.execute(update(instruments).where(
                instruments.c.symbol == symbol).values(**fields))
        else:
            conn.execute(insert(instruments).values(symbol=symbol, **fields))


def get_instruments(filters: Optional[dict] = None) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(instruments)).all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r._mapping) for r in rows])
    if filters:
        for col, val in filters.items():
            if val and col in df.columns:
                df = df[df[col].astype(str).str.contains(str(val), case=False, na=False)]
    return df


def delete_instrument(symbol: str) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(delete(instruments).where(
            instruments.c.symbol == symbol.upper()))


# ---------- universes (Phase 3) ----------
def create_universe(name, description, symbols, provider_used) -> int:
    eng = get_engine()
    with eng.begin() as conn:
        existing = conn.execute(select(saved_universes.c.id).where(
            saved_universes.c.name == name)).first()
        if existing:
            uid = existing[0]
            conn.execute(delete(universe_members).where(
                universe_members.c.universe_id == uid))
        else:
            res = conn.execute(insert(saved_universes).values(
                name=name, description=description,
                last_refreshed=datetime.now(timezone.utc),
                provider_used=provider_used))
            uid = res.inserted_primary_key[0]
        for s in symbols:
            conn.execute(insert(universe_members).values(
                universe_id=uid, symbol=s.upper()))
    return uid


def list_universes() -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            saved_universes.c.id, saved_universes.c.name,
            saved_universes.c.description, saved_universes.c.created_at,
            saved_universes.c.last_refreshed, saved_universes.c.provider_used,
            saved_universes.c.session_id)).all()
    cols = ["id", "name", "description", "created_at", "last_refreshed",
            "provider_used", "session_id"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_universe_symbols(universe_id: int) -> list:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(universe_members.c.symbol).where(
            universe_members.c.universe_id == universe_id)).all()
    return [r[0] for r in rows]


def link_universe_to_session(universe_id: int, session_id: int) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(update(saved_universes).where(
            saved_universes.c.id == universe_id).values(
            session_id=session_id))


def delete_universe(universe_id: int) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(delete(universe_members).where(
            universe_members.c.universe_id == universe_id))
        conn.execute(delete(saved_universes).where(
            saved_universes.c.id == universe_id))


# ---------- research reports + portfolio reviews ----------
def save_research_report(symbol, mode, report_md, sources) -> int:
    eng = get_engine()
    with eng.begin() as conn:
        res = conn.execute(insert(research_reports).values(
            symbol=symbol.upper(), mode=mode, report_md=report_md,
            data_sources=sources))
        return res.inserted_primary_key[0]


def list_research_reports() -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            research_reports.c.id, research_reports.c.symbol,
            research_reports.c.mode, research_reports.c.data_sources,
            research_reports.c.generated_at
        ).order_by(research_reports.c.generated_at.desc())).all()
    cols = ["id", "symbol", "mode", "data_sources", "generated_at"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_research_report(report_id: int) -> Optional[dict]:
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(select(research_reports).where(
            research_reports.c.id == report_id)).first()
    return dict(row._mapping) if row else None


def save_portfolio_review(session_id, universe_id, mode, review_md) -> int:
    eng = get_engine()
    with eng.begin() as conn:
        res = conn.execute(insert(portfolio_reviews).values(
            session_id=session_id, universe_id=universe_id,
            mode=mode, review_md=review_md))
        return res.inserted_primary_key[0]


def list_portfolio_reviews() -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            portfolio_reviews.c.id, portfolio_reviews.c.session_id,
            portfolio_reviews.c.universe_id, portfolio_reviews.c.mode,
            portfolio_reviews.c.generated_at
        ).order_by(portfolio_reviews.c.generated_at.desc())).all()
    cols = ["id", "session_id", "universe_id", "mode", "generated_at"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def get_portfolio_review(review_id: int) -> Optional[dict]:
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(select(portfolio_reviews).where(
            portfolio_reviews.c.id == review_id)).first()
    return dict(row._mapping) if row else None


# ---------- Mr. Alpha runs (Phase 1 — single source of truth) ----------
import json as _json

def save_mr_alpha_run(payload: dict) -> int:
    eng = get_engine()
    serializable = {}
    for k, v in payload.items():
        if k.endswith("_json") and not isinstance(v, str):
            serializable[k] = _json.dumps(v, default=str)
        else:
            serializable[k] = v
    serializable.setdefault("status", "active")
    serializable["last_updated"] = datetime.now(timezone.utc)
    with eng.begin() as conn:
        conn.execute(update(mr_alpha_runs).where(
            mr_alpha_runs.c.status == "active").values(status="superseded"))
        res = conn.execute(insert(mr_alpha_runs).values(**serializable))
        return res.inserted_primary_key[0]


def get_active_run() -> Optional[dict]:
    eng = get_engine()
    with eng.begin() as conn:
        row = conn.execute(select(mr_alpha_runs).where(
            mr_alpha_runs.c.status.in_(["active", "accepted"])
        ).order_by(mr_alpha_runs.c.last_updated.desc())).first()
    if not row:
        return None
    d = dict(row._mapping)
    for k in ("custom_tickers_json", "excluded_tickers_json",
              "force_include_json", "allocation_json", "audit_json",
              "macro_regime_json", "forward_outlook_json", "governance_json"):
        v = d.get(k)
        if isinstance(v, str) and v:
            try:
                d[k.replace("_json", "")] = _json.loads(v)
            except Exception:
                d[k.replace("_json", "")] = None
    return d


def accept_run(run_id: int) -> None:
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(update(mr_alpha_runs).where(
            mr_alpha_runs.c.id == run_id).values(
            status="accepted",
            last_updated=datetime.now(timezone.utc)))


def write_audit(run_id, event: str, payload) -> None:
    try:
        eng = get_engine()
        with eng.begin() as conn:
            conn.execute(insert(audit_log).values(
                run_id=run_id, event=event,
                payload_json=_json.dumps(payload, default=str)))
    except Exception:
        pass


def list_audit(run_id: int) -> pd.DataFrame:
    eng = get_engine()
    with eng.begin() as conn:
        rows = conn.execute(select(
            audit_log.c.id, audit_log.c.event, audit_log.c.created_at,
            audit_log.c.payload_json
        ).where(audit_log.c.run_id == run_id
                ).order_by(audit_log.c.created_at.asc())).all()
    cols = ["id", "event", "created_at", "payload_json"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def log(level: str, message: str) -> None:
    try:
        eng = get_engine()
        with eng.begin() as conn:
            conn.execute(insert(system_logs).values(level=level, message=message))
    except Exception:
        pass  # logging must never crash the app
