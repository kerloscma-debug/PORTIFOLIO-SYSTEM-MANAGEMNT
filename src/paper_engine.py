"""
paper_engine.py  (Phase 7-8)
----------------------------
Virtual paper-trading logic. PURE functions + DB I/O — no Streamlit, no
network. This is deliberately separate from real holdings (spec: never mix
paper trading with real holdings).

A paper trade NEVER touches a broker and NEVER places a real order. Prices
used for trades come from the caller (who got them from the real provider
router); this module only does the cash/position/P-L arithmetic and storage.

Key math:
  weighted average cost on BUY:
    new_qty   = old_qty + buy_qty
    new_total = old_total_cost + (buy_qty*price) + fees
    new_avg   = new_total / new_qty
  realized P/L on SELL:
    realized  = (price - avg_cost) * sell_qty - fees
  unrealized P/L (if-sold-now):
    unrealized = (latest_price - avg_cost) * qty
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from .utils import safe_float


@dataclass
class TradeResult:
    ok: bool
    message: str
    realized_pl: Optional[float] = None


def _now():
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# Cash
# --------------------------------------------------------------------------
def deposit_cash(db, account_id: int, amount: float, notes: str = "") -> TradeResult:
    amt = safe_float(amount)
    if amt is None or amt <= 0:
        return TradeResult(False, "Deposit must be greater than 0.")
    db.paper_adjust_cash(account_id, amt)
    db.paper_log_txn(account_id, "CASH_DEPOSIT", ticker=None, quantity=None,
                     price=None, gross=amt, fees=0, net=amt, provider="—",
                     data_ts="—", manual=False, notes=notes)
    return TradeResult(True, f"Deposited ${amt:,.2f}.")


def withdraw_cash(db, account_id: int, amount: float, notes: str = "") -> TradeResult:
    amt = safe_float(amount)
    if amt is None or amt <= 0:
        return TradeResult(False, "Withdrawal must be greater than 0.")
    acct = db.paper_get_account(account_id)
    if amt > acct["current_cash"]:
        return TradeResult(False,
                           f"Cannot withdraw ${amt:,.2f}; only "
                           f"${acct['current_cash']:,.2f} available.")
    db.paper_adjust_cash(account_id, -amt)
    db.paper_log_txn(account_id, "CASH_WITHDRAWAL", ticker=None, quantity=None,
                     price=None, gross=amt, fees=0, net=-amt, provider="—",
                     data_ts="—", manual=False, notes=notes)
    return TradeResult(True, f"Withdrew ${amt:,.2f}.")


# --------------------------------------------------------------------------
# Buy / Sell
# --------------------------------------------------------------------------
def execute_buy(db, account_id: int, ticker: str, quantity: float,
                price: Optional[float], fees: float = 0.0,
                provider: str = "—", data_ts: str = "—",
                is_manual: bool = False, notes: str = "") -> TradeResult:
    qty = safe_float(quantity)
    px = safe_float(price)
    fee = safe_float(fees) or 0.0
    if qty is None or qty <= 0:
        return TradeResult(False, "Quantity must be greater than 0.")
    if px is None or px <= 0:
        return TradeResult(False, "Market data unavailable — virtual trade blocked.")

    gross = qty * px
    net = gross + fee
    acct = db.paper_get_account(account_id)
    if net > acct["current_cash"]:
        return TradeResult(False,
                           f"Insufficient cash: need ${net:,.2f}, have "
                           f"${acct['current_cash']:,.2f}.")

    pos = db.paper_get_position(account_id, ticker)
    old_qty = pos["quantity"] if pos else 0.0
    old_total = pos["total_cost"] if pos else 0.0
    new_qty = old_qty + qty
    new_total = old_total + gross + fee
    new_avg = new_total / new_qty if new_qty > 0 else 0.0

    db.paper_adjust_cash(account_id, -net)
    db.paper_upsert_position(account_id, ticker, new_qty, new_avg, new_total,
                             last_buy_price=px)
    db.paper_log_txn(account_id, "BUY", ticker=ticker, quantity=qty, price=px,
                     gross=gross, fees=fee, net=net, provider=provider,
                     data_ts=data_ts, manual=is_manual, notes=notes)
    return TradeResult(True, f"Bought {qty:g} {ticker} @ ${px:,.2f}.")


def execute_sell(db, account_id: int, ticker: str, quantity: float,
                 price: Optional[float], fees: float = 0.0,
                 provider: str = "—", data_ts: str = "—",
                 is_manual: bool = False, notes: str = "") -> TradeResult:
    qty = safe_float(quantity)
    px = safe_float(price)
    fee = safe_float(fees) or 0.0
    if qty is None or qty <= 0:
        return TradeResult(False, "Quantity must be greater than 0.")

    pos = db.paper_get_position(account_id, ticker)
    if not pos or pos["quantity"] <= 0:
        return TradeResult(False, f"No paper position in {ticker} to sell.")
    if qty > pos["quantity"]:
        return TradeResult(False,
                           f"Cannot sell {qty:g}; only {pos['quantity']:g} held.")
    if px is None or px <= 0:
        return TradeResult(False, "Market data unavailable — virtual trade blocked.")

    avg = pos["average_cost"]
    gross = qty * px
    net = gross - fee
    realized = (px - avg) * qty - fee

    remaining_qty = pos["quantity"] - qty
    # reduce total cost proportionally to shares sold
    remaining_total = avg * remaining_qty

    db.paper_adjust_cash(account_id, net)
    db.paper_upsert_position(account_id, ticker, remaining_qty, avg,
                             remaining_total,
                             realized_add=realized,
                             last_buy_price=pos.get("last_buy_price"))
    db.paper_log_txn(account_id, "SELL", ticker=ticker, quantity=qty, price=px,
                     gross=gross, fees=fee, net=net, provider=provider,
                     data_ts=data_ts, manual=is_manual, notes=notes)
    return TradeResult(True,
                       f"Sold {qty:g} {ticker} @ ${px:,.2f}. "
                       f"Realized P/L ${realized:,.2f}.", realized_pl=realized)


# --------------------------------------------------------------------------
# Snapshots for tables (Phase 8)
# --------------------------------------------------------------------------
def position_snapshot(pos: Optional[dict], latest_price: Optional[float]) -> dict:
    """If-sold-now snapshot for a single paper position. Never returns NaN."""
    out = {"has_position": False, "quantity": 0.0, "avg_cost": None,
           "last_buy_price": None, "latest_price": None,
           "unrealized_pl": None, "unrealized_pl_pct": None,
           "status_badge": "⚪ No paper position", "error": None}
    if not pos or pos.get("quantity", 0) <= 0:
        return out
    out["has_position"] = True
    out["quantity"] = pos["quantity"]
    out["avg_cost"] = pos.get("average_cost")
    out["last_buy_price"] = pos.get("last_buy_price")
    px = safe_float(latest_price)
    avg = safe_float(pos.get("average_cost"))
    if px is None:
        out["status_badge"] = "⚪ Data unavailable"
        return out
    out["latest_price"] = px
    if avg is None or avg <= 0:
        out["status_badge"] = "⚪ Cost unavailable"
        return out
    out["unrealized_pl"] = (px - avg) * pos["quantity"]
    out["unrealized_pl_pct"] = (px - avg) / avg * 100
    out["status_badge"] = ("🟢 In profit" if out["unrealized_pl"] > 0
                           else "🔴 In loss" if out["unrealized_pl"] < 0
                           else "⚪ Flat")
    return out
