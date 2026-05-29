"""
alerts.py  (OPTIONAL — Phase 7)
-------------------------------
Sends Telegram messages and decides WHEN to send them.

Design rules (consistent with the rest of the system):
  - Fully optional. If TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set,
    every function here turns into a safe no-op. The core app never depends
    on this module.
  - No invented data. Alerts only ever report decisions the decision engine
    actually produced.
  - "Change detection": we remember the last decision label we alerted for
    each ticker (in the database) and only notify when it CHANGES. So you
    get pinged when NVDA goes HOLD -> EXIT, not the same message every day.

Setup (one time):
  1. In Telegram, talk to @BotFather -> /newbot -> get the bot TOKEN.
  2. Start a chat with your new bot (send it any message).
  3. Get your CHAT_ID: open
     https://api.telegram.org/bot<TOKEN>/getUpdates  in a browser after
     messaging the bot, and read "chat":{"id": ...}.
  4. Set env vars TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (locally in .env,
     on Railway in the service Variables tab).
"""

from __future__ import annotations

import os
from typing import Optional

import urllib.parse
import urllib.request

from .decision_engine import Decision

# Decisions that are "important enough" to alert on by default.
# Edit this set to taste (e.g. add "WATCH").
ALERT_ON_LABELS = {"ACCUMULATE", "REDUCE", "EXIT"}

# If True, also alert whenever the label CHANGES, even to/from HOLD/WATCH.
ALERT_ON_ANY_CHANGE = True


def _config() -> tuple[Optional[str], Optional[str]]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or None
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or None
    return token, chat_id


def is_configured() -> bool:
    token, chat_id = _config()
    return bool(token and chat_id)


def send_message(text: str) -> bool:
    """
    Send one Telegram message. Returns True on success, False otherwise.
    No-op (returns False) if Telegram isn't configured — never raises.
    """
    token, chat_id = _config()
    if not token or not chat_id:
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": "true",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=data)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status == 200
    except Exception:
        # Alerting must never crash the analysis.
        return False


def _format(d: Decision, previous: Optional[str]) -> str:
    arrow = f"{previous} → {d.label}" if previous else d.label
    price = f"${d.price_used:,.2f}" if d.price_used is not None else "—"
    return (
        f"<b>{d.ticker}</b>  [{arrow}]\n"
        f"Price: {price}  ({d.source}, {d.data_timestamp[:10]})\n"
        f"Momentum: {d.momentum_score}  Risk: {d.risk_score}\n"
        f"{d.reason}"
    )


def process_decisions(decisions: list[Decision], db_module) -> list[str]:
    """
    Given fresh decisions, compare each against the last alerted label
    (stored in db) and send Telegram messages only for meaningful changes.

    db_module is passed in (the project's `database` module) so this file
    has no hard import cycle. It must expose:
        get_last_alert_label(ticker) -> Optional[str]
        set_last_alert_label(ticker, label) -> None

    Returns a list of human-readable strings describing what was sent
    (useful to show in the dashboard).
    """
    sent: list[str] = []
    if not is_configured():
        return sent

    for d in decisions:
        if d.blocked:
            continue  # never alert on blocked/guessed data
        previous = db_module.get_last_alert_label(d.ticker)

        changed = (previous is not None and previous != d.label)
        is_important = d.label in ALERT_ON_LABELS

        should_send = False
        if previous is None and is_important:
            should_send = True            # first time we see an important label
        elif changed and (is_important or ALERT_ON_ANY_CHANGE):
            should_send = True            # label changed meaningfully

        if should_send:
            if send_message(_format(d, previous)):
                sent.append(f"{d.ticker}: {previous or '—'} → {d.label}")

        # Always record the latest label so next run compares correctly.
        db_module.set_last_alert_label(d.ticker, d.label)

    return sent
