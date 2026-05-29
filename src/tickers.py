"""
tickers.py
----------
Robust ticker-input parsing, shared by every page that accepts user input.

Rules (per spec Phase 4):
  - accept comma / space / newline separated
  - uppercase, strip
  - dedupe preserving order
  - allow BRK-B and BRK.B style symbols
  - reject obviously invalid tokens
  - cap at 25 tickers to prevent API abuse
"""
from __future__ import annotations
import re

MAX_TICKERS = 25
# Valid: 1-6 letters, optional . or - plus 1-3 alphanumerics (BRK.B, BRK-B, RDS-A)
_VALID = re.compile(r"^[A-Z]{1,6}([.\-][A-Z0-9]{1,3})?$")


def parse_tickers(input_text: str) -> list[str]:
    """Return a clean, de-duplicated, capped list of valid-looking symbols."""
    if not input_text:
        return []
    # split on comma, whitespace, or newline
    raw = re.split(r"[,\s\n]+", input_text.strip().upper())
    seen, out = set(), []
    for tok in raw:
        tok = tok.strip()
        if not tok or tok in seen:
            continue
        if _VALID.match(tok):
            seen.add(tok)
            out.append(tok)
        if len(out) >= MAX_TICKERS:
            break
    return out


def classify_tokens(input_text: str) -> dict:
    """Like parse_tickers but also reports what was rejected (for UI feedback)."""
    if not input_text:
        return {"valid": [], "invalid": []}
    raw = re.split(r"[,\s\n]+", input_text.strip().upper())
    seen, valid, invalid = set(), [], []
    for tok in raw:
        tok = tok.strip()
        if not tok or tok in seen:
            continue
        seen.add(tok)
        if _VALID.match(tok) and len(valid) < MAX_TICKERS:
            valid.append(tok)
        else:
            invalid.append(tok)
    return {"valid": valid, "invalid": invalid}
