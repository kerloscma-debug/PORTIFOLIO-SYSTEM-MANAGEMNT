"""
manager_orchestrator.py
-----------------------
The Investment Manager's "brain". Takes a simple mandate from the user
and orchestrates the whole pipeline: discovery -> filter -> research ->
rank -> allocate -> brief. Rule-based, no AI, no fabricated confidence.

Public entry point:  build_plan(mandate, progress_cb) -> Plan
The progress_cb(step, message) callback lets the UI stream a live feed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd

from .data_fetcher import fetch_ticker
from .providers import router
from .signal_engine import compute_signals
from .risk_engine import score_risk
from .decision_engine import decide
from .benchmark_engine import assess_target
from .utils import safe_float


# Smart defaults so the user never has to touch advanced fields.
# NOTE: We deliberately do NOT include expected returns here. Benchmark
# expected returns must come from the BenchmarkScenario engine (real
# historical distribution), never from a hardcoded number.
RISK_DEFAULTS = {
    "Conservative": {"benchmark": "SPY",
                     "vol_cap": 25.0, "drawdown_cap": 15.0, "position_cap": 15.0,
                     "min_positions": 8, "cash_reserve": 20.0},
    "Balanced":     {"benchmark": "SPY",
                     "vol_cap": 35.0, "drawdown_cap": 25.0, "position_cap": 20.0,
                     "min_positions": 6, "cash_reserve": 10.0},
    "Aggressive":   {"benchmark": "QQQ",
                     "vol_cap": 55.0, "drawdown_cap": 40.0, "position_cap": 25.0,
                     "min_positions": 5, "cash_reserve": 5.0},
}

HORIZON_DAYS = {"3M": 63, "6M": 126, "12M": 252, "2Y": 504}

# Seed candidates by focus — these are *starting points* for the filter,
# not a fixed basket. The Manager validates each via provider; anything that
# fails validation is dropped, and any user-excluded ones are removed.
FOCUS_SEEDS = {
    "AI/Tech":     ["NVDA","AMD","AVGO","MU","SMH","SOXX","QQQ","XLK","VGT",
                    "AAPL","MSFT","GOOGL","META","MRVL","TSM","ASML","ARM",
                    "PLTR","ANET","CRWD"],
    "Diversified": ["SPY","QQQ","DIA","IWM","VTI","VOO","VEA","VWO","BND","GLD",
                    "XLK","XLF","XLV","XLE","XLI"],
    "Defensive":   ["XLP","XLU","XLV","VYM","SCHD","BND","TLT","IEF","GLD",
                    "PG","KO","JNJ","WMT","MCD","COST","PEP"],
    "Income":      ["SCHD","VYM","HDV","JEPI","JEPQ","BND","AGG","TLT","O",
                    "MO","KO","VZ","T","XOM","CVX"],
    "Custom":      [],  # filled from user input
}

ASSET_PREF_BIAS = {
    "ETFs only":          {"stock_weight": 0.0, "etf_weight": 1.0},
    "Stocks only":        {"stock_weight": 1.0, "etf_weight": 0.0},
    "Stocks + ETFs":      {"stock_weight": 0.5, "etf_weight": 0.5},
    "Manager's pick":     None,   # decided from risk profile
}


@dataclass
class Mandate:
    starting_cash: float
    horizon: str
    risk_profile: str
    asset_pref: str
    focus: str
    custom_tickers: list = field(default_factory=list)
    excluded: list = field(default_factory=list)
    # User-controlled. None = unset (no hidden default).
    required_alpha: Optional[float] = None       # % over benchmark base, horizon
    target_return: Optional[float] = None       # % over horizon (overrides alpha)
    position_cap: Optional[float] = None
    cash_reserve: Optional[float] = None


@dataclass
class Plan:
    mandate: Mandate
    benchmark: str
    benchmark_expected_return: Optional[float]   # base case % over horizon (None if insufficient data)
    target_return: Optional[float]                # % over horizon (None if insufficient data)
    realism: dict
    allocation: pd.DataFrame
    rejected: pd.DataFrame
    watch: pd.DataFrame
    blocked: pd.DataFrame
    progress_log: list
    generated_at: str
    scenario: object = None                       # BenchmarkScenario reference


def _resolve_asset_bias(mandate: Mandate) -> dict:
    if mandate.asset_pref == "Manager's pick":
        # Conservative -> ETFs heavy; Aggressive -> Stocks heavy
        return {"Conservative": {"stock_weight": 0.3, "etf_weight": 0.7},
                "Balanced":     {"stock_weight": 0.5, "etf_weight": 0.5},
                "Aggressive":   {"stock_weight": 0.7, "etf_weight": 0.3}}.get(
                    mandate.risk_profile,
                    {"stock_weight": 0.5, "etf_weight": 0.5})
    return ASSET_PREF_BIAS.get(mandate.asset_pref,
                                {"stock_weight": 0.5, "etf_weight": 0.5})


def _scale_return_to_horizon(annual_pct: float, horizon: str) -> float:
    """Convert an annual % to the horizon's %. Uses simple proportional
    scaling — transparent and good enough for a realism check."""
    days = HORIZON_DAYS.get(horizon, 252)
    return annual_pct * (days / 252.0)


def build_plan(mandate: Mandate,
               progress_cb: Optional[Callable[[str, str], None]] = None,
               scenario=None) -> Plan:
    """
    Orchestrator. Calls each subsystem in sequence and streams progress
    to the UI via progress_cb(step, message).

    `scenario` is a BenchmarkScenario object built by the Mr. Alpha workflow.
    When None (legacy callers), the orchestrator builds one internally so
    nothing crashes — but the recommended path is to pass it in from
    Mr. Alpha so the user sees the scenario card BEFORE allocation.
    """
    def log(step: str, msg: str):
        if progress_cb:
            progress_cb(step, msg)

    # --- step 1: defaults from risk profile ---
    defaults = RISK_DEFAULTS[mandate.risk_profile]
    benchmark = defaults["benchmark"]
    position_cap = mandate.position_cap or defaults["position_cap"]
    cash_reserve = mandate.cash_reserve or defaults["cash_reserve"]

    # --- step 2: benchmark scenario (REAL historical distribution) ---
    if scenario is None:
        from .benchmark_scenario import build_scenario
        scenario = build_scenario(benchmark, mandate.horizon)
    if scenario.confidence == "insufficient_data":
        log("scenario", f"⚠️ Benchmark scenario for {benchmark}/{mandate.horizon}: "
                        f"insufficient data — {', '.join(scenario.missing_data) or 'unknown reason'}")
    else:
        log("scenario", f"Benchmark scenario: {benchmark}/{mandate.horizon} · "
                        f"bear {scenario.bear_case_return_pct}% · "
                        f"base {scenario.base_case_return_pct}% · "
                        f"bull {scenario.bull_case_return_pct}% "
                        f"(confidence: {scenario.confidence}, "
                        f"{scenario.sample_size} windows)")

    # Planning target = base case + required_alpha. NO hidden default.
    bench_horizon = scenario.base_case_return_pct
    if mandate.target_return is not None:
        target_return = mandate.target_return
        required_alpha = (target_return - bench_horizon) if bench_horizon is not None else None
    elif getattr(mandate, "required_alpha", None) is not None:
        required_alpha = mandate.required_alpha
        target_return = (bench_horizon + required_alpha) if bench_horizon is not None else None
    else:
        # No alpha and no target supplied → target is None (surfaced in UI).
        required_alpha = None
        target_return = None

    # --- step 3: realism check via the new scenario-based classifier ---
    from .benchmark_scenario import classify_target
    realism_cls = classify_target(target_return, scenario)
    realism = type("R", (), {
        "__dict__": {
            "benchmark": benchmark,
            "benchmark_expected_return": bench_horizon,
            "required_alpha": required_alpha,
            "required_portfolio_return": target_return,
            "target_return": target_return,
            "classification": realism_cls["classification"],
            "note": realism_cls["note"],
        }
    })()
    log("realism",
        f"Profile: {mandate.risk_profile} · Horizon: {mandate.horizon} · "
        f"Benchmark {benchmark} base case {bench_horizon if bench_horizon is None else f'{bench_horizon:.1f}%'} · "
        f"Target {target_return if target_return is None else f'{target_return:.1f}%'} — "
        f"{realism_cls['classification'].upper()}")

    # --- step 4: provider check ---
    log("provider",
        f"Provider check: Finnhub {'on' if router.finnhub_available() else 'off'} · "
        f"yfinance fallback ready")

    # --- step 5: candidate pool ---
    if mandate.focus == "Custom" and mandate.custom_tickers:
        seed = mandate.custom_tickers
    else:
        seed = FOCUS_SEEDS.get(mandate.focus, FOCUS_SEEDS["Diversified"])
    excluded_set = {t.upper() for t in mandate.excluded}
    seed = [s for s in seed if s.upper() not in excluded_set]
    log("discovery", f"Candidate pool: {len(seed)} symbols "
                     f"(focus: {mandate.focus})")

    # --- step 5: validate + fetch + research each ---
    rows = []
    bench_spy = router.get_history("SPY")
    bench_qqq = router.get_history("QQQ")
    spy_close = bench_spy.history["Close"] if bench_spy.ok else None
    qqq_close = bench_qqq.history["Close"] if bench_qqq.ok else None

    for i, sym in enumerate(seed, 1):
        log("research", f"Analyzing {i}/{len(seed)}: {sym}")
        pdat = fetch_ticker(sym, period="2y")
        if not pdat.ok:
            rows.append({"symbol": sym, "ok": False,
                         "reason": pdat.reason or "no data",
                         "asset_type": None})
            continue
        sig = compute_signals(pdat, spy=spy_close, qqq=qqq_close)
        risk = score_risk(sig)
        d = decide(pdat, sig, risk)
        rows.append({
            "symbol": sym, "ok": True, "decision": d.label,
            "reason": d.reason,
            "asset_type": pdat.quote_type or "EQUITY",
            "price": pdat.last_price,
            "momentum": sig.momentum_score if sig.ok else None,
            "trend": sig.trend_status if sig.ok else None,
            "rs_spy": sig.rs_vs_spy if sig.ok else None,
            "volatility": sig.volatility_annual if sig.ok else None,
            "drawdown": sig.max_drawdown if sig.ok else None,
            "risk_score": risk.risk_score if risk.ok else None,
            "ret_3m": sig.ret_3m if sig.ok else None,
            "ret_6m": sig.ret_6m if sig.ok else None,
            "ret_12m": sig.ret_12m if sig.ok else None,
        })
    universe = pd.DataFrame(rows)
    log("research", f"Research complete: {len(universe)} symbols analyzed")

    # --- step 6: split by outcome ---
    blocked = universe[~universe["ok"]].copy()
    good = universe[universe["ok"]].copy()

    # Apply risk-profile filters
    vol_cap = defaults["vol_cap"]
    dd_cap = defaults["drawdown_cap"]
    if "volatility" in good.columns:
        too_volatile = good[(good["volatility"].notna()) &
                            (good["volatility"] > vol_cap)]
        if not too_volatile.empty:
            too_volatile = too_volatile.assign(
                rejection=f"Volatility > {vol_cap:.0f}% cap for "
                          f"{mandate.risk_profile} profile")
        good = good[~good["symbol"].isin(too_volatile["symbol"])]
    else:
        too_volatile = pd.DataFrame()

    # Apply asset preference filter
    bias = _resolve_asset_bias(mandate)
    if bias["stock_weight"] == 0.0:    # ETFs only
        good = good[good["asset_type"].astype(str).str.upper() == "ETF"]
    elif bias["etf_weight"] == 0.0:    # Stocks only
        good = good[good["asset_type"].astype(str).str.upper() != "ETF"]

    log("filter", f"After risk + asset filters: {len(good)} eligible "
                  f"(rejected {len(too_volatile)} for volatility)")

    # --- step 7: split into CORE / SATELLITE / WATCH / AVOID ---
    def classify(r):
        if r["decision"] == "ACCUMULATE":
            # core if low/moderate risk, satellite if higher
            if r.get("risk_score") is not None and r["risk_score"] >= 60:
                return "Satellite"
            return "Core"
        if r["decision"] == "HOLD":
            return "Core"
        if r["decision"] == "WATCH":
            return "Watch"
        return "Avoid"   # REDUCE / EXIT

    good["role"] = good.apply(classify, axis=1)

    # --- step 8: allocate ---
    picks = good[good["role"].isin(["Core", "Satellite"])].copy()
    fallback_used = False
    if picks.empty:
        # No clear ACCUMULATE/HOLD picks — fall back to strongest WATCH names.
        # Honest labeling: mark them "Satellite (fallback)" so the brief shows
        # the user that no high-conviction picks existed under their mandate.
        watch_now = good[good["role"] == "Watch"].copy()
        if not watch_now.empty:
            watch_now["role"] = "Satellite (fallback)"
            picks = watch_now
            fallback_used = True
    # rank by momentum desc, then by lower risk
    if not picks.empty:
        picks = picks.sort_values(
            by=["role", "momentum", "risk_score"],
            ascending=[True, False, True],
            na_position="last")

    # honor min positions if possible; cap each at position_cap
    invested_pct = max(0.0, 100.0 - cash_reserve)
    n_picks = min(len(picks), max(defaults["min_positions"], 5))
    picks = picks.head(n_picks)
    if not picks.empty:
        # weight by inverse rank (top gets more, all capped)
        ranks = list(range(1, len(picks) + 1))
        raw = [1.0 / r for r in ranks]
        total = sum(raw)
        weights = [(w / total) * invested_pct for w in raw]
        weights = [min(w, position_cap) for w in weights]
        # re-normalize to invested_pct
        s = sum(weights)
        if s > 0:
            weights = [w * invested_pct / s for w in weights]
        picks = picks.assign(
            allocation_pct=weights,
            dollar_amount=[mandate.starting_cash * (w/100) for w in weights])
        effective_cash = cash_reserve
        cash_reason = f"{cash_reserve:.0f}% reserve per {mandate.risk_profile} profile"
    else:
        # No picks at all — be honest: 100% cash, explain why.
        effective_cash = 100.0
        cash_reason = ("No candidates passed the filters under your mandate — "
                       "remaining 100% in cash. Consider widening focus, "
                       "loosening risk caps, or revisiting after market conditions shift.")

    # Cash row
    cash_row = pd.DataFrame([{
        "symbol": "CASH", "role": "Reserve",
        "asset_type": "Cash",
        "allocation_pct": effective_cash,
        "dollar_amount": mandate.starting_cash * (effective_cash/100),
        "reason": cash_reason,
    }])
    allocation = pd.concat([picks, cash_row], ignore_index=True)

    watch = good[good["role"] == "Watch"].copy() if not fallback_used else pd.DataFrame()
    rejected_picks = good[good["role"] == "Avoid"].copy()
    rejected = pd.concat([rejected_picks, too_volatile], ignore_index=True)

    if fallback_used:
        log("allocate", "No high-conviction (ACCUMULATE/HOLD) picks emerged "
                        "under your mandate — promoted strongest WATCH candidates "
                        "as 'Satellite (fallback)'. Treat with extra caution.")
    log("allocate", f"Allocation built: {len(picks)} positions + "
                    f"{cash_reserve:.0f}% cash · {len(watch)} on watch · "
                    f"{len(rejected)} rejected · {len(blocked)} blocked")

    return Plan(
        mandate=mandate, benchmark=benchmark,
        benchmark_expected_return=bench_horizon,
        target_return=target_return, realism=realism.__dict__,
        allocation=allocation, rejected=rejected, watch=watch, blocked=blocked,
        progress_log=[],
        generated_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        scenario=scenario)
