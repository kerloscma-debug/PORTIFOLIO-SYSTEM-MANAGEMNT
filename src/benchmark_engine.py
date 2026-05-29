"""
benchmark_engine.py  (Phase 1)
------------------------------
Benchmark Intelligence Engine — the honest core of the platform.

It answers ONE question without fabricating anything:
  "Given a benchmark's expected return and the alpha you require on top,
   is your portfolio target realistic, stretched, or unrealistic?"

Core formula (from the prompt):
    required_portfolio_return = benchmark_expected_return + required_alpha

Nothing here predicts the future. The benchmark expected return is an
INPUT the user supplies (e.g. from published institutional outlooks); the
engine does not invent it. If the user doesn't supply one, we return
"unknown" and refuse to classify — never guess.

Classification thresholds (documented, configurable):
    target <= benchmark + 5pp   -> realistic
    target <= benchmark + 15pp  -> stretched
    else                        -> unrealistic
These are transparent rules of thumb, NOT predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .utils import safe_float


@dataclass
class BenchmarkAssessment:
    benchmark: str
    benchmark_expected_return: Optional[float]   # % over horizon (user input)
    required_alpha: Optional[float]               # % the user wants on top
    required_portfolio_return: Optional[float]    # computed
    target_return: Optional[float]                # the user's actual goal
    classification: str                           # realistic/stretched/unrealistic/unknown
    note: str


REALISTIC_MAX_ALPHA = 5.0    # within +5pp of benchmark
STRETCHED_MAX_ALPHA = 15.0   # within +15pp


def assess_target(benchmark: str,
                  benchmark_expected_return,
                  required_alpha,
                  target_return) -> BenchmarkAssessment:
    """
    Classify a portfolio target. All numbers are percentages over the
    same horizon. Any missing critical input -> 'unknown' (never guessed).
    """
    bench = safe_float(benchmark_expected_return)
    alpha = safe_float(required_alpha)
    target = safe_float(target_return)

    required = None
    if bench is not None and alpha is not None:
        required = bench + alpha

    # If we don't know the benchmark expectation, we cannot classify.
    if bench is None or target is None:
        return BenchmarkAssessment(
            benchmark=benchmark, benchmark_expected_return=bench,
            required_alpha=alpha, required_portfolio_return=required,
            target_return=target, classification="unknown",
            note="Benchmark expected return or target missing — cannot "
                 "classify. Supply a benchmark outlook (e.g. from a published "
                 "institutional forecast) to assess.")

    excess = target - bench
    if excess <= REALISTIC_MAX_ALPHA:
        cls = "realistic"
        note = (f"Target is within +{REALISTIC_MAX_ALPHA:.0f}pp of the "
                f"benchmark — in line with normal expectations.")
    elif excess <= STRETCHED_MAX_ALPHA:
        cls = "stretched"
        note = (f"Target requires +{excess:.0f}pp over the benchmark — "
                f"achievable but demanding; depends on real outperformance.")
    else:
        cls = "unrealistic"
        note = (f"Target requires +{excess:.0f}pp over the benchmark — "
                f"far above typical outcomes; high risk of falling short.")

    return BenchmarkAssessment(
        benchmark=benchmark, benchmark_expected_return=bench,
        required_alpha=alpha, required_portfolio_return=required,
        target_return=target, classification=cls, note=note)
