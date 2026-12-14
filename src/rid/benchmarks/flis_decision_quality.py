"""Decision-quality diagnostics for approximate FLIS candidate selection.

Metrics compare estimates with an exact reference on the same candidate set.
They do not establish transfer or causal validity.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from typing import Hashable, Mapping


@dataclass(frozen=True)
class FLISDecisionQuality:
    """Numerical, ranking, selection, and optional interval diagnostics."""

    candidate_count: int
    mean_absolute_error: float
    max_absolute_error: float
    mean_relative_error: float
    max_relative_error: float
    spearman_rank_correlation: float | None
    exact_top_candidate: Hashable
    estimated_top_candidate: Hashable
    top_candidate_agreement: bool
    selection_regret: float
    interval_coverage: float | None = None
    useful_coverage: float | None = None
    mean_interval_width: float | None = None
    exact_evaluations: int | None = None
    estimated_evaluations: int | None = None
    estimated_to_exact_call_ratio: float | None = None


def _finite_number(value, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite real number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not isfinite(number):
        raise ValueError(f"{label} must be a finite real number")
    return number


def _normalize_scores(
    scores: Mapping[Hashable, float], label: str
) -> dict[Hashable, float]:
    if not isinstance(scores, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if not scores:
        raise ValueError(f"{label} must contain at least one candidate")
    return {
        candidate: _finite_number(value, f"{label} score")
        for candidate, value in scores.items()
    }


def _average_ranks(values: list[float]) -> list[float]:
    """Return one-based average ranks, assigning equal values their midrank."""
    ranked = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][1] == ranked[start][1]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            original_index = ranked[position][0]
            ranks[original_index] = average_rank
        start = end
    return ranks


def _pearson_correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean = fsum(left) / len(left)
    right_mean = fsum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    left_ss = fsum(value * value for value in left_centered)
    right_ss = fsum(value * value for value in right_centered)
    if left_ss == 0.0 or right_ss == 0.0:
        return None
    covariance = fsum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    )
    correlation = covariance / sqrt(left_ss * right_ss)
    return max(-1.0, min(1.0, correlation))


def _first_max_candidate(
    candidates: tuple[Hashable, ...], scores: Mapping[Hashable, float]
) -> Hashable:
    """Select the first maximum in the reference mapping's stable key order."""
    best = candidates[0]
    for candidate in candidates[1:]:
        if scores[candidate] > scores[best]:
            best = candidate
    return best


def _normalize_intervals(
    intervals: Mapping[Hashable, tuple[float, float]],
    candidates: tuple[Hashable, ...],
) -> dict[Hashable, tuple[float, float]]:
    if not isinstance(intervals, Mapping):
        raise ValueError("intervals must be a mapping")
    if set(intervals) != set(candidates):
        raise ValueError("intervals must contain exactly the scored candidates")
    normalized = {}
    for candidate in candidates:
        try:
            lower_raw, upper_raw = intervals[candidate]
        except (TypeError, ValueError) as exc:
            raise ValueError("each interval must contain exactly (lower, upper)") from exc
        lower = _finite_number(lower_raw, "interval lower endpoint")
        upper = _finite_number(upper_raw, "interval upper endpoint")
        if lower > upper:
            raise ValueError("interval lower endpoint must not exceed upper endpoint")
        width = upper - lower
        if not isfinite(width):
            raise ValueError("interval width must be finite")
        normalized[candidate] = (lower, upper)
    return normalized


def audit_flis_decision_quality(
    exact_scores: Mapping[Hashable, float],
    estimated_scores: Mapping[Hashable, float],
    *,
    intervals: Mapping[Hashable, tuple[float, float]] | None = None,
    max_useful_interval_width: float | None = None,
    exact_evaluations: int | None = None,
    estimated_evaluations: int | None = None,
    relative_error_floor: float = 1e-12,
) -> FLISDecisionQuality:
    """Compare estimated candidate scores with exact scores (higher is better).

    Candidate identity and insertion order come from exact_scores.
    Ties in top-candidate selection are resolved by the first candidate in
    that order. Spearman correlation uses average ranks for tied scores and is
    None if either score vector is constant or there are fewer than two
    candidates.

    If intervals are supplied, they must cover exactly the scored candidates.
    interval_coverage is the fraction of exact scores inside their intervals.
    useful_coverage counts only covered candidates whose interval width is no
    greater than the caller-declared useful-width threshold. This threshold
    is a study design choice and should be fixed before confirmatory results.

    Evaluation counts are optional, but must be supplied together. The ratio
    is estimated_calls / exact_calls; values below one indicate fewer calls
    for the estimate on the caller's stated accounting basis.
    """
    exact = _normalize_scores(exact_scores, "exact_scores")
    estimated = _normalize_scores(estimated_scores, "estimated_scores")
    candidates = tuple(exact)
    if set(estimated) != set(exact):
        raise ValueError("exact and estimated scores must contain identical candidates")

    floor = _finite_number(relative_error_floor, "relative_error_floor")
    if floor <= 0.0:
        raise ValueError("relative_error_floor must be positive")

    absolute_errors = [
        abs(exact[candidate] - estimated[candidate]) for candidate in candidates
    ]
    if any(not isfinite(value) for value in absolute_errors):
        raise ValueError("absolute error exceeds finite numeric range")
    relative_errors = [
        error / max(abs(exact[candidate]), floor)
        for candidate, error in zip(candidates, absolute_errors)
    ]
    if any(not isfinite(value) for value in relative_errors):
        raise ValueError("relative error exceeds finite numeric range")

    exact_ranks = _average_ranks([exact[candidate] for candidate in candidates])
    estimated_ranks = _average_ranks(
        [estimated[candidate] for candidate in candidates]
    )
    rank_correlation = _pearson_correlation(exact_ranks, estimated_ranks)

    exact_top = _first_max_candidate(candidates, exact)
    estimated_top = _first_max_candidate(candidates, estimated)
    regret = exact[exact_top] - exact[estimated_top]
    if not isfinite(regret):
        raise ValueError("selection regret exceeds finite numeric range")

    interval_coverage = None
    useful_coverage = None
    mean_interval_width = None
    if intervals is not None:
        if max_useful_interval_width is None:
            raise ValueError(
                "max_useful_interval_width is required when intervals are supplied"
            )
        useful_width = _finite_number(
            max_useful_interval_width, "max_useful_interval_width"
        )
        if useful_width < 0.0:
            raise ValueError("max_useful_interval_width must be non-negative")
        normalized_intervals = _normalize_intervals(intervals, candidates)
        widths = []
        covered = []
        useful_covered = []
        for candidate in candidates:
            lower, upper = normalized_intervals[candidate]
            width = upper - lower
            inside = lower <= exact[candidate] <= upper
            widths.append(width)
            covered.append(inside)
            useful_covered.append(inside and width <= useful_width)
        interval_coverage = sum(covered) / len(candidates)
        useful_coverage = sum(useful_covered) / len(candidates)
        try:
            mean_interval_width = fsum(widths) / len(widths)
        except OverflowError as exc:
            raise ValueError("mean interval width exceeds finite numeric range") from exc
        if not isfinite(mean_interval_width):
            raise ValueError("mean interval width exceeds finite numeric range")

    if (exact_evaluations is None) != (estimated_evaluations is None):
        raise ValueError("exact_evaluations and estimated_evaluations must be supplied together")
    call_ratio = None
    if exact_evaluations is not None:
        for value, label in (
            (exact_evaluations, "exact_evaluations"),
            (estimated_evaluations, "estimated_evaluations"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        try:
            call_ratio = estimated_evaluations / exact_evaluations
        except OverflowError as exc:
            raise ValueError("evaluation call ratio exceeds finite numeric range") from exc
        if not isfinite(call_ratio):
            raise ValueError("evaluation call ratio exceeds finite numeric range")

    try:
        mean_absolute_error = fsum(absolute_errors) / len(absolute_errors)
        mean_relative_error = fsum(relative_errors) / len(relative_errors)
    except OverflowError as exc:
        raise ValueError("mean error exceeds finite numeric range") from exc

    return FLISDecisionQuality(
        candidate_count=len(candidates),
        mean_absolute_error=mean_absolute_error,
        max_absolute_error=max(absolute_errors),
        mean_relative_error=mean_relative_error,
        max_relative_error=max(relative_errors),
        spearman_rank_correlation=rank_correlation,
        exact_top_candidate=exact_top,
        estimated_top_candidate=estimated_top,
        top_candidate_agreement=exact_top == estimated_top,
        selection_regret=max(0.0, regret),
        interval_coverage=interval_coverage,
        useful_coverage=useful_coverage,
        mean_interval_width=mean_interval_width,
        exact_evaluations=exact_evaluations,
        estimated_evaluations=estimated_evaluations,
        estimated_to_exact_call_ratio=call_ratio,
    )


__all__ = ["FLISDecisionQuality", "audit_flis_decision_quality"]
