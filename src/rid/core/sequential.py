"""Sequential fresh-validation confidence bounds for RID.

The caller must freeze each candidate before drawing that round's validation
samples and supply fresh independent sampling units at every round. This
module computes the mathematical bounds; it cannot verify data freshness,
independence, target-population validity, or cluster construction.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def _validated_samples(
    values: Sequence[float],
    bounds: tuple[float, float],
    name: str,
) -> tuple[tuple[float, ...], tuple[float, float]]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence, not text")
    try:
        samples = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric observations") from exc
    if not samples or any(not math.isfinite(value) for value in samples):
        raise ValueError(f"{name} must contain at least one finite observation")
    try:
        if len(bounds) != 2:
            raise ValueError
        if isinstance(bounds[0], bool) or isinstance(bounds[1], bool):
            raise ValueError
        lower, upper = float(bounds[0]), float(bounds[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{name}_bounds must be a finite ordered pair") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name}_bounds must be a finite ordered pair")
    if any(value < lower or value > upper for value in samples):
        raise ValueError(f"{name} contains an observation outside {name}_bounds")
    return samples, (lower, upper)


def sequential_hoeffding_bounds(
    future_gain_samples: Sequence[float],
    old_task_damage_samples: Sequence[float],
    *,
    round_index: int,
    familywise_alpha: float = 0.05,
    future_gain_bounds: tuple[float, float] = (-1.0, 1.0),
    old_task_damage_bounds: tuple[float, float] = (-1.0, 1.0),
) -> dict[str, float | int | str]:
    """Return time-uniform alpha-spending Hoeffding bounds for one RID round.

    A total failure probability is allocated across all positive integer
    rounds by delta_t = 6 alpha / (pi^2 t^2), then split equally between the
    future-gain lower bound and retention-damage upper bound. Future and
    retention samples may have different counts and ranges.

    Required caller assumptions:
    - the candidate and evaluation protocol are frozen before validation;
    - samples are fresh independent units conditional on pre-round history;
    - the declared ranges are valid for the target round distributions;
    - cluster-dependent observations are pre-aggregated to independent
      cluster-level units before being passed here.

    The function validates observed values against supplied ranges, but cannot
    establish these scientific assumptions or guarantee that a holdout is fresh.
    """
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
        raise ValueError("round_index must be a positive integer")
    if isinstance(familywise_alpha, bool):
        raise ValueError("familywise_alpha must be between zero and one")
    try:
        alpha = float(familywise_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("familywise_alpha must be between zero and one") from exc
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("familywise_alpha must be between zero and one")

    gains, gain_range = _validated_samples(
        future_gain_samples, future_gain_bounds, "future_gain"
    )
    damages, damage_range = _validated_samples(
        old_task_damage_samples, old_task_damage_bounds, "old_task_damage"
    )

    try:
        round_alpha = 6.0 * alpha / (math.pi**2 * round_index**2)
    except OverflowError as exc:
        raise ValueError("sequential alpha allocation is not representable for this round") from exc
    per_claim_alpha = round_alpha / 2.0
    if not math.isfinite(per_claim_alpha) or per_claim_alpha <= 0.0:
        raise ValueError("sequential alpha allocation underflowed; refusing an uncertifiable round")

    def radius(sample_count: int, bounds: tuple[float, float]) -> float:
        width = bounds[1] - bounds[0]
        return width * math.sqrt(
            -math.log(per_claim_alpha) / (2.0 * sample_count)
        )

    gain_mean = math.fsum(gains) / len(gains)
    damage_mean = math.fsum(damages) / len(damages)
    gain_radius = radius(len(gains), gain_range)
    damage_radius = radius(len(damages), damage_range)

    return {
        "round_index": round_index,
        "familywise_alpha": alpha,
        "round_alpha": round_alpha,
        "per_claim_alpha": per_claim_alpha,
        "future_gain_mean": gain_mean,
        "future_gain_lcb": gain_mean - gain_radius,
        "future_gain_radius": gain_radius,
        "future_gain_observations": len(gains),
        "old_task_damage_mean": damage_mean,
        "old_task_damage_ucb": damage_mean + damage_radius,
        "old_task_damage_radius": damage_radius,
        "old_task_damage_observations": len(damages),
        "confidence_method": "sequential_hoeffding_alpha_spending",
        "coverage_statement": (
            "At least 1-familywise_alpha simultaneous coverage over all rounds "
            "under the documented fresh-independent-sampling assumptions."
        ),
    }


def sequential_empirical_bernstein_bounds(
    future_gain_samples: Sequence[float],
    old_task_damage_samples: Sequence[float],
    *,
    round_index: int,
    familywise_alpha: float = 0.05,
    future_gain_bounds: tuple[float, float] = (-1.0, 1.0),
    old_task_damage_bounds: tuple[float, float] = (-1.0, 1.0),
) -> dict[str, float | int | str]:
    """Return time-uniform alpha-spending empirical-Bernstein bounds.

    This uses a bounded empirical-Bernstein inequality separately for the
    future-gain lower bound and retention-damage upper bound. The round-wise
    error budget is delta_t = 6 alpha / (pi^2 t^2), split equally between the
    two claims. For n >= 2, the one-sided radius is

        sqrt(2 * s^2 * log(2/delta) / n)
        + 7 * range_width * log(2/delta) / (3 * (n - 1)),

    where s^2 is the unbiased sample variance. Under fresh independent
    bounded observations and valid caller-declared ranges, summing delta_t
    gives simultaneous coverage over all positive integer rounds.

    Compared with Hoeffding, the variance term can materially tighten bounds
    when observations have low empirical variance. It is not guaranteed to
    be tighter for every sample. This function cannot verify freshness,
    independence, or the scientific validity of the declared ranges.
    """
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
        raise ValueError("round_index must be a positive integer")
    if isinstance(familywise_alpha, bool):
        raise ValueError("familywise_alpha must be between zero and one")
    try:
        alpha = float(familywise_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("familywise_alpha must be between zero and one") from exc
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("familywise_alpha must be between zero and one")

    gains, gain_range = _validated_samples(
        future_gain_samples, future_gain_bounds, "future_gain"
    )
    damages, damage_range = _validated_samples(
        old_task_damage_samples, old_task_damage_bounds, "old_task_damage"
    )
    if len(gains) < 2 or len(damages) < 2:
        raise ValueError("empirical-Bernstein bounds require at least two observations per claim")

    try:
        round_alpha = 6.0 * alpha / (math.pi**2 * round_index**2)
    except OverflowError as exc:
        raise ValueError("sequential alpha allocation is not representable for this round") from exc
    per_claim_alpha = round_alpha / 2.0
    if not math.isfinite(per_claim_alpha) or per_claim_alpha <= 0.0:
        raise ValueError("sequential alpha allocation underflowed; refusing an uncertifiable round")
    log_term = math.log(2.0) - math.log(per_claim_alpha)

    def radius(samples: tuple[float, ...], bounds: tuple[float, float]) -> float:
        mean = math.fsum(samples) / len(samples)
        variance = math.fsum((value - mean) ** 2 for value in samples) / (len(samples) - 1)
        width = bounds[1] - bounds[0]
        return (
            math.sqrt(2.0 * variance * log_term / len(samples))
            + 7.0 * width * log_term / (3.0 * (len(samples) - 1))
        )

    gain_mean = math.fsum(gains) / len(gains)
    damage_mean = math.fsum(damages) / len(damages)
    gain_radius = radius(gains, gain_range)
    damage_radius = radius(damages, damage_range)
    return {
        "round_index": round_index,
        "familywise_alpha": alpha,
        "round_alpha": round_alpha,
        "per_claim_alpha": per_claim_alpha,
        "future_gain_mean": gain_mean,
        "future_gain_lcb": gain_mean - gain_radius,
        "future_gain_radius": gain_radius,
        "future_gain_observations": len(gains),
        "old_task_damage_mean": damage_mean,
        "old_task_damage_ucb": damage_mean + damage_radius,
        "old_task_damage_radius": damage_radius,
        "old_task_damage_observations": len(damages),
        "confidence_method": "sequential_empirical_bernstein_alpha_spending",
        "coverage_statement": (
            "At least 1-familywise_alpha simultaneous coverage over all rounds "
            "under the documented fresh-independent-bounded-sampling assumptions."
        ),
    }


__all__ = [
    "sequential_hoeffding_bounds",
    "sequential_empirical_bernstein_bounds",
]
