"""Sequential fresh-validation confidence bounds for RID.

The Hoeffding path uses exact-rational alpha spending and outward-rounded
finite-sample bounds. The caller must freeze each candidate before drawing
that round's validation samples and supply fresh independent sampling units
at every round. This module cannot verify data freshness, independence,
target-population validity, or cluster construction.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction


_PRECISION = 100


def _validated_samples(
    values: Sequence[float],
    bounds: tuple[float, float],
    name: str,
) -> tuple[tuple[float, ...], tuple[float, float]]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence, not text")
    try:
        raw = tuple(values)
        if any(isinstance(value, bool) for value in raw):
            raise ValueError
        samples = tuple(float(value) for value in raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numeric observations") from exc
    if not samples or any(not math.isfinite(value) for value in samples):
        raise ValueError(f"{name} must contain at least one finite observation")
    try:
        if len(bounds) != 2:
            raise ValueError
        if isinstance(bounds[0], bool) or isinstance(bounds[1], bool):
            raise ValueError
        lower, upper = float(bounds[0]), float(bounds[1])
    except (TypeError, ValueError, IndexError, OverflowError) as exc:
        raise ValueError(f"{name}_bounds must be a finite ordered pair") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name}_bounds must be a finite ordered pair")
    if any(value < lower or value > upper for value in samples):
        raise ValueError(f"{name} contains an observation outside {name}_bounds")
    return samples, (lower, upper)


def _fraction_decimal(value: Fraction, rounding: str) -> Decimal:
    """Convert an exact rational to Decimal with the requested direction."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = rounding
        return +(Decimal(value.numerator) / Decimal(value.denominator))


def _sqrt_upper(value: Decimal) -> Decimal:
    """Return an upper bound for sqrt(value), including Decimal's half-even sqrt."""
    if value < 0:
        raise ValueError("square-root input must be non-negative")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        root = value.sqrt()
        with localcontext() as exact:
            exact.prec = 2 * _PRECISION + 8
            square = root * root
        if square < value:
            root = root.next_plus(context=ctx)
        return +root


def _float_lower(value: Decimal) -> float:
    """Convert a Decimal lower bound to a finite float no greater than it."""
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("confidence bound is outside finite float range") from exc
    if not math.isfinite(result):
        raise ValueError("confidence bound is outside finite float range")
    if Decimal.from_float(result) > value:
        result = math.nextafter(result, -math.inf)
    if not math.isfinite(result):
        raise ValueError("confidence bound is outside finite float range")
    return result


def _float_upper(value: Decimal) -> float:
    """Convert a Decimal upper bound to a finite float no less than it."""
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("confidence bound is outside finite float range") from exc
    if not math.isfinite(result):
        raise ValueError("confidence bound is outside finite float range")
    if Decimal.from_float(result) < value:
        result = math.nextafter(result, math.inf)
    if not math.isfinite(result):
        raise ValueError("confidence bound is outside finite float range")
    return result


def _mean_bounds(samples: tuple[float, ...]) -> tuple[Decimal, Decimal, float]:
    exact_mean = sum((Fraction.from_float(value) for value in samples), Fraction(0))
    exact_mean /= len(samples)
    lower = _fraction_decimal(exact_mean, ROUND_FLOOR)
    upper = _fraction_decimal(exact_mean, ROUND_CEILING)
    return lower, upper, float(exact_mean)


def _alpha_allocation(alpha: float, round_index: int) -> tuple[float, float, Decimal]:
    # Sum_{t>=1} 1/(t(t+1)) = 1 exactly. Split each round's allocation
    # equally between the future-gain and retention-damage claims.
    round_fraction = Fraction.from_float(alpha) / (round_index * (round_index + 1))
    claim_fraction = round_fraction / 2
    round_float = float(round_fraction)
    claim_float = float(claim_fraction)
    if math.isfinite(claim_float) and claim_float > 0.0:
        if Fraction.from_float(claim_float) > claim_fraction:
            claim_float = math.nextafter(claim_float, 0.0)
    if (
        not math.isfinite(round_float)
        or not math.isfinite(claim_float)
        or round_float <= 0.0
        or claim_float <= 0.0
    ):
        raise ValueError("sequential alpha allocation underflowed; refusing an uncertifiable round")
    claim_lower = _fraction_decimal(claim_fraction, ROUND_FLOOR)
    if claim_lower <= 0:
        raise ValueError("sequential alpha allocation underflowed; refusing an uncertifiable round")
    return round_float, claim_float, claim_lower


def _hoeffding_radius_upper(
    sample_count: int,
    bounds: tuple[float, float],
    claim_alpha_lower: Decimal,
) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        width = Decimal.from_float(bounds[1]) - Decimal.from_float(bounds[0])
        # Decimal.ln is correctly rounded half-even. One next_minus step
        # gives a strict lower bound on ln(delta), hence an upper bound on
        # -ln(delta). All subsequent arithmetic is rounded upward.
        log_nearest = claim_alpha_lower.ln()
        log_lower = log_nearest.next_minus(context=ctx)
        negative_log_upper = -log_lower
        radicand = width * width * negative_log_upper / Decimal(2 * sample_count)
        return _sqrt_upper(radicand)


def sequential_hoeffding_bounds(
    future_gain_samples: Sequence[float],
    old_task_damage_samples: Sequence[float],
    *,
    round_index: int,
    familywise_alpha: float = 0.05,
    future_gain_bounds: tuple[float, float] = (-1.0, 1.0),
    old_task_damage_bounds: tuple[float, float] = (-1.0, 1.0),
) -> dict[str, float | int | str]:
    """Return time-uniform outward-rounded Hoeffding bounds for one RID round.

    The round allocation is alpha_t = alpha/[t(t+1)], whose sum over all
    positive integer rounds is exactly alpha. Half of alpha_t is assigned to
    each of the two one-sided claims. The alpha allocation and sample means
    are evaluated from exact rational representations of the input floats;
    Decimal arithmetic rounds radii and final confidence bounds outward.

    Required caller assumptions:
    - the candidate and evaluation protocol are frozen before validation;
    - samples are fresh independent units conditional on pre-round history;
    - the declared ranges are valid for the target round distributions;
    - cluster-dependent observations are pre-aggregated to independent
      cluster-level units before being passed here.

    The implementation cannot establish these scientific assumptions or
    guarantee that a holdout is fresh.
    """
    if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 1:
        raise ValueError("round_index must be a positive integer")
    if isinstance(familywise_alpha, bool):
        raise ValueError("familywise_alpha must be between zero and one")
    try:
        alpha = float(familywise_alpha)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("familywise_alpha must be between zero and one") from exc
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("familywise_alpha must be between zero and one")

    gains, gain_range = _validated_samples(
        future_gain_samples, future_gain_bounds, "future_gain"
    )
    damages, damage_range = _validated_samples(
        old_task_damage_samples, old_task_damage_bounds, "old_task_damage"
    )
    round_alpha, per_claim_alpha, claim_alpha_lower = _alpha_allocation(alpha, round_index)

    gain_mean_lower, _gain_mean_upper, gain_mean = _mean_bounds(gains)
    _damage_mean_lower, damage_mean_upper, damage_mean = _mean_bounds(damages)
    gain_radius_upper = _hoeffding_radius_upper(
        len(gains), gain_range, claim_alpha_lower
    )
    damage_radius_upper = _hoeffding_radius_upper(
        len(damages), damage_range, claim_alpha_lower
    )

    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_FLOOR
        gain_lcb = gain_mean_lower - gain_radius_upper
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        damage_ucb = damage_mean_upper + damage_radius_upper

    return {
        "round_index": round_index,
        "familywise_alpha": alpha,
        "round_alpha": round_alpha,
        "per_claim_alpha": per_claim_alpha,
        "future_gain_mean": gain_mean,
        "future_gain_lcb": _float_lower(gain_lcb),
        "future_gain_radius": _float_upper(gain_radius_upper),
        "future_gain_observations": len(gains),
        "old_task_damage_mean": damage_mean,
        "old_task_damage_ucb": _float_upper(damage_ucb),
        "old_task_damage_radius": _float_upper(damage_radius_upper),
        "old_task_damage_observations": len(damages),
        "confidence_method": "sequential_hoeffding_alpha_spending_outward_rounded",
        "alpha_spending": "alpha_t = alpha / (t * (t + 1)); two one-sided claims split equally",
        "rounding": "exact rational sample means/allocation; Decimal upper radii; outward float conversion",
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
    """Exploratory empirical-Bernstein estimates; not used for commit assurance.

    This convenience estimator uses ordinary floating-point arithmetic and
    does not provide the outward-rounded numerical guarantee of the sequential
    Hoeffding path. It must not be used to authorize cumulative-retention commits.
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
    gains, gain_range = _validated_samples(future_gain_samples, future_gain_bounds, "future_gain")
    damages, damage_range = _validated_samples(old_task_damage_samples, old_task_damage_bounds, "old_task_damage")
    if len(gains) < 2 or len(damages) < 2:
        raise ValueError("empirical-Bernstein bounds require at least two observations per claim")
    round_alpha, per_claim_alpha, _ = _alpha_allocation(alpha, round_index)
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
        "confidence_method": "exploratory_empirical_bernstein",
        "coverage_statement": "Exploratory only; not a commit-assurance confidence bound.",
    }


__all__ = [
    "sequential_hoeffding_bounds",
    "sequential_empirical_bernstein_bounds",
]
