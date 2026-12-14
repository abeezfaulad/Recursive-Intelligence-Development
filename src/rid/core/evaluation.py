"""Sample-based evaluation primitives for RID."""
from __future__ import annotations

import math
import statistics
import weakref
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence
from statistics import NormalDist


def _samples(values: Sequence[float], name: str) -> tuple[float, ...]:
    data = tuple(float(v) for v in values)
    if len(data) < 2 or any(not math.isfinite(v) for v in data):
        raise ValueError(f"{name} must contain at least two finite observations")
    return data


def _se(values):
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def _sequential_net_gain_lower(
    future_gain_lcb: float,
    retention_weight: float,
    old_task_damage_ucb: float,
    candidate_cost: float,
) -> float:
    """Round the sequential net-gain expression toward negative infinity."""
    exact = (
        Fraction.from_float(float(future_gain_lcb))
        - Fraction.from_float(float(retention_weight))
        * Fraction.from_float(float(old_task_damage_ucb))
        - Fraction.from_float(float(candidate_cost))
    )
    try:
        result = float(exact)
    except (OverflowError, ValueError) as exc:
        raise ValueError("sequential net-gain bound is outside finite float range") from exc
    if not math.isfinite(result):
        raise ValueError("sequential net-gain bound is outside finite float range")
    if Fraction.from_float(result) > exact:
        result = math.nextafter(result, -math.inf)
    if not math.isfinite(result):
        raise ValueError("sequential net-gain bound is outside finite float range")
    return result


def upper_normal_quantile(alpha: float) -> float:
    """Return Phi^-1(1-alpha) without forming the rounded value 1-alpha."""
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be finite and strictly between zero and one")
    return -NormalDist().inv_cdf(alpha)


def _validated_range(bounds, samples, name):
    if bounds is None:
        raise ValueError(f"{name} is required for Hoeffding inference")
    try:
        if len(bounds) != 2:
            raise ValueError
        lower, upper = float(bounds[0]), float(bounds[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{name} must be a pair of finite lower and upper bounds") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(f"{name} must contain finite ordered bounds")
    if any(value < lower or value > upper for value in samples):
        raise ValueError(f"observations fall outside declared {name}")
    return lower, upper


_ISSUED_EVALUATIONS = weakref.WeakValueDictionary()


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    description: str
    cost: float = 0.0
    payload: str = ""

    def __post_init__(self):
        if not self.candidate_id.strip():
            raise ValueError("candidate_id cannot be empty")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be finite and non-negative")


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: Candidate
    observations: int
    mean_future_gain: float
    future_gain_se: float
    future_gain_lcb: float
    mean_old_task_damage: float
    old_task_damage_se: float
    old_task_damage_ucb: float
    conservative_net_gain: float
    accepted: bool
    reasons: tuple[str, ...]
    confidence_method: str = "normal"
    confidence_alpha: float = 0.05
    future_observations: int = 0
    old_task_damage_observations: int = 0
    # (task_id, mean, standard_error, upper_bound, sample_count, budget)
    per_task_retention: tuple[tuple[str, float, float, float, int, float], ...] = ()
    # Set only when the decision uses the durable sequential alpha-spending rule.
    sequential_round_index: int | None = None

    def __post_init__(self) -> None:
        # Preserve the legacy observations field as the future-sample count.
        if self.future_observations == 0:
            object.__setattr__(self, "future_observations", self.observations)
        if self.old_task_damage_observations == 0:
            object.__setattr__(self, "old_task_damage_observations", self.observations)


def validate_candidate_evaluation_decision(
    evaluation: CandidateEvaluation,
    *,
    retention_weight: float = 1.0,
    retention_budget: float = math.inf,
) -> None:
    # This catches a caller flipping only the accepted flag. It does not
    # authenticate observations or prove the reported bounds came from a
    # trusted evaluator.
    if not isinstance(evaluation, CandidateEvaluation):
        raise TypeError("evaluation must be a CandidateEvaluation")
    if _ISSUED_EVALUATIONS.get(id(evaluation)) is not evaluation:
        raise ValueError(
            "CandidateEvaluation was not issued by evaluate_candidate"
        )
    if not math.isfinite(retention_weight) or retention_weight < 0:
        raise ValueError("invalid retention_weight")
    if math.isnan(retention_budget) or retention_budget < 0:
        raise ValueError("invalid retention_budget")
    values = (
        evaluation.future_gain_lcb,
        evaluation.old_task_damage_ucb,
        evaluation.conservative_net_gain,
        evaluation.candidate.cost,
    )
    if any(not math.isfinite(value) for value in values):
        raise ValueError("evaluation bounds and net gain must be finite")
    if evaluation.sequential_round_index is not None:
        if (
            isinstance(evaluation.sequential_round_index, bool)
            or not isinstance(evaluation.sequential_round_index, int)
            or evaluation.sequential_round_index < 1
            or evaluation.confidence_method != "hoeffding"
        ):
            raise ValueError("invalid sequential CandidateEvaluation metadata")
        expected_net = _sequential_net_gain_lower(
            evaluation.future_gain_lcb,
            retention_weight,
            evaluation.old_task_damage_ucb,
            evaluation.candidate.cost,
        )
    else:
        expected_net = (
            evaluation.future_gain_lcb
            - retention_weight * evaluation.old_task_damage_ucb
            - evaluation.candidate.cost
        )
    reasons = []
    if evaluation.future_gain_lcb <= 0:
        reasons.append("future_gain_not_confidently_positive")
    if evaluation.old_task_damage_ucb > retention_budget:
        reasons.append("retention_budget_exceeded")
    task_ids = set()
    for task_id, mean, se, upper, count, budget in evaluation.per_task_retention:
        if (
            not isinstance(task_id, str) or not task_id or task_id.strip() != task_id
            or task_id in task_ids or count < 2
            or any(not math.isfinite(value) for value in (mean, se, upper, budget))
            or se < 0 or budget < 0 or upper < mean
        ):
            raise ValueError("invalid per-task retention evidence")
        task_ids.add(task_id)
        if upper > budget:
            reasons.append(f"per_task_retention_budget_exceeded:{task_id}")
    if expected_net <= 0:
        reasons.append("conservative_net_gain_not_positive")
    if (
        evaluation.accepted != (not reasons)
        or evaluation.reasons != tuple(reasons)
        or not math.isclose(
            evaluation.conservative_net_gain,
            expected_net,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        raise ValueError(
            "CandidateEvaluation decision is inconsistent with its reported bounds"
        )


def evaluate_candidate(
    candidate: Candidate,
    future_gain_samples: Sequence[float],
    old_task_damage_samples: Sequence[float],
    *,
    retention_weight: float = 1.0,
    retention_budget: float = math.inf,
    confidence_z: float = 1.645,
    confidence_method: str = "normal",
    confidence_alpha: float = 0.05,
    future_gain_bounds: tuple[float, float] | None = None,
    old_task_damage_bounds: tuple[float, float] | None = None,
    per_task_old_task_damage_samples: Mapping[str, Sequence[float]] | None = None,
    per_task_retention_budgets: Mapping[str, float] | None = None,
    per_task_old_task_damage_bounds: Mapping[str, tuple[float, float]] | None = None,
    sequential_round_index: int | None = None,
    familywise_alpha: float | None = None,
) -> CandidateEvaluation:
    """Evaluate a candidate with normal-approximation or bounded Hoeffding bounds.

    Baseline/candidate measurements are paired within each outcome vector,
    but future-gain and old-task-damage vectors represent distinct partitions
    and may have different sample counts. Each receives its own marginal bound;
    the engine controls their joint gate error through multiplicity allocation.

    The normal method preserves RID's original asymptotic approximation.
    The Hoeffding method gives finite-sample, distribution-free one-sided
    bounds when each episode outcome is independent and identically
    distributed and lies within the caller-declared deterministic range.
    The ranges are assumptions supplied by the caller; this function only
    checks observed values against them. confidence_alpha is the per-bound
    error probability. The engine allocates it across multiplicity.
    """
    gains = _samples(future_gain_samples, "future gains")
    damage = _samples(old_task_damage_samples, "old-task damages")
    if not math.isfinite(retention_weight) or retention_weight < 0:
        raise ValueError("invalid retention_weight")
    if math.isnan(retention_budget) or retention_budget < 0:
        raise ValueError("invalid retention_budget")
    if not math.isfinite(confidence_z) or confidence_z < 0:
        raise ValueError("invalid confidence_z")
    if not math.isfinite(confidence_alpha) or not 0 < confidence_alpha < 1:
        raise ValueError("confidence_alpha must be between zero and one")
    if confidence_method not in {"normal", "hoeffding"}:
        raise ValueError("confidence_method must be 'normal' or 'hoeffding'")

    task_data = {}
    if per_task_old_task_damage_samples is not None or per_task_retention_budgets is not None:
        if not isinstance(per_task_old_task_damage_samples, Mapping) or not isinstance(per_task_retention_budgets, Mapping):
            raise ValueError("per-task samples and budgets must be supplied together")
        if not per_task_old_task_damage_samples or set(per_task_old_task_damage_samples) != set(per_task_retention_budgets):
            raise ValueError("per-task samples and budgets must have identical non-empty task IDs")
        for task_id, values in per_task_old_task_damage_samples.items():
            if not isinstance(task_id, str) or not task_id or task_id.strip() != task_id:
                raise ValueError("per-task IDs must be non-empty, trimmed strings")
            samples = _samples(values, f"old-task damages for {task_id!r}")
            budget = float(per_task_retention_budgets[task_id])
            if not math.isfinite(budget) or budget < 0:
                raise ValueError(f"retention budget for {task_id!r} must be finite and non-negative")
            task_data[task_id] = (samples, budget)
    if per_task_old_task_damage_bounds is not None:
        if not isinstance(per_task_old_task_damage_bounds, Mapping) or set(per_task_old_task_damage_bounds) != set(task_data):
            raise ValueError("per-task bounds must match the per-task sample IDs")
    if task_data and confidence_method == "hoeffding" and per_task_old_task_damage_bounds is None and old_task_damage_bounds is None:
        raise ValueError("per-task Hoeffding inference requires declared damage bounds")

    gs, ds = _se(gains), _se(damage)
    if sequential_round_index is not None:
        if (
            isinstance(sequential_round_index, bool)
            or not isinstance(sequential_round_index, int)
            or sequential_round_index < 1
        ):
            raise ValueError("sequential_round_index must be a positive integer")
        if confidence_method != "hoeffding":
            raise ValueError("sequential bounds require confidence_method='hoeffding'")
        if familywise_alpha is None:
            raise ValueError("sequential bounds require familywise_alpha")
        if task_data:
            raise ValueError("sequential per-task retention is not supported")
        from .sequential import sequential_hoeffding_bounds

        sequential_bounds = sequential_hoeffding_bounds(
            gains,
            damage,
            round_index=sequential_round_index,
            familywise_alpha=familywise_alpha,
            future_gain_bounds=future_gain_bounds,
            old_task_damage_bounds=old_task_damage_bounds,
        )
        allocated_alpha = sequential_bounds["per_claim_alpha"]
        if confidence_alpha != allocated_alpha:
            raise ValueError(
                "confidence_alpha does not match the exact sequential alpha allocation"
            )
        gm = sequential_bounds["future_gain_mean"]
        dm = sequential_bounds["old_task_damage_mean"]
        gl = sequential_bounds["future_gain_lcb"]
        du = sequential_bounds["old_task_damage_ucb"]
    else:
        if familywise_alpha is not None:
            raise ValueError("familywise_alpha is only valid with sequential_round_index")
        gm, dm = statistics.fmean(gains), statistics.fmean(damage)
    damage_alpha = confidence_alpha / (len(task_data) + 1) if task_data else confidence_alpha
    if not math.isfinite(damage_alpha) or not 0.0 < damage_alpha < 1.0:
        raise ValueError("per-task damage alpha allocation underflowed or is invalid")
    task_records = []
    if confidence_method == "normal":
        gl = gm - confidence_z * gs
        damage_z = max(confidence_z, upper_normal_quantile(damage_alpha))
        du = dm + damage_z * ds
        for task_id, (samples, budget) in task_data.items():
            mean, se = statistics.fmean(samples), _se(samples)
            task_records.append((task_id, mean, se, mean + damage_z * se, len(samples), budget))
    elif sequential_round_index is None:
        gain_lower, gain_upper = _validated_range(
            future_gain_bounds, gains, "future_gain_bounds"
        )
        damage_lower, damage_upper = _validated_range(
            old_task_damage_bounds, damage, "old_task_damage_bounds"
        )
        gain_radius = (gain_upper - gain_lower) * math.sqrt(
            -math.log(confidence_alpha) / (2.0 * len(gains))
        )
        damage_radius = (damage_upper - damage_lower) * math.sqrt(
            -math.log(damage_alpha) / (2.0 * len(damage))
        )
        gl = gm - gain_radius
        du = dm + damage_radius
        for task_id, (samples, budget) in task_data.items():
            task_bounds = (
                per_task_old_task_damage_bounds[task_id]
                if per_task_old_task_damage_bounds is not None
                else old_task_damage_bounds
            )
            lower, upper_bound = _validated_range(
                task_bounds, samples, f"per_task_old_task_damage_bounds[{task_id!r}]"
            )
            radius = (upper_bound - lower) * math.sqrt(
                -math.log(damage_alpha) / (2.0 * len(samples))
            )
            mean, se = statistics.fmean(samples), _se(samples)
            task_records.append((task_id, mean, se, mean + radius, len(samples), budget))

    net = (
        _sequential_net_gain_lower(gl, retention_weight, du, candidate.cost)
        if sequential_round_index is not None
        else gl - retention_weight * du - candidate.cost
    )
    reasons = []
    if gl <= 0:
        reasons.append("future_gain_not_confidently_positive")
    if du > retention_budget:
        reasons.append("retention_budget_exceeded")
    for task_id, _mean, _se_value, upper, _count, budget in task_records:
        if upper > budget:
            reasons.append(f"per_task_retention_budget_exceeded:{task_id}")
    if net <= 0:
        reasons.append("conservative_net_gain_not_positive")
    result = CandidateEvaluation(
        candidate=candidate,
        observations=len(gains),
        mean_future_gain=gm,
        future_gain_se=gs,
        future_gain_lcb=gl,
        mean_old_task_damage=dm,
        old_task_damage_se=ds,
        old_task_damage_ucb=du,
        conservative_net_gain=net,
        accepted=not reasons,
        reasons=tuple(reasons),
        confidence_method=confidence_method,
        confidence_alpha=confidence_alpha,
        future_observations=len(gains),
        old_task_damage_observations=len(damage),
        per_task_retention=tuple(task_records),
        sequential_round_index=sequential_round_index,
    )
    _ISSUED_EVALUATIONS[id(result)] = result
    return result
