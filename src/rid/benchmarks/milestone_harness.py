"""Exploratory engineering harnesses for RID milestones S2-S6.

These utilities define reproducible measurements and validation boundaries. They
do not run confirmatory experiments, establish causal effects, or certify a
milestone. Dataset independence, frozen protocols, and scientific validity
remain responsibilities of the experiment owner.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import fsum, isfinite
from statistics import median, pstdev
from time import perf_counter
import random
import tracemalloc
from typing import Callable, Mapping, Sequence

from rid.core import compute_flis


# S2 — sequential retention -------------------------------------------------

@dataclass(frozen=True)
class TaskStream:
    task_ids: tuple[str, ...]
    seed: int
    evaluation_reference_id: str

    def __post_init__(self) -> None:
        if not self.task_ids or any(not isinstance(item, str) or not item.strip() for item in self.task_ids):
            raise ValueError("task_ids must contain non-empty strings")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.evaluation_reference_id, str) or not self.evaluation_reference_id.strip():
            raise ValueError("evaluation_reference_id is required")


def make_task_stream(n_tasks: int, *, seed: int, evaluation_reference_id: str) -> TaskStream:
    """Create a deterministic task order; no task data or outcomes are generated."""
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 1:
        raise ValueError("n_tasks must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    ids = [f"task-{i:04d}" for i in range(n_tasks)]
    random.Random(seed).shuffle(ids)
    return TaskStream(tuple(ids), seed, evaluation_reference_id)


@dataclass(frozen=True)
class RetentionSummary:
    task_ids: tuple[str, ...]
    final_risk: Mapping[str, float]
    baseline_risk: Mapping[str, float]
    consecutive_risk_changes: Mapping[str, tuple[float, ...]]
    forgetting_by_task: Mapping[str, float]
    mean_forgetting: float
    backward_transfer: float
    acquisition_gain: float
    evaluation_reference_id: str


def summarize_retention(
    task_ids: Sequence[str],
    risk_by_time: Sequence[Mapping[str, float]],
    *,
    evaluation_reference_id: str,
) -> RetentionSummary:
    """Summarize a fixed old-task evaluation bank across sequential checkpoints.

    Row 0 is the pre-stream baseline. Row k is the checkpoint after k updates.
    Every row must evaluate every task on the same fixed reference distribution
    and metric. Positive forgetting means final risk exceeds the best post-
    acquisition risk. This function validates shape and finiteness, not that
    the caller truly reused the same data distribution.
    """
    ids = tuple(task_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("task_ids must be non-empty and unique")
    if not isinstance(evaluation_reference_id, str) or not evaluation_reference_id.strip():
        raise ValueError("evaluation_reference_id is required")
    rows = tuple(risk_by_time)
    if len(rows) < 2:
        raise ValueError("risk_by_time needs a baseline and at least one update")
    normalized: list[dict[str, float]] = []
    for index, row in enumerate(rows):
        if set(row) != set(ids):
            raise ValueError(f"risk row {index} must contain exactly the declared task IDs")
        values = {}
        for task in ids:
            if isinstance(row[task], bool):
                raise ValueError("risk values must be finite real numbers, not booleans")
            value = float(row[task])
            if not isfinite(value):
                raise ValueError("risk values must be finite")
            values[task] = value
        normalized.append(values)
    baseline = normalized[0]
    final = normalized[-1]
    changes = {
        task: tuple(normalized[index][task] - normalized[index - 1][task]
                    for index in range(1, len(normalized)))
        for task in ids
    }
    # Consecutive changes telescope exactly to final risk minus baseline risk.
    forgetting = {
        task: final[task] - min(row[task] for row in normalized[1:])
        for task in ids
    }
    mean_forgetting = fsum(forgetting.values()) / len(ids)
    backward_transfer = fsum(final[t] - baseline[t] for t in ids) / len(ids)
    acquisition_gain = fsum(
        baseline[t] - min(row[t] for row in normalized[1:]) for t in ids
    ) / len(ids)
    return RetentionSummary(
        ids, final, baseline, changes, forgetting, mean_forgetting,
        backward_transfer, acquisition_gain, evaluation_reference_id,
    )


# S3 — relational learning / FLIS attribution -------------------------------

@dataclass(frozen=True)
class FLISAttributionAudit:
    exact_interactions: Mapping[frozenset[str], float]
    shuffled_interactions: Mapping[frozenset[str], float] | None
    reconstruction_error: float
    intervention_order_count: int


def audit_relational_attribution(
    coalition_losses: Mapping[frozenset[str], float],
    interventions: Sequence[str],
    *,
    shuffled_coalition_losses: Mapping[frozenset[str], float] | None = None,
) -> FLISAttributionAudit:
    """Compute exact finite-set FLIS and audit reconstruction/permutation size.

    Shuffled losses, if supplied, must be independently produced by the caller
    under a preregistered shuffle. This function never invents a shuffle control.
    """
    names = tuple(interventions)
    if len(names) != len(set(names)):
        raise ValueError("intervention names must be unique")
    result = compute_flis(coalition_losses, names)
    errors = [
        abs(result.reconstructed_improvement(coalition) -
            result.improvements[coalition])
        for coalition in result.improvements
    ]
    shuffled = None
    if shuffled_coalition_losses is not None:
        shuffled_result = compute_flis(shuffled_coalition_losses, names)
        shuffled = dict(shuffled_result.interactions)
    return FLISAttributionAudit(
        dict(result.interactions), shuffled, max(errors, default=0.0),
        1 if not names else _factorial(len(names)),
    )


def _factorial(n: int) -> int:
    value = 1
    for item in range(2, n + 1):
        value *= item
    return value


# S4 — efficiency measurement ------------------------------------------------

@dataclass(frozen=True)
class EfficiencyMeasurement:
    repetitions: int
    warmups: int
    mean_seconds: float
    median_seconds: float
    standard_deviation_seconds: float
    peak_traced_bytes: int
    python_version: str
    measurement_scope: str = "single-process wall-clock and tracemalloc only"


def measure_efficiency(
    operation: Callable[[], Any],
    *,
    warmups: int = 2,
    repetitions: int = 10,
) -> EfficiencyMeasurement:
    """Measure a callable; reports Python time/memory, not FLOPs or energy."""
    import sys
    if not callable(operation):
        raise TypeError("operation must be callable")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a non-negative integer")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("repetitions must be an integer of at least two")
    for _ in range(warmups):
        operation()
    timings = []
    if tracemalloc.is_tracing():
        raise RuntimeError("measure_efficiency requires tracemalloc to be inactive")
    tracemalloc.start()
    try:
        for _ in range(repetitions):
            start = perf_counter()
            operation()
            timings.append(perf_counter() - start)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return EfficiencyMeasurement(
        repetitions, warmups, fsum(timings) / repetitions,
        median(timings), pstdev(timings), peak, sys.version.split()[0],
    )


# S5 — reliability and stress accounting ------------------------------------

RELIABILITY_STRESS_SCENARIOS = (
    "class_imbalance", "missing_at_random", "missing_not_at_random",
    "feature_corruption", "label_noise", "distribution_shift",
    "heavy_tails", "duplicate_updates", "delayed_updates",
    "interrupted_commit", "corrupted_checkpoint",
)


@dataclass(frozen=True)
class ReliabilitySummary:
    observations: int
    admissions: int
    false_admissions: int
    false_admission_rate: float | None
    coverage: float
    mean_net_utility: float
    all_abstain: bool


def summarize_reliability(
    beneficial: Sequence[bool],
    admitted: Sequence[bool | None],
    net_utility: Sequence[float],
) -> ReliabilitySummary:
    """Score accept/reject/abstain decisions; None denotes abstention.

    False admission rate is conditional on admission. It is None when there
    are no admissions, and all-abstain is explicitly flagged so abstention
    cannot be misreported as a successful reliable policy.
    """
    if not (len(beneficial) == len(admitted) == len(net_utility)) or not beneficial:
        raise ValueError("beneficial, admitted, and net_utility need equal non-zero lengths")
    if any(type(value) is not bool for value in beneficial):
        raise ValueError("beneficial labels must be booleans")
    if any(value is not True and value is not False and value is not None for value in admitted):
        raise ValueError("admitted values must be True, False, or None")
    utilities = tuple(float(value) for value in net_utility)
    if any(not isfinite(value) for value in utilities):
        raise ValueError("net utilities must be finite")
    indices = [i for i, value in enumerate(admitted) if value is True]
    false_count = sum(not beneficial[i] for i in indices)
    coverage = sum(value is not None for value in admitted) / len(admitted)
    return ReliabilitySummary(
        len(beneficial), len(indices), false_count,
        false_count / len(indices) if indices else None,
        coverage, fsum(utilities) / len(utilities), not indices and coverage == 0.0,
    )


# S6 — cross-family episode contract ----------------------------------------

REQUIRED_FAMILY_FAMILIES = frozenset({
    "molecular_graph", "non_molecular_graph", "tabular", "sequence",
})


@dataclass(frozen=True)
class FamilyEpisode:
    family: str
    task_id: str
    support_ids: tuple[str, ...]
    query_ids: tuple[str, ...]
    frozen_core_id: str
    adapter_id: str

    def __post_init__(self) -> None:
        for field_name in ("family", "task_id", "frozen_core_id", "adapter_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} is required")
        support, query = tuple(self.support_ids), tuple(self.query_ids)
        if not support or not query:
            raise ValueError("support_ids and query_ids must both be non-empty")
        if any(not isinstance(item, str) or not item.strip() for item in (*support, *query)):
            raise ValueError("partition IDs must be non-empty strings")
        if len(set(support)) != len(support) or len(set(query)) != len(query):
            raise ValueError("partition IDs must be unique within each partition")
        if set(support) & set(query):
            raise ValueError("support and query IDs must be disjoint")
        object.__setattr__(self, "support_ids", support)
        object.__setattr__(self, "query_ids", query)


def validate_cross_family_suite(
    episodes: Sequence[FamilyEpisode],
    *,
    required_families: frozenset[str] = REQUIRED_FAMILY_FAMILIES,
) -> dict[str, int]:
    """Require all declared families and one frozen core across all episodes."""
    items = tuple(episodes)
    if not items:
        raise ValueError("at least one episode is required")
    core_ids = {item.frozen_core_id for item in items}
    if len(core_ids) != 1:
        raise ValueError("cross-family comparison requires one frozen core identity")
    present = {item.family for item in items}
    missing = set(required_families) - present
    if missing:
        raise ValueError(f"missing required task families: {', '.join(sorted(missing))}")
    counts = {family: sum(item.family == family for item in items)
              for family in sorted(required_families)}
    return counts


def paired_family_effects(
    paired_differences: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float | int]]:
    """Summarize paired RID-minus-control effects without pooling families."""
    if not paired_differences:
        raise ValueError("paired_differences must not be empty")
    summary: dict[str, dict[str, float | int]] = {}
    for family, raw in paired_differences.items():
        values = tuple(float(value) for value in raw)
        if not family or not values or any(not isfinite(value) for value in values):
            raise ValueError("each family needs a name and finite paired observations")
        summary[family] = {
            "n": len(values),
            "mean": fsum(values) / len(values),
            "standard_deviation": pstdev(values),
        }
    return summary


__all__ = [
    "EfficiencyMeasurement", "FLISAttributionAudit", "FamilyEpisode",
    "RELIABILITY_STRESS_SCENARIOS", "REQUIRED_FAMILY_FAMILIES",
    "ReliabilitySummary", "RetentionSummary", "TaskStream",
    "audit_relational_attribution", "make_task_stream", "measure_efficiency",
    "paired_family_effects", "summarize_reliability", "summarize_retention",
    "validate_cross_family_suite",
]
