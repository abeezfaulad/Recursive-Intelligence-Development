"""Matched few-shot structural-selection episode orchestration.

This runner is an adapter boundary: caller callbacks must actually execute each
candidate's structural intervention during matched adaptation/evaluation. The
RID engine remains metadata-only by default, but an explicitly configured
candidate commit transform can materialize an accepted graph edit in versioned
state after the validation gate.
"""
from __future__ import annotations

import random
from dataclasses import InitVar, dataclass, field
from math import fsum, isfinite
from numbers import Integral
from typing import Any, Callable, Mapping, Sequence

from rid.benchmarks.resource_accounting import ExecutionBudget, ExecutionMeter, ExecutionUsage
from rid.benchmarks.episode_integrity import (
    EpisodePartitionAudit,
    validate_episode_partition_integrity,
)
from rid.core.evaluation import Candidate, CandidateEvaluation
from rid.engine import RIDFramework, RIDRun


@dataclass(frozen=True)
class StructuralEpisode:
    """Opaque, disjoint partitions for one few-shot task episode.

    Discovery/validation callbacks never receive query data. The caller is
    responsible for constructing genuinely disjoint partitions at the
    appropriate graph/source-cluster level.
    """

    episode_id: str
    support: Any
    discovery: Any
    validation: Any
    query: Any
    retention: Any
    partition_identity: InitVar[Mapping[str, Mapping[str, Sequence[str]]] | None] = None
    partition_audit: EpisodePartitionAudit | None = field(init=False, default=None)

    def __post_init__(self, partition_identity) -> None:
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if partition_identity is not None:
            audit = validate_episode_partition_integrity(partition_identity)
            actual_partitions = {
                "support": self.support,
                "discovery": self.discovery,
                "validation": self.validation,
                "query": self.query,
                "retention": self.retention,
            }
            for role, partition in actual_partitions.items():
                actual_count = _known_partition_graph_count(partition)
                if actual_count is not None and actual_count != audit.for_role(role).graph_count:
                    raise ValueError(
                        f"{role} identity count does not match the supplied graph partition"
                    )
            object.__setattr__(self, "partition_audit", audit)


def _known_partition_graph_count(partition: Any) -> int | None:
    """Return a reliable graph count for common containers, else defer to caller."""
    if isinstance(partition, (tuple, list)):
        return len(partition)
    count = getattr(partition, "num_graphs", None)
    if count is not None:
        return int(count)
    if hasattr(partition, "edge_index") and hasattr(partition, "x"):
        return 1
    return None


@dataclass(frozen=True)
class MethodOutcome:
    """Held-out query outcome for one selection policy."""

    method: str
    candidate_id: str | None
    query_loss: float | None
    validation_future_gain: float | None
    validation_old_task_damage: float | None
    abstained: bool


@dataclass(frozen=True)
class StructuralEpisodeResult:
    """Auditable result for one matched episode."""

    episode_id: str
    outcomes: tuple[MethodOutcome, ...]
    discovery_evaluations: tuple[CandidateEvaluation, ...]
    rid_run: RIDRun
    random_seed: int
    partition_audit: EpisodePartitionAudit | None = None
    resource_usage: ExecutionUsage | None = None

    def outcome(self, method: str) -> MethodOutcome:
        for item in self.outcomes:
            if item.method == method:
                return item
        raise KeyError(method)


MeasureCandidate = Callable[
    [Candidate, Any, Any, Any],
    Mapping[str, Sequence[float]],
]
QueryEvaluator = Callable[[Candidate, Any, Any], float]
BeforeQueryEvaluation = Callable[
    [tuple[tuple[str, Candidate | None], ...], Mapping[str, tuple[float, float]]],
    None,
]


def _sample_means(samples: Mapping[str, Sequence[float]]) -> tuple[float, float]:
    if "future_gains" not in samples or "old_task_damages" not in samples:
        raise ValueError("candidate measurements require future_gains and old_task_damages")
    gains = tuple(float(value) for value in samples["future_gains"])
    damages = tuple(float(value) for value in samples["old_task_damages"])
    if len(gains) < 2 or len(damages) < 2:
        raise ValueError("each measurement partition needs at least two observations")
    if not all(isfinite(value) for value in (*gains, *damages)):
        raise ValueError("candidate measurements must be finite")
    return fsum(gains) / len(gains), fsum(damages) / len(damages)


def run_matched_structural_episode(
    episode: StructuralEpisode,
    candidates: Sequence[Candidate],
    *,
    no_change_candidate_id: str,
    measure_candidate: MeasureCandidate,
    query_evaluator: QueryEvaluator,
    random_seed: int,
    retention_weight: float = 1.0,
    retention_budget: float = 0.1,
    confidence_z: float = 1.645,
    familywise_alpha: float = 0.05,
    before_query_evaluation: BeforeQueryEvaluation | None = None,
    execution_budget: ExecutionBudget | None = None,
) -> StructuralEpisodeResult:
    """Run no-change, random, one-step-greedy, and RID policies on one episode.

    measure_candidate(candidate, support, future_partition, retention) must
    clone the same initial learner, apply the candidate's actual structural
    operation, adapt on the same support examples, and return two vectors:
    future gains and old-task damages. Baseline/candidate observations are
    paired within each vector, but the future and retention vectors are from
    distinct partitions and may have different lengths. It is called on discovery for every
    intervention candidate (the no-change control is excluded from RID
    proposals) and on validation for each method's selected candidate. It is
    never passed query data.

    query_evaluator(candidate, support, query) must independently apply the
    same candidate operation and adaptation protocol, then return one finite
    query loss. It is called only after all policy choices and validation
    measurements have completed.

    Random and one-step-greedy select from the same non-no-change candidate
    set. Greedy selects the candidate with greatest discovery mean future
    gain (ties: lower cost, then lexical candidate ID); it is not sequential
    forward selection. No-change is the ordinary few-shot adaptation
    baseline, not an additional duplicate baseline.

    If supplied, before_query_evaluation receives the complete selected
    policy-to-candidate mapping and validation summaries after all validation
    calls finish but before the first query callback. It can freeze a selection
    manifest for an external query custodian.

    This function enforces callback data flow, not callback correctness or
    independence of the supplied partitions.
    """
    if isinstance(random_seed, bool) or not isinstance(random_seed, Integral) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    if before_query_evaluation is not None and not callable(before_query_evaluation):
        raise TypeError("before_query_evaluation must be callable")
    items = tuple(candidates)
    if not items:
        raise ValueError("at least one candidate is required")
    ids = [item.candidate_id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique")
    by_id = {item.candidate_id: item for item in items}
    if no_change_candidate_id not in by_id:
        raise ValueError("no_change_candidate_id must identify a supplied candidate")
    interventions = [item for item in items if item.candidate_id != no_change_candidate_id]
    if not interventions:
        raise ValueError("at least one non-no-change intervention candidate is required")

    meter = (
        ExecutionMeter(execution_budget, len(items))
        if execution_budget is not None else None
    )
    validation_cache: dict[str, Mapping[str, Sequence[float]]] = {}

    def measured(candidate: Candidate, support: Any, future_partition: Any, retention: Any):
        if meter is None:
            return measure_candidate(candidate, support, future_partition, retention)
        return meter.call(
            "measure", measure_candidate, candidate, support, future_partition, retention
        )

    def discovery(candidate: Candidate) -> Mapping[str, Sequence[float]]:
        result = measured(candidate, episode.support, episode.discovery, episode.retention)
        _sample_means(result)
        return result

    def validation(candidate: Candidate) -> Mapping[str, Sequence[float]]:
        candidate_id = candidate.candidate_id
        if candidate_id not in validation_cache:
            result = measured(candidate, episode.support, episode.validation, episode.retention)
            _sample_means(result)
            validation_cache[candidate_id] = result
        return validation_cache[candidate_id]

    framework = RIDFramework(
        {"episode_id": episode.episode_id},
        retention_weight=retention_weight,
        retention_budget=retention_budget,
        confidence_z=confidence_z,
        familywise_alpha=familywise_alpha,
    )
    # The no-change policy is a control, not a candidate that RID may select.
    rid_run = framework.evaluate_and_apply_validated(interventions, discovery, validation)
    discovery_evaluations = rid_run.evaluations[:len(interventions)]
    if len(discovery_evaluations) != len(interventions):
        raise RuntimeError("RID engine did not return one discovery evaluation per candidate")

    discovery_by_id = {
        item.candidate.candidate_id: item for item in discovery_evaluations
    }
    greedy = min(
        interventions,
        key=lambda candidate: (
            -discovery_by_id[candidate.candidate_id].mean_future_gain,
            candidate.cost,
            candidate.candidate_id,
        ),
    )
    rng = random.Random(int(random_seed))
    random_candidate = interventions[rng.randrange(len(interventions))]

    selected: tuple[tuple[str, Candidate | None], ...] = (
        ("no_change", by_id[no_change_candidate_id]),
        ("random", random_candidate),
        ("greedy", greedy),
        ("rid", rid_run.selected.candidate if rid_run.selected is not None else None),
    )

    # Complete every selected method's validation measurement before exposing
    # query data to any callback.
    validation_summary: dict[str, tuple[float, float]] = {}
    for _, candidate in selected:
        if candidate is not None:
            validation_summary[candidate.candidate_id] = _sample_means(validation(candidate))

    if meter is not None:
        unique_query_candidates = len({
            candidate.candidate_id for _, candidate in selected if candidate is not None
        })
        meter.preflight_query_calls(unique_query_candidates)
    if before_query_evaluation is not None:
        before_query_evaluation(selected, dict(validation_summary))
    if meter is not None:
        meter.check()

    query_cache: dict[str, float] = {}
    outcomes: list[MethodOutcome] = []
    for method, candidate in selected:
        if candidate is None:
            outcomes.append(MethodOutcome(method, None, None, None, None, True))
            continue
        candidate_id = candidate.candidate_id
        if candidate_id not in query_cache:
            raw_value = (
                meter.call("query", query_evaluator, candidate, episode.support, episode.query)
                if meter is not None
                else query_evaluator(candidate, episode.support, episode.query)
            )
            raw_loss = float(raw_value)
            if not isfinite(raw_loss):
                raise ValueError("query_evaluator must return a finite scalar loss")
            query_cache[candidate_id] = raw_loss
        future_gain, old_damage = validation_summary[candidate_id]
        outcomes.append(MethodOutcome(
            method, candidate_id, query_cache[candidate_id],
            future_gain, old_damage, False,
        ))

    usage = meter.finish() if meter is not None else None
    return StructuralEpisodeResult(
        episode.episode_id, tuple(outcomes), tuple(discovery_evaluations),
        rid_run, int(random_seed), episode.partition_audit, usage,
    )


__all__ = [
    "MethodOutcome",
    "StructuralEpisode",
    "StructuralEpisodeResult",
    "run_matched_structural_episode",
]
