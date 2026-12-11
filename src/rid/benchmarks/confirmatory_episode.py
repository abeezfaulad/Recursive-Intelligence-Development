"""Fail-closed entry point for confirmatory structural episodes.

This wrapper requires an explicit identity audit before the ordinary matched
runner can be used. The audit is caller-supplied evidence: it checks declared
graph/cluster IDs for cross-role overlap, but cannot independently authenticate
the IDs or prove that callback closures do not retain hidden query labels.
"""
from __future__ import annotations

from typing import Sequence

from rid.benchmarks.resource_accounting import ExecutionBudget
from rid.benchmarks.structural_episode import (
    MeasureCandidate,
    QueryEvaluator,
    StructuralEpisode,
    StructuralEpisodeResult,
    BeforeQueryEvaluation,
    run_matched_structural_episode,
)
from rid.benchmarks.episode_integrity import EpisodePartitionAudit
from rid.core.evaluation import Candidate


def run_confirmatory_structural_episode(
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
    """Run a matched episode only when a five-role identity audit is attached.

    Unlike the exploratory runner, this entry point refuses an episode without
    an EpisodePartitionAudit and refuses direct object aliasing between
    discovery, validation, query, and retention payloads. The attached audit
    must have been built by validate_episode_partition_integrity and therefore
    certifies that the *declared* graph and cluster IDs do not cross roles.

    This is a fail-closed protocol guard, not a sandbox. It cannot authenticate
    caller-provided identities, inspect arbitrary callback closures, or prevent
    a callback from reading query labels through an external reference. Use an
    independent query custodian/process for high-assurance confirmatory work.
    """
    if not isinstance(episode, StructuralEpisode):
        raise TypeError("episode must be a StructuralEpisode")
    audit = episode.partition_audit
    if audit is None:
        raise ValueError(
            "confirmatory episodes require partition_identity and a completed identity audit"
        )

    if not isinstance(audit, EpisodePartitionAudit):
        raise TypeError("partition_audit must be an EpisodePartitionAudit produced by the partition validator")
    role_payloads = {
        "support": episode.support,
        "discovery": episode.discovery,
        "validation": episode.validation,
        "query": episode.query,
        "retention": episode.retention,
    }
    roles = tuple(role_payloads)
    for index, role in enumerate(roles):
        for other in roles[index + 1:]:
            if role_payloads[role] is role_payloads[other]:
                raise ValueError(
                    f"{role} and {other} payloads must not be the same object"
                )

    # Touch every required role explicitly; a malformed/custom audit object
    # cannot silently pass by merely being non-null.
    for role in ("support", "discovery", "validation", "query", "retention"):
        partition = audit.for_role(role)
        if partition.graph_count < 1 or partition.cluster_count < 1:
            raise ValueError(f"{role} identity audit must contain graph and cluster IDs")

    return run_matched_structural_episode(
        episode,
        candidates,
        no_change_candidate_id=no_change_candidate_id,
        measure_candidate=measure_candidate,
        query_evaluator=query_evaluator,
        random_seed=random_seed,
        retention_weight=retention_weight,
        retention_budget=retention_budget,
        confidence_z=confidence_z,
        familywise_alpha=familywise_alpha,
        before_query_evaluation=before_query_evaluation,
        execution_budget=execution_budget,
    )


__all__ = ["run_confirmatory_structural_episode"]
