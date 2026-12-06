"""Paired GOOD-PCBA callbacks for the matched RID structural episode runner.

The factory fixes model initialization and random seeds across baseline and
candidate adaptation. Dataset/task definitions, adaptation budget, graph
transformation family, and evaluation losses remain caller-supplied.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from rid.core.evaluation import Candidate
from rid.benchmarks.goodpcba_interventions import apply_goodpcba_candidate


AdaptFunction = Callable[[Any, Any], Any | None]
LossFunction = Callable[[Any, Any], Sequence[float] | np.ndarray]
TransformFunction = Callable[[Candidate, Any], Any]


@dataclass(frozen=True)
class GraphInterventionAudit:
    sequence_index: int
    candidate_id: str
    partition_role: str
    graph_index: int
    intervention_sha256: str
    before_graph_sha256: str
    after_graph_sha256: str
    added_relationships: int
    removed_relationships: int
    updated_relationships: int


def _model_digest(model: Any) -> str:
    try:
        import torch
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc
    if not callable(getattr(model, "state_dict", None)):
        raise TypeError("initial_model must expose state_dict()")
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _seeded(seed: int):
    """Temporarily seed Python, NumPy, and Torch; restore caller RNG states."""
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _clone(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception as exc:
        raise TypeError("episode partitions must be safely deepcopy-able") from exc


def _default_transform(
    candidate: Candidate,
    partition: Any,
    no_change_id: str,
    *,
    partition_role: str,
    audit_sink: list[GraphInterventionAudit],
) -> Any:
    if candidate.candidate_id == no_change_id:
        return _clone(partition)

    pending_audits: list[GraphInterventionAudit] = []

    def apply_one(graph: Any, graph_index: int) -> Any:
        edited, audit = apply_goodpcba_candidate(graph, candidate)
        pending_audits.append(GraphInterventionAudit(
            sequence_index=-1,
            candidate_id=audit.candidate_id,
            partition_role=partition_role,
            graph_index=graph_index,
            intervention_sha256=audit.intervention_hash,
            before_graph_sha256=audit.before_hash,
            after_graph_sha256=audit.after_hash,
            added_relationships=audit.added,
            removed_relationships=audit.removed,
            updated_relationships=audit.updated,
        ))
        return edited

    def commit_audits() -> None:
        for record in pending_audits:
            audit_sink.append(GraphInterventionAudit(
                sequence_index=len(audit_sink),
                candidate_id=record.candidate_id,
                partition_role=record.partition_role,
                graph_index=record.graph_index,
                intervention_sha256=record.intervention_sha256,
                before_graph_sha256=record.before_graph_sha256,
                after_graph_sha256=record.after_graph_sha256,
                added_relationships=record.added_relationships,
                removed_relationships=record.removed_relationships,
                updated_relationships=record.updated_relationships,
            ))
    try:
        from torch_geometric.data import Batch, Data
    except ImportError as exc:
        raise ImportError('Install optional dependencies with "ridpy[gnn]".') from exc

    if isinstance(partition, Batch):
        graphs = partition.to_data_list()
        edited = [apply_one(graph, index) for index, graph in enumerate(graphs)]
        result = Batch.from_data_list(edited)
        commit_audits()
        return result
    if isinstance(partition, Data):
        result = apply_one(partition, 0)
        commit_audits()
        return result
    if isinstance(partition, (tuple, list)):
        edited = [apply_one(graph, index) for index, graph in enumerate(partition)]
        commit_audits()
        return tuple(edited) if isinstance(partition, tuple) else edited
    raise TypeError(
        "default transform expects a PyG Data, Batch, or sequence of Data; "
        "supply transform_fn for other partition types"
    )


def _loss_vector(values: Any, name: str, *, minimum: int = 2) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size < minimum or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a 1D array of at least {minimum} finite losses")
    return result


@dataclass(frozen=True)
class GoodPCBACallbacks:
    measure_candidate: Callable[[Candidate, Any, Any, Any], Mapping[str, Sequence[float]]]
    query_evaluator: Callable[[Candidate, Any, Any], float]
    initial_model_sha256: str
    random_seed: int
    no_change_candidate_id: str
    get_intervention_audits: Callable[[], tuple[GraphInterventionAudit, ...]]


def make_goodpcba_episode_callbacks(
    initial_model: Any,
    *,
    no_change_candidate_id: str,
    adapt_fn: AdaptFunction,
    evaluate_losses_fn: LossFunction,
    random_seed: int = 2026,
    transform_fn: TransformFunction | None = None,
) -> GoodPCBACallbacks:
    """Build callbacks accepted by run_matched_structural_episode.

    measure_candidate compares a no-change adapted learner against a candidate
    adapted learner, both copied from the exact same initial model and seeded
    identically. Future gain is baseline future loss minus candidate future
    loss. Old-task damage is candidate retention loss minus baseline retention
    loss. Baseline/candidate losses are paired within each partition; the
    future and retention partitions are distinct and may have different sizes.

    Candidate transformations are applied to support and future partitions;
    retention is evaluated on the unchanged old-task representation. Query
    transformation/evaluation is isolated in query_evaluator, which the
    episode runner must call only after selection and validation are complete.

    The caller owns the episode population, partitions, intervention family,
    adaptation algorithm/budget, chemical validity constraints, and loss
    definition. This helper cannot prove that caller callbacks are leakage-free.
    """
    if not isinstance(no_change_candidate_id, str) or not no_change_candidate_id.strip():
        raise ValueError("no_change_candidate_id must be a non-empty string")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    if not callable(adapt_fn) or not callable(evaluate_losses_fn):
        raise TypeError("adapt_fn and evaluate_losses_fn must be callable")
    if transform_fn is not None and not callable(transform_fn):
        raise TypeError("transform_fn must be callable")
    frozen_initial_model = _clone(initial_model)
    initial_digest = _model_digest(frozen_initial_model)
    seed = int(random_seed)
    audit_sink: list[GraphInterventionAudit] = []

    def transform(candidate: Candidate, partition: Any, role: str) -> Any:
        if candidate.candidate_id == no_change_candidate_id:
            return _clone(partition)
        source = _clone(partition)
        if transform_fn is not None:
            return transform_fn(candidate, source)
        return _default_transform(
            candidate, source, no_change_candidate_id,
            partition_role=role, audit_sink=audit_sink,
        )

    def adapted(candidate: Candidate, support: Any):
        model = _clone(frozen_initial_model)
        with _seeded(seed):
            result = adapt_fn(model, transform(candidate, support, "support"))
        return model if result is None else result

    def measure_candidate(
        candidate: Candidate, support: Any, future_partition: Any, retention: Any
    ) -> Mapping[str, Sequence[float]]:
        baseline = adapted(
            Candidate(no_change_candidate_id, "no-change control"), support
        )
        changed = adapted(candidate, support)
        baseline_future = _loss_vector(
            evaluate_losses_fn(baseline, _clone(future_partition)),
            "baseline future losses",
        )
        candidate_future = _loss_vector(
            evaluate_losses_fn(changed, transform(candidate, future_partition, "future")),
            "candidate future losses",
        )
        baseline_retention = _loss_vector(
            evaluate_losses_fn(baseline, _clone(retention)),
            "baseline retention losses",
        )
        candidate_retention = _loss_vector(
            evaluate_losses_fn(changed, _clone(retention)),
            "candidate retention losses",
        )
        if baseline_future.shape != candidate_future.shape:
            raise ValueError("baseline and candidate future losses must be paired")
        if baseline_retention.shape != candidate_retention.shape:
            raise ValueError("baseline and candidate retention losses must be paired")
        if baseline_future.size != baseline_retention.size:
            raise ValueError(
                "future and retention partitions must have equal paired observation counts"
            )
        return {
            "future_gains": (baseline_future - candidate_future).tolist(),
            "old_task_damages": (
                candidate_retention - baseline_retention
            ).tolist(),
        }

    def query_evaluator(candidate: Candidate, support: Any, query: Any) -> float:
        model = adapted(candidate, support)
        losses = _loss_vector(
            evaluate_losses_fn(model, transform(candidate, query, "query")),
            "query losses",
            minimum=1,
        )
        return float(losses.mean())

    def get_intervention_audits() -> tuple[GraphInterventionAudit, ...]:
        return tuple(audit_sink)

    return GoodPCBACallbacks(
        measure_candidate=measure_candidate,
        query_evaluator=query_evaluator,
        initial_model_sha256=initial_digest,
        random_seed=seed,
        no_change_candidate_id=no_change_candidate_id,
        get_intervention_audits=get_intervention_audits,
    )


__all__ = [
    "GoodPCBACallbacks",
    "GraphInterventionAudit",
    "make_goodpcba_episode_callbacks",
]
