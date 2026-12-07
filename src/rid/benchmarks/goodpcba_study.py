"""Executable five-arm GOOD-PCBA few-shot study orchestration.

This module connects exact finite-set FLIS to matched candidate selection.
It deliberately accepts caller-owned model/data callbacks: it does not load
any dataset split and therefore cannot silently access the official test set.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from math import isfinite
from statistics import NormalDist
from typing import Any, Callable, Mapping, Sequence

from rid.core.evaluation import Candidate, CandidateEvaluation, evaluate_candidate
from rid.core.flis import FLISResult, compute_flis
from rid.benchmarks.structural_episode import StructuralEpisode


MeasureCandidate = Callable[[Candidate, Any, Any, Any], Mapping[str, Sequence[float]]]
QueryEvaluator = Callable[[Candidate, Any, Any], float]
QueryVectorEvaluator = Callable[[Candidate, Any, Any], tuple[Sequence[float], Sequence[str]]]
CoalitionLossEvaluator = Callable[[tuple[Candidate, ...], Any, Any], float]

METHODS = ("no_change", "random", "greedy", "rid_flis", "flis_ablation")


@dataclass(frozen=True)
class GoodPCBAMethodOutcome:
    method: str
    candidate_id: str | None
    query_loss: float | None
    validation_accepted: bool
    abstained: bool
    reason: str | None = None
    query_losses: tuple[float, ...] | None = None
    query_cluster_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GoodPCBAStudyEpisodeResult:
    episode_id: str
    outcomes: tuple[GoodPCBAMethodOutcome, ...]
    discovery_evaluations: tuple[CandidateEvaluation, ...]
    validation_evaluations: tuple[CandidateEvaluation, ...]
    validation_samples: tuple[tuple[str, Mapping[str, Any]], ...]
    selected_candidates: tuple[tuple[str, Candidate | None], ...]
    flis: FLISResult
    random_seed: int
    coalition_evaluations: int

    def outcome(self, method: str) -> GoodPCBAMethodOutcome:
        for item in self.outcomes:
            if item.method == method:
                return item
        raise KeyError(method)


def _validated_samples(result: Mapping[str, Sequence[float]], candidate_id: str):
    required = {"future_gains", "old_task_damages"}
    optional = {"old_task_damage_cluster_ids"}
    if not isinstance(result, Mapping) or not required <= set(result) or not set(result) <= required | optional:
        raise ValueError(
            f"{candidate_id}: measurement must contain future_gains and old_task_damages "
            "and may include old_task_damage_cluster_ids"
        )
    normalized: dict[str, Any] = {}
    for key in ("future_gains", "old_task_damages"):
        values = tuple(float(value) for value in result[key])
        if len(values) < 2 or not all(isfinite(value) for value in values):
            raise ValueError(f"{candidate_id}: {key} needs at least two finite observations")
        normalized[key] = values
    if "old_task_damage_cluster_ids" in result:
        clusters = tuple(str(value) for value in result["old_task_damage_cluster_ids"])
        if len(clusters) != len(normalized["old_task_damages"]):
            raise ValueError(f"{candidate_id}: retention cluster IDs must align with damage samples")
        if len(set(clusters)) != len(clusters) or len(clusters) < 2:
            raise ValueError(f"{candidate_id}: retention cluster IDs must be unique and contain at least two clusters")
        normalized["old_task_damage_cluster_ids"] = clusters
    return normalized


def _flis_scores(result: FLISResult):
    """Return exact Shapley allocations and singleton-only FLIS ablation scores."""
    shapley = {item: 0.0 for item in result.interventions}
    singleton = {}
    for coalition, interaction in result.interactions.items():
        for item in coalition:
            shapley[item] += interaction / len(coalition)
    for item in result.interventions:
        singleton[item] = result.interactions[frozenset((item,))]
    return shapley, singleton


def _coalition_flis(
    interventions: tuple[Candidate, ...],
    support: Any,
    discovery: Any,
    loss_evaluator: CoalitionLossEvaluator,
) -> FLISResult:
    """Evaluate every subset on discovery only, with a hard exact-cost cap."""
    identifiers = tuple(item.candidate_id for item in interventions)
    if len(identifiers) > 8:
        raise ValueError(
            "exact FLIS is capped at 8 intervention candidates (256 coalitions); "
            "reduce the predeclared candidate pool or use a separately validated approximation"
        )
    losses = {}
    by_id = {item.candidate_id: item for item in interventions}
    for size in range(len(identifiers) + 1):
        for subset in itertools.combinations(identifiers, size):
            coalition = frozenset(subset)
            selected = tuple(by_id[item] for item in subset)
            value = float(loss_evaluator(selected, support, discovery))
            if not isfinite(value):
                raise ValueError(f"non-finite discovery coalition loss for {sorted(subset)}")
            losses[coalition] = value
    return compute_flis(losses, identifiers)


def run_goodpcba_five_arm_episode(
    episode: StructuralEpisode,
    candidates: Sequence[Candidate],
    *,
    no_change_candidate_id: str,
    measure_candidate: MeasureCandidate,
    query_evaluator: QueryEvaluator | None = None,
    query_loss_vector_evaluator: QueryVectorEvaluator | None = None,
    coalition_loss_evaluator: CoalitionLossEvaluator,
    random_seed: int,
    retention_weight: float = 1.0,
    retention_budget: float = 0.010,
    familywise_alpha: float = 0.05,
    confidence_z: float = 1.645,
    defer_query: bool = False,
) -> GoodPCBAStudyEpisodeResult:
    """Run no-change/random/greedy/full-FLIS/FLIS-ablation on one episode.

    The episode must carry a successful graph-and-scaffold identity audit.
    Discovery measurements and all exact coalition losses use discovery only.
    Candidate policies are chosen before validation; validation is completed
    before query_evaluator is called. The function has no dataset loader and
    never opens a split itself.

    Full FLIS ranks eligible candidates by Shapley allocation of exact Möbius
    interaction terms. The ablation ranks by singleton (first-order) FLIS
    interaction only. Greedy ranks by the RID conservative net-gain score.
    Random samples uniformly from the same declared intervention candidate
    pool. Every selected intervention is independently passed through the
    same fresh validation gate. The no-change arm is the common adaptation
    baseline.

    coalition_loss_evaluator must apply each coalition to the same discovery
    graphs and evaluate the same adapted learner/task/loss definition. It
    must use the same initial model and support examples for every coalition.
    Exact FLIS requires 2**k evaluations and is capped at k=8 here.
    """
    if not isinstance(episode, StructuralEpisode):
        raise TypeError("episode must be a StructuralEpisode")
    if not isinstance(defer_query, bool):
        raise TypeError("defer_query must be a boolean")
    if episode.partition_audit is None:
        raise ValueError("a verified partition_identity audit is required")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")
    if not 0 < familywise_alpha < 1:
        raise ValueError("familywise_alpha must be between zero and one")
    if not isfinite(float(retention_weight)) or retention_weight < 0:
        raise ValueError("retention_weight must be finite and non-negative")
    if not isfinite(float(retention_budget)) or retention_budget < 0:
        raise ValueError("retention_budget must be finite and non-negative")
    if not callable(measure_candidate):
        raise TypeError("measure_candidate must be callable")
    if query_evaluator is not None and not callable(query_evaluator):
        raise TypeError("query_evaluator must be callable")
    if query_loss_vector_evaluator is not None and not callable(query_loss_vector_evaluator):
        raise TypeError("query_loss_vector_evaluator must be callable")
    if not defer_query and query_evaluator is None and query_loss_vector_evaluator is None:
        raise ValueError("provide query_evaluator or query_loss_vector_evaluator unless defer_query=True")
    if not callable(coalition_loss_evaluator):
        raise TypeError("coalition_loss_evaluator must be callable")

    items = tuple(candidates)
    ids = [item.candidate_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate IDs must be unique")
    by_id = {item.candidate_id: item for item in items}
    if no_change_candidate_id not in by_id:
        raise ValueError("no_change_candidate_id must identify a supplied candidate")
    # Canonical order defines coalition composition when intervention transforms do not commute.
    interventions = tuple(sorted(
        (item for item in items if item.candidate_id != no_change_candidate_id),
        key=lambda item: item.candidate_id,
    ))
    if not interventions:
        raise ValueError("at least one intervention candidate is required")

    # Discovery confidence bounds are multiplicity-adjusted across candidates
    # and the two one-sided claims (future gain and retention damage).
    discovery_alpha = familywise_alpha / (2 * len(interventions))
    discovery_z = max(confidence_z, NormalDist().inv_cdf(1 - discovery_alpha))
    discovery_results = []
    for candidate in interventions:
        samples = _validated_samples(
            measure_candidate(candidate, episode.support, episode.discovery, episode.retention),
            candidate.candidate_id,
        )
        discovery_results.append(evaluate_candidate(
            candidate,
            samples["future_gains"],
            samples["old_task_damages"],
            retention_weight=retention_weight,
            retention_budget=retention_budget,
            confidence_z=discovery_z,
            confidence_alpha=discovery_alpha,
        ))
    discovery_by_id = {item.candidate.candidate_id: item for item in discovery_results}
    eligible = [item for item in discovery_results if item.accepted]

    flis = _coalition_flis(
        interventions, episode.support, episode.discovery, coalition_loss_evaluator
    )
    full_scores, singleton_scores = _flis_scores(flis)

    rng = random.Random(random_seed)
    random_pick = (eligible[rng.randrange(len(eligible))].candidate if eligible else None)
    greedy_pick = (
        min(eligible, key=lambda item: (
            -item.conservative_net_gain, item.candidate.cost, item.candidate.candidate_id
        )).candidate if eligible else None
    )
    flis_pick = (
        min(
            (item.candidate for item in eligible),
            key=lambda item: (-full_scores[item.candidate_id], item.cost, item.candidate_id),
        ) if eligible and max(full_scores[item.candidate.candidate_id]
                              for item in eligible) > 0 else None
    )
    ablation_pick = (
        min(
            (item.candidate for item in eligible),
            key=lambda item: (-singleton_scores[item.candidate_id], item.cost, item.candidate_id),
        ) if eligible and max(singleton_scores[item.candidate.candidate_id]
                              for item in eligible) > 0 else None
    )

    selections = (
        ("no_change", by_id[no_change_candidate_id]),
        ("random", random_pick),
        ("greedy", greedy_pick),
        ("rid_flis", flis_pick),
        ("flis_ablation", ablation_pick),
    )

    # Fresh validation measurements are completed before any query callback.
    validation_cache: dict[str, CandidateEvaluation] = {}
    validation_samples_cache: dict[str, Mapping[str, Any]] = {}
    validation_alpha = familywise_alpha / 2
    validation_z = max(confidence_z, NormalDist().inv_cdf(1 - validation_alpha))
    for _, candidate in selections:
        if candidate is None or candidate.candidate_id == no_change_candidate_id:
            continue
        if candidate.candidate_id in validation_cache:
            continue
        samples = _validated_samples(
            measure_candidate(candidate, episode.support, episode.validation, episode.retention),
            candidate.candidate_id,
        )
        if "old_task_damage_cluster_ids" in samples:
            expected_clusters = episode.partition_audit.for_role("retention").cluster_count
            if len(samples["old_task_damage_cluster_ids"]) != expected_clusters:
                raise ValueError("retention damage samples do not match audited scaffold cluster count")
        validation_samples_cache[candidate.candidate_id] = samples
        validation_cache[candidate.candidate_id] = evaluate_candidate(
            candidate,
            samples["future_gains"],
            samples["old_task_damages"],
            retention_weight=retention_weight,
            retention_budget=retention_budget,
            confidence_z=validation_z,
            confidence_alpha=validation_alpha,
        )

    # Query data is exposed only here, after all choices and validation gates.
    outcomes = []
    selected_candidates = []
    query_cache: dict[
        str, tuple[float, tuple[float, ...] | None, tuple[str, ...] | None]
    ] = {}
    query_cluster_reference: tuple[str, ...] | None = None
    for method, candidate in selections:
        if candidate is None:
            outcomes.append(GoodPCBAMethodOutcome(
                method, None, None, False, True, "no_candidate_passed_discovery_gate"
            ))
            selected_candidates.append((method, None))
            continue
        candidate_id = candidate.candidate_id
        if candidate_id != no_change_candidate_id:
            validation = validation_cache[candidate_id]
            if not validation.accepted:
                outcomes.append(GoodPCBAMethodOutcome(
                    method, candidate_id, None, False, True,
                    "candidate_failed_fresh_validation_gate",
                ))
                selected_candidates.append((method, None))
                continue
        selected_candidates.append((method, candidate))
        if defer_query:
            outcomes.append(GoodPCBAMethodOutcome(
                method, candidate_id, None, True, False, None
            ))
            continue
        if candidate_id not in query_cache:
            if query_loss_vector_evaluator is not None:
                raw_losses, raw_clusters = query_loss_vector_evaluator(
                    candidate, episode.support, episode.query
                )
                losses = tuple(float(value) for value in raw_losses)
                clusters = tuple(str(value) for value in raw_clusters)
                if len(losses) < 2 or len(losses) != len(clusters):
                    raise ValueError("query losses and scaffold IDs must align and contain at least two graphs")
                if not all(isfinite(value) for value in losses):
                    raise ValueError("query loss vector must contain only finite values")
                if len(set(clusters)) < 2:
                    raise ValueError("query loss vector must contain at least two scaffold clusters")
                expected_clusters = episode.partition_audit.for_role("query").cluster_count
                if len(set(clusters)) != expected_clusters:
                    raise ValueError("query scaffold IDs do not match the audited query cluster count")
                if query_cluster_reference is None:
                    query_cluster_reference = clusters
                elif clusters != query_cluster_reference:
                    raise ValueError("all policy arms must use identical query graph order and scaffold IDs")
                grouped: dict[str, list[float]] = {}
                for loss, cluster in zip(losses, clusters):
                    grouped.setdefault(cluster, []).append(loss)
                mean_loss = sum(sum(values) / len(values) for values in grouped.values()) / len(grouped)
                query_cache[candidate_id] = (mean_loss, losses, clusters)
            else:
                value = float(query_evaluator(candidate, episode.support, episode.query))
                if not isfinite(value):
                    raise ValueError("query evaluator must return one finite scalar loss")
                query_cache[candidate_id] = (value, None, None)
        mean_loss, losses, clusters = query_cache[candidate_id]
        outcomes.append(GoodPCBAMethodOutcome(
            method, candidate_id, mean_loss, True, False, None, losses, clusters
        ))

    return GoodPCBAStudyEpisodeResult(
        episode_id=episode.episode_id,
        outcomes=tuple(outcomes),
        discovery_evaluations=tuple(discovery_results),
        validation_evaluations=tuple(validation_cache.values()),
        validation_samples=tuple(validation_samples_cache.items()),
        selected_candidates=tuple(selected_candidates),
        flis=flis,
        random_seed=random_seed,
        coalition_evaluations=2 ** len(interventions),
    )



def evaluate_goodpcba_episode_queries(
    episode: StructuralEpisode,
    result: GoodPCBAStudyEpisodeResult,
    query_loss_vector_evaluator: QueryVectorEvaluator,
) -> GoodPCBAStudyEpisodeResult:
    """Finalize a deferred episode after every grid cell has passed validation.

    This function is the only grid-runner stage that receives the query
    partition. It evaluates only candidates that passed validation, caches
    duplicate candidate evaluations, and retains paired graph losses/scaffold
    IDs for inference.
    """
    from dataclasses import replace

    if not isinstance(episode, StructuralEpisode) or not isinstance(result, GoodPCBAStudyEpisodeResult):
        raise TypeError("episode and result must be the matching study objects")
    if episode.episode_id != result.episode_id:
        raise ValueError("episode_id does not match deferred study result")
    if episode.partition_audit is None:
        raise ValueError("query finalization requires a verified partition identity audit")
    if any(item.query_loss is not None for item in result.outcomes):
        raise ValueError("query results have already been finalized")
    if not callable(query_loss_vector_evaluator):
        raise TypeError("query_loss_vector_evaluator must be callable")
    selected = dict(result.selected_candidates)
    outcome_by_method = {item.method: item for item in result.outcomes}
    cache: dict[str, tuple[float, tuple[float, ...], tuple[str, ...]]] = {}
    reference_clusters = None
    finalized = []
    for method in METHODS:
        outcome = outcome_by_method[method]
        candidate = selected.get(method)
        if candidate is None:
            finalized.append(outcome)
            continue
        candidate_id = candidate.candidate_id
        if candidate_id not in cache:
            raw_losses, raw_clusters = query_loss_vector_evaluator(
                candidate, episode.support, episode.query
            )
            losses = tuple(float(value) for value in raw_losses)
            clusters = tuple(str(value) for value in raw_clusters)
            if len(losses) < 2 or len(losses) != len(clusters):
                raise ValueError("query losses and scaffold IDs must align and contain at least two graphs")
            if not all(isfinite(value) for value in losses):
                raise ValueError("query loss vector must contain only finite values")
            expected_clusters = episode.partition_audit.for_role("query").cluster_count
            if expected_clusters < 2:
                raise ValueError("query partition must contain at least two scaffold clusters")
            if len(set(clusters)) != expected_clusters:
                raise ValueError("query scaffold IDs do not match the audited query cluster count")
            if reference_clusters is None:
                reference_clusters = clusters
            elif clusters != reference_clusters:
                raise ValueError("all policy arms must use identical query graph order and scaffold IDs")
            grouped: dict[str, list[float]] = {}
            for loss, cluster in zip(losses, clusters):
                grouped.setdefault(cluster, []).append(loss)
            mean_loss = sum(sum(values) / len(values) for values in grouped.values()) / len(grouped)
            cache[candidate_id] = (mean_loss, losses, clusters)
        mean_loss, losses, clusters = cache[candidate_id]
        finalized.append(GoodPCBAMethodOutcome(
            method=outcome.method,
            candidate_id=outcome.candidate_id,
            query_loss=mean_loss,
            validation_accepted=outcome.validation_accepted,
            abstained=outcome.abstained,
            reason=outcome.reason,
            query_losses=losses,
            query_cluster_ids=clusters,
        ))
    return replace(result, outcomes=tuple(finalized))


@dataclass(frozen=True)
class GoodPCBAGridCell:
    seed: int
    support_budget: int
    result: GoodPCBAStudyEpisodeResult


@dataclass(frozen=True)
class GoodPCBAGridResult:
    seeds: tuple[int, ...]
    support_budgets: tuple[int, ...]
    cells: tuple[GoodPCBAGridCell, ...]
    total_exact_coalition_evaluations: int


def run_goodpcba_preregistered_grid(
    *,
    episode_factory: Callable[[int, int], StructuralEpisode],
    candidate_factory: Callable[[int, int], Sequence[Candidate]],
    callback_factory: Callable[[int, int], Mapping[str, Callable]],
    no_change_candidate_id: str,
    seeds: Sequence[int] = tuple(range(2026, 2036)),
    support_budgets: Sequence[int] = (256, 1024, 4096),
    max_total_coalition_evaluations: int = 2048,
    retention_weight: float = 1.0,
    retention_budget: float = 0.010,
    familywise_alpha: float = 0.05,
) -> GoodPCBAGridResult:
    """Execute the preregistered seed × support-budget grid on caller data.

    Factories are explicit dependency injection points. The candidate factory
    is called first for every cell so the complete exact-FLIS cost can be
    estimated and rejected before any episode/query partition is constructed.
    Each callback mapping must contain exactly:
      measure_candidate, query_loss_vector_evaluator, coalition_loss_evaluator.

    Every episode must carry a partition identity audit whose support graph
    count equals the requested budget. This function does not load a dataset,
    select a split, or grant access to official test data; the caller must
    supply discovery/validation-only episodes until the freeze gate is met.
    """
    if not callable(episode_factory) or not callable(candidate_factory) or not callable(callback_factory):
        raise TypeError("episode_factory, candidate_factory, and callback_factory must be callable")
    seed_values = tuple(seeds)
    budget_values = tuple(support_budgets)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be a non-empty sequence of unique integers")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seed_values):
        raise ValueError("seeds must be non-negative integers")
    if not budget_values or len(set(budget_values)) != len(budget_values):
        raise ValueError("support_budgets must be a non-empty sequence of unique integers")
    if any(isinstance(budget, bool) or not isinstance(budget, int) or budget < 1 for budget in budget_values):
        raise ValueError("support budgets must be positive integers")
    if (
        isinstance(max_total_coalition_evaluations, bool)
        or not isinstance(max_total_coalition_evaluations, int)
        or max_total_coalition_evaluations < 1
    ):
        raise ValueError("max_total_coalition_evaluations must be a positive integer")

    candidate_sets = {}
    total_coalitions = 0
    for seed in seed_values:
        for budget in budget_values:
            items = tuple(candidate_factory(seed, budget))
            ids = [item.candidate_id for item in items]
            if len(ids) != len(set(ids)) or no_change_candidate_id not in ids:
                raise ValueError(f"candidate factory returned duplicate IDs or omitted no-change for seed={seed}, budget={budget}")
            intervention_count = len(items) - 1
            if not 1 <= intervention_count <= 8:
                raise ValueError("each cell must have between 1 and 8 intervention candidates for exact FLIS")
            total_coalitions += 2 ** intervention_count
            candidate_sets[(seed, budget)] = items
    if total_coalitions > max_total_coalition_evaluations:
        raise ValueError(
            f"grid requires {total_coalitions} exact coalition evaluations, exceeding "
            f"the configured cap of {max_total_coalition_evaluations}; reduce candidate "
            "count or explicitly raise the compute cap before any episode is run"
        )

    # Preflight every episode identity before any model callback can access
    # discovery/validation/query objects or run an adaptation.
    episodes = {}
    episode_ids = set()
    fixed_partition_signatures = None
    for seed in seed_values:
        for budget in budget_values:
            episode = episode_factory(seed, budget)
            if not isinstance(episode, StructuralEpisode) or episode.partition_audit is None:
                raise ValueError("episode factory must return an audited StructuralEpisode")
            support_count = episode.partition_audit.for_role("support").graph_count
            if support_count != budget:
                raise ValueError(
                    f"support partition has {support_count} graphs, expected budget {budget}"
                )
            fixed_roles = ("discovery", "validation", "query", "retention")
            signatures = {}
            for role in fixed_roles:
                audit = episode.partition_audit.for_role(role)
                if len(audit.graph_order_sha256) != 64:
                    raise ValueError(
                        "episode partition audit lacks order-sensitive graph hashes; "
                        "rebuild it with the current episode_integrity validator"
                    )
                signatures[role] = (
                    audit.graph_identity_sha256,
                    audit.cluster_identity_sha256,
                    audit.graph_cluster_assignment_sha256,
                    audit.graph_order_sha256,
                )
            if fixed_partition_signatures is None:
                fixed_partition_signatures = signatures
            elif signatures != fixed_partition_signatures:
                raise ValueError(
                    "discovery, validation, query, and retention identities/order "
                    "must remain fixed across all seed-budget cells"
                )
            if episode.episode_id in episode_ids:
                raise ValueError("episode IDs must be unique across the grid")
            episode_ids.add(episode.episode_id)
            episodes[(seed, budget)] = episode

    pending_cells = []
    query_callbacks = {}
    for seed in seed_values:
        for budget in budget_values:
            episode = episodes[(seed, budget)]
            callbacks = callback_factory(seed, budget)
            required = {
                "measure_candidate",
                "query_loss_vector_evaluator",
                "coalition_loss_evaluator",
            }
            if not isinstance(callbacks, Mapping) or set(callbacks) != required:
                raise ValueError(f"callback_factory must return exactly {sorted(required)}")
            if not callable(callbacks["query_loss_vector_evaluator"]):
                raise TypeError("query_loss_vector_evaluator must be callable")
            result = run_goodpcba_five_arm_episode(
                episode,
                candidate_sets[(seed, budget)],
                no_change_candidate_id=no_change_candidate_id,
                measure_candidate=callbacks["measure_candidate"],
                coalition_loss_evaluator=callbacks["coalition_loss_evaluator"],
                random_seed=seed,
                retention_weight=retention_weight,
                retention_budget=retention_budget,
                familywise_alpha=familywise_alpha,
                defer_query=True,
            )
            pending_cells.append((seed, budget, result))
            query_callbacks[(seed, budget)] = callbacks["query_loss_vector_evaluator"]

    # Crucial freeze barrier: every seed-budget cell has completed discovery
    # and fresh validation before any held-out query callback is invoked.
    cells = []
    for seed, budget, result in pending_cells:
        finalized = evaluate_goodpcba_episode_queries(
            episodes[(seed, budget)], result, query_callbacks[(seed, budget)]
        )
        cells.append(GoodPCBAGridCell(seed, budget, finalized))
    return GoodPCBAGridResult(
        seeds=seed_values,
        support_budgets=budget_values,
        cells=tuple(cells),
        total_exact_coalition_evaluations=total_coalitions,
    )


def _normalize_grid_differences(cell_differences):
    normalized = []
    reference_clusters = None
    for differences, cluster_ids in cell_differences:
        values = tuple(float(value) for value in differences)
        clusters = tuple(str(value) for value in cluster_ids)
        if len(values) < 2 or len(values) != len(clusters):
            raise ValueError("each grid cell needs aligned per-graph differences and scaffold IDs")
        if not all(isfinite(value) for value in values):
            raise ValueError("grid differences must all be finite")
        grouped: dict[str, list[float]] = {}
        for value, cluster in zip(values, clusters):
            grouped.setdefault(cluster, []).append(value)
        cluster_set = tuple(sorted(grouped))
        if len(cluster_set) < 2:
            raise ValueError("each grid cell needs at least two scaffold clusters")
        if reference_clusters is None:
            reference_clusters = cluster_set
        elif cluster_set != reference_clusters:
            raise ValueError("all seed-budget cells must cover the same scaffold cluster set")
        normalized.append({key: tuple(group) for key, group in grouped.items()})
    if not normalized:
        raise ValueError("cell_differences must not be empty")
    return normalized, reference_clusters


def cluster_bootstrap_grid_mean(
    cell_differences,
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float | int | str]:
    """Bootstrap scaffold clusters while equally weighting seed-budget cells.

    Each cell contributes its graph-weighted paired mean; the point estimate
    is the equal-weight mean of those cell means. Every bootstrap replicate
    resamples the same scaffold clusters jointly across all cells, preserving
    repeated-seed dependence within a scaffold.
    """
    import numpy as np

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    grouped_cells, clusters = _normalize_grid_differences(cell_differences)
    point = float(np.mean([
        np.mean([value for values in cell.values() for value in values])
        for cell in grouped_cells
    ]))
    rng = np.random.default_rng(seed)
    cluster_array = np.asarray(clusters, dtype=object)
    estimates = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sampled = rng.choice(cluster_array, size=len(clusters), replace=True)
        cell_means = []
        for cell in grouped_cells:
            values = [value for cluster in sampled for value in cell[cluster]]
            cell_means.append(float(np.mean(values)))
        estimates[index] = float(np.mean(cell_means))
    alpha = 1.0 - confidence
    lower, upper = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": point,
        "lower": float(lower),
        "upper": float(upper),
        "confidence": confidence,
        "n_cells": len(grouped_cells),
        "n_clusters": len(clusters),
        "n_resamples": n_resamples,
        "seed": seed,
        "estimand": "equal_seed_budget_mean_of_graph_weighted_paired_differences",
        "interval": "paired_scaffold_cluster_percentile_bootstrap",
    }


def cluster_sign_flip_grid_pvalue(
    cell_differences,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided scaffold-cluster sign-flip p-value under cluster symmetry.

    The null procedure flips each scaffold's sign jointly across all cells.
    Its validity requires independent scaffold clusters and sign-exchangeable
    cluster contributions under the null; it is not distribution-free without
    those assumptions.
    """
    import numpy as np

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    grouped_cells, clusters = _normalize_grid_differences(cell_differences)
    observed = float(np.mean([
        np.mean([value for values in cell.values() for value in values])
        for cell in grouped_cells
    ]))
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(n_resamples):
        signs = dict(zip(clusters, rng.choice((-1.0, 1.0), size=len(clusters))))
        cell_means = []
        for cell in grouped_cells:
            values = [
                signs[cluster] * value
                for cluster, observations in cell.items()
                for value in observations
            ]
            cell_means.append(float(np.mean(values)))
        null_statistic = float(np.mean(cell_means))
        if abs(null_statistic) >= abs(observed):
            exceedances += 1
    return (exceedances + 1) / (n_resamples + 1)


def analyze_goodpcba_grid(
    grid: GoodPCBAGridResult,
    *,
    primary_method: str = "rid_flis",
    secondary_methods: Sequence[str] = ("random", "greedy", "flis_ablation"),
    n_resamples: int = 10_000,
    seed: int = 0,
    retention_margin: float = 0.010,
) -> dict[str, Any]:
    """Analyze paired query outcomes and the preregistered ID-retention gate.

    Positive differences are no-change BCE minus the compared method BCE, so
    positive values favor the intervention. The primary CI is scaffold-
    clustered and seed-budget cells are equally weighted. Secondary p-values
    use the cluster sign-flip test and are Holm-adjusted across the declared
    three-control family. Any abstention makes that comparison incomplete.
    """
    if not isinstance(grid, GoodPCBAGridResult):
        raise TypeError("grid must be a GoodPCBAGridResult")
    methods = (primary_method, *tuple(secondary_methods))
    if len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError("comparison methods must be unique known study arms")
    if primary_method == "no_change" or "no_change" in secondary_methods:
        raise ValueError("no_change is the reference arm, not a comparison arm")
    if not isfinite(float(retention_margin)) or retention_margin < 0:
        raise ValueError("retention_margin must be finite and non-negative")

    coverage = {}
    comparisons = {}
    raw_secondary_p = {}
    for method in methods:
        cell_differences = []
        missing_cells = []
        for cell in grid.cells:
            reference = cell.result.outcome("no_change")
            treatment = cell.result.outcome(method)
            if (
                reference.query_losses is None
                or treatment.query_losses is None
                or reference.query_cluster_ids is None
                or treatment.query_cluster_ids is None
            ):
                missing_cells.append(f"{cell.seed}:{cell.support_budget}")
                continue
            if reference.query_cluster_ids != treatment.query_cluster_ids:
                raise ValueError("paired methods have different query graph/scaffold order")
            differences = tuple(
                baseline - candidate
                for baseline, candidate in zip(reference.query_losses, treatment.query_losses)
            )
            cell_differences.append((differences, reference.query_cluster_ids))
        coverage[method] = {
            "evaluated_cells": len(grid.cells) - len(missing_cells),
            "total_cells": len(grid.cells),
            "abstained_or_missing_cells": tuple(missing_cells),
        }
        if missing_cells:
            comparisons[method] = {
                "status": "incomplete_due_to_abstention",
                "missing_cells": tuple(missing_cells),
            }
            if method in secondary_methods:
                raw_secondary_p[method] = 1.0
            continue
        interval = cluster_bootstrap_grid_mean(
            cell_differences, n_resamples=n_resamples, seed=seed
        )
        p_value = cluster_sign_flip_grid_pvalue(
            cell_differences, n_resamples=n_resamples, seed=seed + 1
        )
        comparisons[method] = {
            "status": "complete",
            "cluster_bootstrap": interval,
            "cluster_sign_flip_p_value": p_value,
            "positive_estimate_favors_method": True,
        }
        if method in secondary_methods:
            raw_secondary_p[method] = p_value

    adjusted = holm_adjust(raw_secondary_p) if raw_secondary_p else {}
    for method, value in adjusted.items():
        if comparisons[method]["status"] == "complete":
            comparisons[method]["holm_adjusted_p_value"] = value
        else:
            comparisons[method]["holm_adjusted_p_value"] = value

    primary = comparisons.get(primary_method, {})
    primary_pass = (
        primary.get("status") == "complete"
        and primary["cluster_bootstrap"]["lower"] > 0
    )

    retention_cells = []
    missing_retention_cells = []
    for cell in grid.cells:
        selected = cell.result.outcome(primary_method)
        if selected.candidate_id is None:
            missing_retention_cells.append(f"{cell.seed}:{cell.support_budget}")
            continue
        sample_map = dict(cell.result.validation_samples)
        samples = sample_map.get(selected.candidate_id)
        if samples is None or "old_task_damage_cluster_ids" not in samples:
            missing_retention_cells.append(f"{cell.seed}:{cell.support_budget}")
            continue
        retention_cells.append((
            samples["old_task_damages"],
            samples["old_task_damage_cluster_ids"],
        ))
    if missing_retention_cells:
        retention_analysis = {
            "status": "incomplete_due_to_abstention_or_missing_cluster_ids",
            "missing_cells": tuple(missing_retention_cells),
            "margin": retention_margin,
            "noninferiority_passed": False,
        }
    else:
        retention_interval = cluster_bootstrap_grid_mean(
            retention_cells, n_resamples=n_resamples, seed=seed + 2
        )
        retention_analysis = {
            "status": "complete",
            "cluster_bootstrap": retention_interval,
            "margin": retention_margin,
            "noninferiority_passed": retention_interval["upper"] <= retention_margin,
            "estimand": "RID_selected_minus_no_change_ID_retention_masked_BCE",
        }
    overall_gates_passed = (
        bool(primary_pass)
        and retention_analysis["status"] == "complete"
        and retention_analysis["noninferiority_passed"]
    )
    return {
        "primary_method": primary_method,
        "primary_hypothesis_passed": bool(primary_pass),
        "retention_gate": retention_analysis,
        "statistical_gates_passed": bool(overall_gates_passed),
        "coverage": coverage,
        "comparisons": comparisons,
        "holm_adjusted_secondary_p_values": adjusted,
        "interpretation": (
            "positive differences favor the compared intervention; this analysis "
            "does not replace the preregistered retention and data-integrity gates"
        ),
        "limitations": (
            "cluster bootstrap and sign-flip inference require the declared scaffold "
            "clusters to be independent sampling units; sign-flip p-values additionally "
            "require sign-exchangeability under the null"
        ),
    }

def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a predeclared finite family."""
    if not isinstance(p_values, Mapping) or not p_values:
        raise ValueError("p_values must be a non-empty mapping")
    values = {}
    for name, raw in p_values.items():
        value = float(raw)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("p-value names must be non-empty strings")
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("p-values must be finite values in [0, 1]")
        values[name] = value
    ordered = sorted(values, key=lambda name: (values[name], name))
    m = len(ordered)
    adjusted = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * values[name]))
        adjusted[name] = running
    return adjusted


__all__ = [
    "GoodPCBAMethodOutcome",
    "GoodPCBAStudyEpisodeResult",
    "cluster_bootstrap_grid_mean",
    "cluster_sign_flip_grid_pvalue",
    "analyze_goodpcba_grid",
    "GoodPCBAGridCell",
    "GoodPCBAGridResult",
    "METHODS",
    "holm_adjust",
    "run_goodpcba_five_arm_episode",
    "evaluate_goodpcba_episode_queries",
    "run_goodpcba_preregistered_grid",
]
