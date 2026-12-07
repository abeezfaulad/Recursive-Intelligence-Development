"""Descriptive multi-seed aggregation for matched structural episodes.

Seeds are repeated algorithmic runs, not independent data clusters. The
aggregator averages seed-level paired differences within each episode before
cluster-level aggregation and resampling.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from numbers import Integral
from typing import Mapping, Sequence


def aggregate_structural_episode_runs(
    results: Sequence[object],
    *,
    cluster_ids: Mapping[str, str],
    baseline_method: str = "no_change",
    bootstrap_replicates: int = 2000,
    confidence_level: float = 0.95,
    random_seed: int = 2026,
) -> dict:
    """Aggregate matched episode runs without treating seeds as independent.

    Query-loss differences are defined as baseline loss minus comparison
    method loss, so positive values favor the comparison method. For each
    episode, available paired seed differences are averaged first. Those
    episode-level values are then summarized both observation-weighted and
    equal-cluster-weighted. The selected-only comparison is conditional on both
    methods selecting; the unconditional comparison assigns an abstention the
    no-change fallback (zero gain). Percentile cluster bootstraps are descriptive,
    not universally calibrated confirmatory intervals.

    cluster_ids must map every episode_id to its independently sampled cluster
    (for example, a scaffold family). The caller is responsible for choosing
    scientifically valid independent clusters and for preregistering the
    estimand and inference method.
    """
    if not results:
        raise ValueError("results must contain at least one episode run")
    if not isinstance(cluster_ids, Mapping):
        raise TypeError("cluster_ids must map episode IDs to cluster IDs")
    if not isinstance(baseline_method, str) or not baseline_method.strip():
        raise ValueError("baseline_method must be a non-empty string")
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, Integral) or bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be a positive integer")
    if not math.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between zero and one")
    if isinstance(random_seed, bool) or not isinstance(random_seed, Integral) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer")

    episode_seed: dict[tuple[str, int], dict[str, object]] = {}
    episode_clusters: dict[str, str] = {}
    methods: set[str] | None = None

    for result in results:
        episode_id = getattr(result, "episode_id", None)
        seed = getattr(result, "random_seed", None)
        outcomes = getattr(result, "outcomes", None)
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("each result must have a non-empty episode_id")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("each result must have a non-negative integer random_seed")
        if episode_id not in cluster_ids:
            raise ValueError(f"missing independent cluster ID for episode {episode_id!r}")
        cluster = cluster_ids[episode_id]
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("cluster IDs must be non-empty strings")
        if episode_id in episode_clusters and episode_clusters[episode_id] != cluster:
            raise ValueError("an episode cannot belong to multiple clusters")
        episode_clusters[episode_id] = cluster

        key = (episode_id, int(seed))
        if key in episode_seed:
            raise ValueError("duplicate episode_id/random_seed result")
        if not isinstance(outcomes, (tuple, list)) or not outcomes:
            raise ValueError("each result must contain method outcomes")

        current: dict[str, object] = {}
        for outcome in outcomes:
            method = getattr(outcome, "method", None)
            abstained = getattr(outcome, "abstained", None)
            query_loss = getattr(outcome, "query_loss", None)
            if not isinstance(method, str) or not method.strip():
                raise ValueError("each outcome must have a non-empty method")
            if method in current:
                raise ValueError("each method may appear only once per episode run")
            if not isinstance(abstained, bool):
                raise ValueError("outcome abstained field must be boolean")
            if abstained:
                if query_loss is not None:
                    raise ValueError("abstained outcomes must not contain query_loss")
            else:
                if query_loss is None or not math.isfinite(float(query_loss)):
                    raise ValueError("selected outcomes must contain a finite query_loss")
            current[method] = outcome
        current_methods = set(current)
        if methods is None:
            methods = current_methods
        elif current_methods != methods:
            raise ValueError("all episode runs must contain the same policy methods")
        if baseline_method not in current:
            raise ValueError(f"baseline method {baseline_method!r} is missing")
        episode_seed[key] = current

    assert methods is not None
    episodes = sorted(episode_clusters)
    seeds_by_episode: dict[str, list[int]] = defaultdict(list)
    for episode_id, seed in episode_seed:
        seeds_by_episode[episode_id].append(seed)
    for values in seeds_by_episode.values():
        values.sort()

    method_summary = {}
    for method in sorted(methods):
        selected_losses: dict[str, list[float]] = defaultdict(list)
        selected_runs = abstained_runs = 0
        total_runs = len(episode_seed)
        for (episode_id, _), outcomes in episode_seed.items():
            outcome = outcomes[method]
            if outcome.abstained:
                abstained_runs += 1
            else:
                selected_runs += 1
                selected_losses[episode_id].append(float(outcome.query_loss))
        episode_means = {
            episode_id: sum(values) / len(values)
            for episode_id, values in selected_losses.items() if values
        }
        unconditional_losses: dict[str, list[float]] = defaultdict(list)
        for (episode_id, _), outcomes in episode_seed.items():
            baseline_outcome = outcomes[baseline_method]
            if baseline_outcome.abstained:
                raise ValueError("baseline method must provide a query loss for abstention fallback")
            method_outcome = outcomes[method]
            fallback_loss = (
                float(baseline_outcome.query_loss)
                if method_outcome.abstained else float(method_outcome.query_loss)
            )
            unconditional_losses[episode_id].append(fallback_loss)
        unconditional_episode_means = {
            episode_id: sum(values) / len(values)
            for episode_id, values in unconditional_losses.items()
        }
        method_summary[method] = {
            "episode_count": len(episodes),
            "selected_episode_count": len(episode_means),
            "total_seed_runs": total_runs,
            "selected_seed_runs": selected_runs,
            "abstained_seed_runs": abstained_runs,
            "selection_coverage": selected_runs / total_runs,
            "seed_weighted_mean_query_loss": (
                sum(value for values in selected_losses.values() for value in values)
                / selected_runs if selected_runs else None
            ),
            "episode_weighted_mean_query_loss": (
                sum(episode_means.values()) / len(episode_means)
                if episode_means else None
            ),
            "unconditional_mean_query_loss_with_no_change_fallback": (
                sum(unconditional_episode_means.values()) / len(unconditional_episode_means)
                if unconditional_episode_means else None
            ),
        }

    comparisons = {}
    rng = random.Random(int(random_seed))
    alpha = 1.0 - confidence_level
    for method in sorted(methods - {baseline_method}):
        episode_differences: dict[str, list[float]] = defaultdict(list)
        paired_seed_count = 0
        for (episode_id, _), outcomes in episode_seed.items():
            base = outcomes[baseline_method]
            candidate = outcomes[method]
            if base.abstained or candidate.abstained:
                continue
            episode_differences[episode_id].append(
                float(base.query_loss) - float(candidate.query_loss)
            )
            paired_seed_count += 1

        episode_means = {
            episode_id: sum(values) / len(values)
            for episode_id, values in episode_differences.items() if values
        }
        by_cluster: dict[str, list[float]] = defaultdict(list)
        for episode_id, value in episode_means.items():
            by_cluster[episode_clusters[episode_id]].append(value)
        cluster_means = [
            sum(values) / len(values) for values in by_cluster.values()
        ]
        observation_mean = (
            sum(episode_means.values()) / len(episode_means)
            if episode_means else None
        )
        cluster_mean = (
            sum(cluster_means) / len(cluster_means) if cluster_means else None
        )

        interval = None
        if len(cluster_means) >= 2:
            samples = sorted(
                sum(rng.choices(cluster_means, k=len(cluster_means)))
                / len(cluster_means)
                for _ in range(int(bootstrap_replicates))
            )

            def percentile(probability: float) -> float:
                position = probability * (len(samples) - 1)
                lower = math.floor(position)
                upper = math.ceil(position)
                fraction = position - lower
                return float(
                    samples[lower] * (1.0 - fraction) + samples[upper] * fraction
                )

            interval = [percentile(alpha / 2), percentile(1 - alpha / 2)]

        # Unconditional policy estimand: an abstention executes the
        # no-change fallback and therefore contributes exactly zero gain.
        unconditional_differences: dict[str, list[float]] = defaultdict(list)
        unconditional_seed_count = 0
        for (episode_id, _), outcomes in episode_seed.items():
            base = outcomes[baseline_method]
            candidate = outcomes[method]
            if base.abstained:
                raise ValueError("baseline method must provide a query loss for fallback")
            difference = (
                0.0 if candidate.abstained
                else float(base.query_loss) - float(candidate.query_loss)
            )
            unconditional_differences[episode_id].append(difference)
            unconditional_seed_count += 1
        unconditional_episode_means = {
            episode_id: sum(values) / len(values)
            for episode_id, values in unconditional_differences.items()
        }
        unconditional_by_cluster: dict[str, list[float]] = defaultdict(list)
        for episode_id, value in unconditional_episode_means.items():
            unconditional_by_cluster[episode_clusters[episode_id]].append(value)
        unconditional_cluster_means = [
            sum(values) / len(values) for values in unconditional_by_cluster.values()
        ]
        unconditional_observation_mean = (
            sum(unconditional_episode_means.values()) / len(unconditional_episode_means)
            if unconditional_episode_means else None
        )
        unconditional_cluster_mean = (
            sum(unconditional_cluster_means) / len(unconditional_cluster_means)
            if unconditional_cluster_means else None
        )
        unconditional_interval = None
        if len(unconditional_cluster_means) >= 2:
            samples = sorted(
                sum(rng.choices(unconditional_cluster_means, k=len(unconditional_cluster_means)))
                / len(unconditional_cluster_means)
                for _ in range(int(bootstrap_replicates))
            )
            def unconditional_percentile(probability: float) -> float:
                position = probability * (len(samples) - 1)
                lower = math.floor(position)
                upper = math.ceil(position)
                fraction = position - lower
                return float(samples[lower] * (1.0 - fraction) + samples[upper] * fraction)
            unconditional_interval = [
                unconditional_percentile(alpha / 2),
                unconditional_percentile(1 - alpha / 2),
            ]

        comparisons[f"{method}_vs_{baseline_method}"] = {
            "direction": "positive favors comparison method (lower query loss)",
            "paired_episode_count": len(episode_means),
            "paired_seed_comparison_count": paired_seed_count,
            "independent_cluster_count": len(cluster_means),
            "observation_weighted_mean_gain": observation_mean,
            "equal_cluster_weighted_mean_gain": cluster_mean,
            "cluster_bootstrap_percentile_interval": interval,
            "confidence_level": confidence_level,
            "bootstrap_replicates": int(bootstrap_replicates),
            "bootstrap_interpretation": (
                "descriptive percentile cluster bootstrap; coverage is not "
                "guaranteed for arbitrary dependence or adaptive selection"
            ),
            "unconditional_seed_comparison_count": unconditional_seed_count,
            "unconditional_episode_count": len(unconditional_episode_means),
            "unconditional_observation_weighted_mean_gain": unconditional_observation_mean,
            "unconditional_equal_cluster_weighted_mean_gain": unconditional_cluster_mean,
            "unconditional_cluster_bootstrap_percentile_interval": unconditional_interval,
            "unconditional_interpretation": (
                "abstention is assigned the no-change fallback, contributing zero gain; "
                "this is the primary policy-utility view"
            ),
        }

    return {
        "episodes": len(episodes),
        "seed_runs": len(episode_seed),
        "independent_clusters": len(set(episode_clusters.values())),
        "baseline_method": baseline_method,
        "methods": method_summary,
        "paired_comparisons": comparisons,
        "aggregation": {
            "seed_handling": (
                "average paired seed differences within episode before "
                "cluster aggregation; seeds are not treated as independent clusters"
            ),
            "cluster_weighting": "equal weight per independent cluster",
            "observation_weighting": "equal weight per episode",
            "cluster_ids_supplied_by_caller": True,
        },
    }


__all__ = ["aggregate_structural_episode_runs"]
