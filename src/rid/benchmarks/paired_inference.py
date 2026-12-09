"""Cluster-aware paired inference helpers for RID research benchmarks.

The bootstrap resamples independent clusters, not individual observations.
It is descriptive and does not repair leakage, confounding, a misspecified
estimand, or too few independent clusters.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Literal, Sequence

import numpy as np

Weighting = Literal["observation", "cluster"]


def cluster_bootstrap_mean(
    differences: Sequence[float],
    cluster_ids: Sequence[Hashable],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    family_size: int = 1,
    weighting: Weighting = "observation",
) -> dict[str, float | int | str]:
    """Estimate a paired mean difference with a percentile cluster bootstrap.

    Each observation is a paired RID-minus-control outcome. All observations
    belonging to a sampled cluster travel together. Clusters are sampled with
    replacement. weighting="observation" estimates the mean over observations
    (larger clusters contribute more); weighting="cluster" first averages
    within each cluster and then gives each cluster equal weight. The bootstrap
    replicate uses the same estimand as the point estimate. family_size applies
    a Bonferroni interval adjustment.
    """
    values = np.asarray(differences, dtype=float).reshape(-1)
    ids = list(cluster_ids)
    if values.size == 0:
        raise ValueError("differences must not be empty")
    if len(ids) != values.size:
        raise ValueError("cluster_ids and differences must have equal length")
    if not np.all(np.isfinite(values)):
        raise ValueError("differences must all be finite")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(n_resamples, bool) or int(n_resamples) != n_resamples or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(family_size, bool) or int(family_size) != family_size or family_size < 1:
        raise ValueError("family_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if weighting not in ("observation", "cluster"):
        raise ValueError("weighting must be 'observation' or 'cluster'")

    groups: dict[Hashable, list[float]] = defaultdict(list)
    for cluster, value in zip(ids, values):
        try:
            groups[cluster].append(float(value))
        except TypeError as exc:
            raise ValueError("cluster identifiers must be hashable") from exc
    cluster_values = [np.asarray(group, dtype=float) for group in groups.values()]
    n_clusters = len(cluster_values)
    if n_clusters < 2:
        raise ValueError("at least two independent clusters are required")

    if weighting == "observation":
        point = float(values.mean())
    else:
        point = float(np.mean([group.mean() for group in cluster_values]))

    rng = np.random.default_rng(int(seed))
    estimates = np.empty(int(n_resamples), dtype=float)
    for b in range(int(n_resamples)):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        sampled_groups = [cluster_values[i] for i in sampled]
        if weighting == "observation":
            numerator = sum(float(group.sum()) for group in sampled_groups)
            denominator = sum(int(group.size) for group in sampled_groups)
            estimates[b] = numerator / denominator
        else:
            estimates[b] = float(np.mean([group.mean() for group in sampled_groups]))

    alpha = (1.0 - confidence) / int(family_size)
    lower, upper = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    warning = (
        "Few independent clusters: interval may be unstable; increase the "
        "number of independent clusters and inspect cluster-level results."
        if n_clusters < 20 else
        "Percentile cluster-bootstrap interval; verify coverage for the study design."
    )
    estimand = (
        "observation_weighted_mean_paired_difference_rid_minus_control"
        if weighting == "observation"
        else "cluster_weighted_mean_of_cluster_paired_differences_rid_minus_control"
    )
    return {
        "estimand": estimand,
        "weighting": weighting,
        "estimate": point,
        "lower": float(lower),
        "upper": float(upper),
        "confidence": float(confidence),
        "family_size": int(family_size),
        "n_observations": int(values.size),
        "n_clusters": int(n_clusters),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "interval": "percentile_cluster_bootstrap_bonferroni",
        "interpretation": "negative values favor RID; positive values favor control",
        "warning": warning,
    }


def paired_cluster_report(
    rid_losses: Sequence[float],
    control_losses: Sequence[float],
    cluster_ids: Sequence[Hashable],
    **bootstrap_options,
) -> dict[str, float | int | str]:
    """Report the paired RID-minus-control query-loss difference."""
    rid = np.asarray(rid_losses, dtype=float).reshape(-1)
    control = np.asarray(control_losses, dtype=float).reshape(-1)
    if rid.shape != control.shape:
        raise ValueError("rid_losses and control_losses must have equal lengths")
    if not np.all(np.isfinite(rid)) or not np.all(np.isfinite(control)):
        raise ValueError("loss values must all be finite")
    return cluster_bootstrap_mean(rid - control, cluster_ids, **bootstrap_options)


def bounded_cluster_hoeffding(
    differences: Sequence[float],
    cluster_ids: Sequence[Hashable],
    *,
    absolute_bound: float,
    confidence: float = 0.95,
    family_size: int = 1,
) -> dict[str, float | int | str]:
    """Distribution-free simultaneous Hoeffding interval over independent clusters.

    Inputs must be one paired outcome per graph/observation, already clipped or
    otherwise justified to lie in [-absolute_bound, absolute_bound]. The method
    first averages observations within each independent cluster, then gives
    each cluster equal weight. It does not make correlated clusters independent;
    the caller must justify the cluster sampling design.
    """
    import math

    values = np.asarray(differences, dtype=float).reshape(-1)
    ids = list(cluster_ids)
    if values.size == 0 or len(ids) != values.size:
        raise ValueError("differences and cluster_ids must be non-empty and aligned")
    if not np.all(np.isfinite(values)):
        raise ValueError("differences must be finite")
    if not np.isfinite(absolute_bound) or absolute_bound <= 0:
        raise ValueError("absolute_bound must be finite and positive")
    if np.any(np.abs(values) > absolute_bound + 1e-12):
        raise ValueError("differences exceed the declared absolute_bound")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(family_size, bool) or int(family_size) != family_size or family_size < 1:
        raise ValueError("family_size must be a positive integer")

    groups: dict[Hashable, list[float]] = defaultdict(list)
    for value, cluster in zip(values, ids):
        try:
            groups[cluster].append(float(value))
        except TypeError as exc:
            raise ValueError("cluster identifiers must be hashable") from exc
    cluster_means = np.asarray(
        [float(np.mean(group)) for group in groups.values()], dtype=float
    )
    n = int(cluster_means.size)
    if n < 2:
        raise ValueError("at least two independent clusters are required")

    alpha = (1.0 - confidence) / int(family_size)
    radius = 2.0 * absolute_bound * math.sqrt(
        math.log(2.0 / alpha) / (2.0 * n)
    )
    estimate = float(cluster_means.mean())
    return {
        "estimand": "equal_cluster_weighted_mean_paired_difference",
        "estimate": estimate,
        "lower": max(-2.0 * absolute_bound, estimate - radius),
        "upper": min(2.0 * absolute_bound, estimate + radius),
        "radius": radius,
        "confidence": float(confidence),
        "family_size": int(family_size),
        "n_clusters": n,
        "n_observations": int(values.size),
        "absolute_bound": float(absolute_bound),
        "interval": "two_sided_cluster_level_hoeffding_bonferroni",
        "assumption": "independent clusters; each cluster mean lies in [-absolute_bound, absolute_bound]",
        "warning": "Coverage is conditional on the declared independent-cluster sampling design and valid outcome bound.",
    }
