"""Cluster-aware paired inference helpers for RID research benchmarks.

The bootstrap resamples independent clusters, not individual observations.
It is descriptive and does not repair leakage, confounding, a misspecified
estimand, or too few independent clusters.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Sequence

import numpy as np


def cluster_bootstrap_mean(
    differences: Sequence[float],
    cluster_ids: Sequence[Hashable],
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    family_size: int = 1,
) -> dict[str, float | int | str]:
    """Estimate a paired mean difference with a percentile cluster bootstrap.

    Each observation is a paired RID-minus-control outcome. All observations
    belonging to a sampled cluster travel together. Clusters are sampled with
    replacement; each replicate is the observation-weighted mean over sampled
    clusters. family_size applies a Bonferroni interval adjustment.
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

    rng = np.random.default_rng(seed)
    estimates = np.empty(int(n_resamples), dtype=float)
    for b in range(int(n_resamples)):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        numerator = sum(float(cluster_values[i].sum()) for i in sampled)
        denominator = sum(int(cluster_values[i].size) for i in sampled)
        estimates[b] = numerator / denominator

    alpha = (1.0 - confidence) / int(family_size)
    lower, upper = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    point = float(values.mean())
    warning = (
        "Few independent clusters: interval may be unstable; increase the "
        "number of independent clusters and inspect cluster-level results."
        if n_clusters < 20 else
        "Percentile cluster-bootstrap interval; verify coverage for the study design."
    )
    return {
        "estimand": "observation_weighted_mean_paired_difference_rid_minus_control",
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
