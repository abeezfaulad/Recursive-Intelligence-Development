"""Simulation-based calibration checks for cluster-bootstrap inference.

The built-in generator is a simple independent-cluster random-effects model.
It is a design diagnostic, not a guarantee that the bootstrap is calibrated
for arbitrary data-generating processes.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from rid.benchmarks.paired_inference import cluster_bootstrap_mean

Weighting = Literal["observation", "cluster"]


def simulate_cluster_bootstrap_calibration(
    *,
    n_simulations: int = 500,
    n_clusters: int = 30,
    cluster_sizes: int | Sequence[int] = 3,
    true_effect: float = 0.0,
    cluster_sd: float = 0.5,
    within_cluster_sd: float = 0.5,
    confidence: float = 0.95,
    n_resamples: int = 1_000,
    seed: int = 2026,
    family_size: int = 1,
    weighting: Weighting = "cluster",
) -> dict[str, float | int | str | None]:
    """Estimate interval coverage and zero-exclusion rate under a simple model.

    Each simulated study draws independent cluster effects from
    Normal(true_effect, cluster_sd**2), then observation noise within each
    cluster from Normal(0, within_cluster_sd**2). The same fixed cluster-size
    pattern is used in every simulated study.

    Coverage is the fraction of intervals containing true_effect. The
    zero-exclusion rate is the fraction of intervals that exclude zero; it is
    an empirical type-I error estimate when true_effect is zero and an
    empirical power estimate otherwise. Monte Carlo uncertainty is reported
    for coverage. Results apply only to this simulation model and settings.
    """
    if isinstance(n_simulations, bool) or not isinstance(n_simulations, (int, np.integer)) or n_simulations < 20:
        raise ValueError("n_simulations must be an integer >= 20")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2:
        raise ValueError("n_clusters must be an integer >= 2")
    if isinstance(cluster_sizes, (int, np.integer)) and not isinstance(cluster_sizes, bool):
        sizes = [int(cluster_sizes)] * int(n_clusters)
    else:
        try:
            raw_sizes = list(cluster_sizes)
        except TypeError as exc:
            raise ValueError("cluster_sizes must be a positive integer or a sequence") from exc
        if len(raw_sizes) != int(n_clusters):
            raise ValueError("cluster_sizes must contain one size per cluster")
        sizes = []
        for size in raw_sizes:
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
                raise ValueError("every cluster size must be a positive integer")
            sizes.append(int(size))
    if any(size < 1 for size in sizes):
        raise ValueError("cluster size must be positive")

    for value, name in (
        (true_effect, "true_effect"),
        (cluster_sd, "cluster_sd"),
        (within_cluster_sd, "within_cluster_sd"),
        (confidence, "confidence"),
    ):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if cluster_sd < 0 or within_cluster_sd < 0:
        raise ValueError("standard deviations must be non-negative")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(family_size, bool) or not isinstance(family_size, (int, np.integer)) or family_size < 1:
        raise ValueError("family_size must be a positive integer")
    if weighting not in ("observation", "cluster"):
        raise ValueError("weighting must be 'observation' or 'cluster'")

    rng = np.random.default_rng(int(seed))
    cluster_ids = [cluster for cluster, size in enumerate(sizes) for _ in range(size)]
    covered = 0
    excludes_zero = 0
    estimates = np.empty(int(n_simulations), dtype=float)

    for simulation in range(int(n_simulations)):
        effects = rng.normal(float(true_effect), float(cluster_sd), size=int(n_clusters))
        observations = np.concatenate([
            effects[index] + rng.normal(0.0, float(within_cluster_sd), size=size)
            for index, size in enumerate(sizes)
        ])
        report = cluster_bootstrap_mean(
            observations,
            cluster_ids,
            confidence=float(confidence),
            n_resamples=int(n_resamples),
            seed=int(rng.integers(0, np.iinfo(np.int32).max)),
            family_size=int(family_size),
            weighting=weighting,
        )
        lower, upper = float(report["lower"]), float(report["upper"])
        estimates[simulation] = float(report["estimate"])
        covered += int(lower <= float(true_effect) <= upper)
        excludes_zero += int(lower > 0.0 or upper < 0.0)

    coverage = covered / int(n_simulations)
    zero_exclusion_rate = excludes_zero / int(n_simulations)
    monte_carlo_se = float(np.sqrt(coverage * (1.0 - coverage) / int(n_simulations)))
    result: dict[str, float | int | str | None] = {
        "simulation_model": "independent_normal_cluster_random_effects",
        "weighting": weighting,
        "true_effect": float(true_effect),
        "confidence": float(confidence),
        "n_simulations": int(n_simulations),
        "n_clusters": int(n_clusters),
        "n_observations": int(sum(sizes)),
        "cluster_size_min": int(min(sizes)),
        "cluster_size_max": int(max(sizes)),
        "cluster_size_mean": float(np.mean(sizes)),
        "coverage_rate": float(coverage),
        "coverage_monte_carlo_se": monte_carlo_se,
        "mean_estimated_effect": float(estimates.mean()),
        "empirical_estimate_sd": float(estimates.std(ddof=1)),
        "zero_exclusion_rate": float(zero_exclusion_rate),
        "empirical_type_i_error_rate": float(zero_exclusion_rate) if true_effect == 0 else None,
        "empirical_power": float(zero_exclusion_rate) if true_effect != 0 else None,
        "seed": int(seed),
        "bootstrap_resamples_per_simulation": int(n_resamples),
        "family_size": int(family_size),
        "interpretation": (
            "Coverage and zero-exclusion rates are Monte Carlo diagnostics for this "
            "specified generator only; they do not validate another study design."
        ),
    }
    return result


__all__ = ["simulate_cluster_bootstrap_calibration"]
