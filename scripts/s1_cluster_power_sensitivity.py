#!/usr/bin/env python3
"""Outcome-blind cluster-structure and power-sensitivity audit for S1.

Reads only the allocation section of a preflight manifest. It never loads the
source CSV or any assay labels.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _paired_t_power(n: int, standardized_effect: float, alpha: float = 0.05) -> float:
    try:
        from scipy.stats import nct, t
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise RuntimeError(
            "SciPy is required for the noncentral-t power sensitivity; "
            "install the research/toxcast dependencies."
        ) from exc
    degrees = n - 1
    critical = float(t.ppf(1.0 - alpha / 2.0, degrees))
    noncentrality = standardized_effect * (n ** 0.5)
    return float(
        nct.sf(critical, degrees, noncentrality)
        + nct.cdf(-critical, degrees, noncentrality)
    )


def analyze_manifest(manifest: dict) -> dict:
    allocation = manifest["allocation"]
    task_to_group = allocation["task_to_group"]
    task_roles = allocation["task_identity_roles"]

    if set(task_to_group) != set(task_roles):
        raise ValueError("task-to-group mapping and task-role keys do not match")

    partitions = {}
    for role in ("meta_train", "development", "confirmatory"):
        sizes = Counter(
            task_to_group[task]
            for task, task_role in task_roles.items()
            if task_role == role
        )
        values = list(sizes.values())
        partitions[role] = {
            "task_count": int(sum(values)),
            "family_group_count": int(len(values)),
            "singleton_group_count": int(sum(size == 1 for size in values)),
            "multi_task_group_count": int(sum(size > 1 for size in values)),
            "family_size_distribution": {
                str(size): int(count)
                for size, count in sorted(Counter(values).items())
            },
            "sum_squared_family_sizes": int(sum(size * size for size in values)),
        }

    confirmatory = partitions["confirmatory"]
    n_tasks = confirmatory["task_count"]
    sum_sq = confirmatory["sum_squared_family_sizes"]
    weighted_mean_cluster_size = sum_sq / n_tasks
    design_effects = []
    for rho in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        design_effect = 1.0 + rho * (weighted_mean_cluster_size - 1.0)
        design_effects.append({
            "assumed_icc": rho,
            "design_effect": design_effect,
            "approximate_effective_task_count": n_tasks / design_effect,
        })

    observed_cluster_count = confirmatory["family_group_count"]
    power_scenarios = []
    for effect in (0.2, 0.25, 0.3, 0.4, 0.5):
        n = 2
        while _paired_t_power(n, effect) < 0.8:
            n += 1
        power_scenarios.append({
            "standardized_effect": effect,
            "observed_provisional_cluster_count": observed_cluster_count,
            "power_at_observed_provisional_cluster_count": _paired_t_power(
                observed_cluster_count, effect
            ),
            "clusters_for_80pct_power": n,
            "alpha_two_sided": 0.05,
        })

    return {
        "status": "design_sensitivity_only_not_a_power_claim",
        "uses_outcome_labels": False,
        "partitions": partitions,
        "confirmatory_unequal_cluster_design": {
            "task_count": n_tasks,
            "family_cluster_count": confirmatory["family_group_count"],
            "sum_squared_family_sizes": sum_sq,
            "sum_squared_over_sum_sizes": weighted_mean_cluster_size,
            "design_effect_sensitivity": design_effects,
        },
        "paired_cluster_power_sensitivity": power_scenarios,
        "limitations": [
            "The supplied group map is a candidate hierarchy and requires independent-unit review.",
            "The number of groups is not evidence that the mapped assay IDs are independent biological units.",
            "ICC values and standardized effects are assumptions, not estimates from confirmatory outcomes.",
            "A formal power analysis requires a reviewed independent-unit definition, a development-only variance estimate, and a justified practical effect threshold.",
        ],
    }



def _raw_paired_t_power(n: int, raw_effect: float, cluster_sd: float, alpha: float = 0.05) -> float:
    import math
    from scipy.stats import nct, norm, t

    degrees = n - 1
    critical = float(t.ppf(1.0 - alpha / 2.0, degrees))
    noncentrality = abs(raw_effect) / (cluster_sd / (n ** 0.5))
    value = float(
        nct.sf(critical, degrees, noncentrality)
        + nct.cdf(-critical, degrees, noncentrality)
    )
    if math.isfinite(value):
        return value
    # SciPy's noncentral-t CDF can overflow for extreme noncentrality.
    # Fall back to the large-sample normal approximation rather than
    # returning a NaN or silently corrupting the MDE search.
    z = abs(raw_effect) / (cluster_sd / (n ** 0.5))
    zcrit = float(norm.ppf(1.0 - alpha / 2.0))
    return float(norm.cdf(-zcrit - z) + norm.sf(zcrit - z))


def analyze_development_pilot(
    manifest: dict,
    pilot: dict,
    bootstrap_replicates: int = 10000,
    bootstrap_seed: int = 20261209,
) -> dict:
    """Estimate AID-cluster variance from development-only paired task results."""
    import math
    import random
    from statistics import mean, stdev

    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    if pilot.get("confirmatory_query_labels_accessed") is not False:
        raise ValueError("development pilot must not have accessed confirmatory query labels")
    if manifest.get("leakage_controls", {}).get("confirmatory_query_label_values_parsed") is not False:
        raise ValueError("preflight manifest does not certify confirmatory query-label blindness")
    if pilot.get("primary_parameter_match_passed") is not True:
        raise ValueError("primary parameter matching did not pass")
    task_names = manifest["dataset"]["task_names"]
    allocation = manifest["allocation"]
    task_to_group = allocation["task_to_group"]
    task_roles = allocation["task_identity_roles"]
    confirmatory_groups = {
        task_to_group[task]
        for task, role in task_roles.items()
        if role == "confirmatory"
    }
    per_seed = pilot["per_seed"]
    contrast = "learned_rid_minus_matched_adapter_control"

    seed_task_values: dict[str, list[float]] = {}
    for seed_result in per_seed.values():
        differences = seed_result["paired_differences_by_task"][contrast]
        for task_id, value in differences.items():
            task_id_int = int(task_id)
            if task_id_int < 0 or task_id_int >= len(task_names):
                raise ValueError(f"pilot task index out of range: {task_id}")
            task_name = task_names[task_id_int]
            if task_roles.get(task_name) != "development":
                raise ValueError(f"pilot contains non-development task: {task_name}")
            seed_task_values.setdefault(task_name, []).append(float(value))

    task_means = {
        task: mean(values)
        for task, values in seed_task_values.items()
    }
    group_values: dict[str, list[float]] = {}
    for task, value in task_means.items():
        group_values.setdefault(task_to_group[task], []).append(value)
    cluster_means = [
        mean(values)
        for _, values in sorted(group_values.items())
    ]
    if len(cluster_means) < 2:
        raise ValueError("at least two development assay clusters are required")
    cluster_mean = mean(cluster_means)
    cluster_sd = stdev(cluster_means)
    cluster_se = cluster_sd / math.sqrt(len(cluster_means))
    task_weighted_mean = mean(task_means.values())

    rng = random.Random(bootstrap_seed)
    bootstrap_means = [
        mean(rng.choices(cluster_means, k=len(cluster_means)))
        for _ in range(bootstrap_replicates)
    ]
    bootstrap_means.sort()

    def quantile(sorted_values: list[float], probability: float) -> float:
        position = (len(sorted_values) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(sorted_values) - 1)
        fraction = position - lower
        return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction

    confirmatory_cluster_count = len(confirmatory_groups)
    if confirmatory_cluster_count < 2:
        raise ValueError("at least two confirmatory assay clusters are required for power analysis")
    if cluster_sd <= 0.0:
        raise ValueError("development AID cluster standard deviation must be positive")
    alpha = 0.05
    raw_effects = (0.001, 0.002, 0.003, 0.004, 0.005)
    power_rows = []
    for raw_effect in raw_effects:
        n_required = 2
        while _raw_paired_t_power(n_required, raw_effect, cluster_sd, alpha) < 0.80:
            n_required += 1
            if n_required > 2000:
                break
        power_rows.append({
            "absolute_raw_effect": raw_effect,
            "power_at_confirmatory_cluster_count": _raw_paired_t_power(
                confirmatory_cluster_count, raw_effect, cluster_sd, alpha
            ),
            "clusters_for_80pct_power": n_required if n_required <= 2000 else None,
        })

    from scipy.stats import norm
    low = 0.0
    normal_mde_start = (
        float(norm.ppf(1.0 - alpha / 2.0)) + float(norm.ppf(0.80))
    ) * cluster_sd / math.sqrt(confirmatory_cluster_count)
    high = max(1e-6, 1.5 * normal_mde_start)
    while _raw_paired_t_power(confirmatory_cluster_count, high, cluster_sd, alpha) < 0.80:
        high *= 1.5
    for _ in range(80):
        middle = (low + high) / 2.0
        if _raw_paired_t_power(confirmatory_cluster_count, middle, cluster_sd, alpha) < 0.80:
            low = middle
        else:
            high = middle

    try:
        from scipy.stats import t
        critical = float(t.ppf(0.975, len(cluster_means) - 1))
        t_interval = [
            cluster_mean - critical * cluster_se,
            cluster_mean + critical * cluster_se,
        ]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("SciPy is required for development-pilot power analysis") from exc

    return {
        "status": "development_only_power_sensitivity_not_confirmatory",
        "contrast": contrast,
        "estimand": "equal_AID_weighted_mean_of_within_AID_task_means",
        "task_weighted_mean": task_weighted_mean,
        "equal_AID_weighted_mean": cluster_mean,
        "development_task_count": len(task_means),
        "development_AID_cluster_count": len(cluster_means),
        "confirmatory_AID_cluster_count": confirmatory_cluster_count,
        "development_AID_cluster_sd": cluster_sd,
        "development_AID_cluster_se": cluster_se,
        "development_t_interval_95pct": t_interval,
        "development_cluster_bootstrap_interval_95pct": [
            quantile(bootstrap_means, 0.025),
            quantile(bootstrap_means, 0.975),
        ],
        "cluster_win_fraction": sum(value < 0 for value in cluster_means) / len(cluster_means),
        "task_win_fraction": sum(value < 0 for value in task_means.values()) / len(task_means),
        "two_sided_alpha": alpha,
        "power_at_confirmatory_cluster_count": power_rows,
        "minimum_detectable_absolute_effect_for_80pct_power": high,
        "limitations": [
            "Variance is estimated only from development tasks and development query labels.",
            "Power uses a paired one-sample noncentral-t approximation on AID cluster means, with a normal fallback if the noncentral-t CDF is non-finite.",
            "The calculation assumes AID clusters are independent; independent-unit review is still required.",
            "The confirmatory query labels are not read by this analysis.",
            "The effect grid is a sensitivity analysis, not a declared practical-effect threshold.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Grouped preflight manifest JSON")
    parser.add_argument("--pilot", help="Optional development_pilot.json for AID-level variance and power sensitivity")
    parser.add_argument("--output", help="Optional output JSON path")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = analyze_manifest(manifest)
    if args.pilot:
        pilot = json.loads(Path(args.pilot).read_text(encoding="utf-8"))
        result["development_pilot_power"] = analyze_development_pilot(manifest, pilot)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
