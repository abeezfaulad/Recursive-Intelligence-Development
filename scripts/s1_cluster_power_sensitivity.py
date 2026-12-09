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
            "The supplied family groups are provisional name-normalization groups.",
            "The number of groups is not evidence that they are independent biological units.",
            "ICC values and standardized effects are assumptions, not estimates from confirmatory outcomes.",
            "A formal power analysis requires a reviewed independent-unit definition, a development-only variance estimate, and a justified practical effect threshold.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Grouped preflight manifest JSON")
    parser.add_argument("--output", help="Optional output JSON path")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    result = analyze_manifest(manifest)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
