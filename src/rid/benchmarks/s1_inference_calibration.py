"""Monte Carlo calibration for S1 two-way task/scaffold cluster inference.

The simulation uses crossed task and scaffold random effects, class-balanced
estimands, and MCAR cell missingness. It checks nominal 95% interval coverage
under a zero mean effect. It does not validate MNAR mechanisms or the actual
GOOD-PCBA dependence structure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rid.benchmarks.crossed_cluster_inference import (
    two_way_class_balanced_cluster_robust_interval,
)


def calibrate(*, replicates=250, tasks=30, scaffolds=100,
              missingness=(0.1, 0.3, 0.5, 0.7), seed=2026):
    if replicates < 50 or tasks < 6 or scaffolds < 20:
        raise ValueError("use at least 50 replicates, 6 tasks, and 20 scaffolds")
    rng = np.random.default_rng(seed)
    results = []
    for missing_rate in missingness:
        covered = 0
        widths = []
        clipped = 0
        used = 0
        for replicate in range(replicates):
            task_effect = rng.normal(0.0, 0.03, size=tasks)
            scaffold_effect = rng.normal(0.0, 0.02, size=scaffolds)
            class_effect = np.asarray([0.01, -0.01])
            noise = rng.normal(0.0, 0.05, size=(tasks, scaffolds, 2))
            effects = (
                task_effect[:, None, None]
                + scaffold_effect[None, :, None]
                + class_effect[None, None, :]
                + noise
            )
            observed = rng.random((tasks, scaffolds, 2)) >= missing_rate
            if np.any(observed.sum(axis=1) < 2):
                continue
            rows = [
                {
                    "task_id": task,
                    "scaffold_id": scaffold,
                    "class_id": "positive" if class_index == 0 else "negative",
                    "difference": float(effects[task, scaffold, class_index]),
                }
                for task in range(tasks)
                for scaffold in range(scaffolds)
                for class_index in range(2)
                if observed[task, scaffold, class_index]
            ]
            interval = two_way_class_balanced_cluster_robust_interval(rows)
            lower, upper = interval["t_interval"]
            covered += int(lower <= 0.0 <= upper)
            widths.append(upper - lower)
            clipped += int(interval["variance_clipped_to_zero"])
            used += 1
        coverage = covered / used if used else float("nan")
        results.append({
            "missingness_rate_mcar": float(missing_rate),
            "requested_replicates": int(replicates),
            "valid_replicates": int(used),
            "nominal_confidence": 0.95,
            "empirical_coverage": float(coverage),
            "coverage_monte_carlo_se": float(
                np.sqrt(coverage * (1.0 - coverage) / used)
            ) if used else None,
            "mean_interval_width": float(np.mean(widths)) if widths else None,
            "variance_clipped_fraction": clipped / used if used else None,
        })
    return {
        "method": "CR1-style two-way task/scaffold cluster-robust t interval",
        "data_generating_process": {
            "true_mean_effect": 0.0,
            "task_random_effect_sd": 0.03,
            "scaffold_random_effect_sd": 0.02,
            "class_effects": {"positive": 0.01, "negative": -0.01},
            "cell_noise_sd": 0.05,
            "missingness": "MCAR, independently applied to task-scaffold-class cells",
        },
        "independent_cluster_counts": {
            "tasks": int(tasks), "scaffolds": int(scaffolds)
        },
        "seed": int(seed),
        "results": results,
        "limitations": [
            "This calibrates only the stated crossed random-effects model and MCAR missingness.",
            "It does not establish validity under informative missingness, nested dependence, or non-independent tasks/scaffolds.",
            "It does not replace the GOOD-PCBA-specific design audit or a preregistered analysis.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=250)
    parser.add_argument("--tasks", type=int, default=30)
    parser.add_argument("--scaffolds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="s1-inference-calibration.json")
    args = parser.parse_args(argv)
    result = calibrate(
        replicates=args.replicates, tasks=args.tasks,
        scaffolds=args.scaffolds, seed=args.seed,
    )
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
