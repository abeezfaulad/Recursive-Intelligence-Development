"""S3 FLIS attribution, no-interaction null, approximation, and learner audit.

Synthetic exploratory evidence only. This runner does not establish real-world
utility, causal effects, generalization, or novelty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np

from rid.benchmarks.structural_transfer import run_simulation
from rid.core import approximate_flis_from_loss_derivatives, compute_flis


def _coalition_table(seed: int, *, noise: float = 0.015, interaction: float = 0.65):
    rng = np.random.default_rng(seed)
    items = ("r0", "r1", "r2", "r3")
    true_pair = frozenset(("r0", "r1"))
    baseline = 1.0
    main_effects = {"r0": 0.025, "r1": 0.020, "r2": 0.012, "r3": -0.006}
    losses = {}
    for size in range(len(items) + 1):
        for coalition_tuple in combinations(items, size):
            coalition = frozenset(coalition_tuple)
            improvement = sum(main_effects[item] for item in coalition)
            if true_pair <= coalition:
                improvement += interaction
            losses[coalition] = baseline - improvement + float(rng.normal(0.0, noise))
    return items, true_pair, losses


def _null_attribution(seed: int, null_replicates: int):
    items, true_pair, losses = _coalition_table(seed)
    exact = compute_flis(losses, items)
    observed = exact.interactions[true_pair]
    null = []
    pair_sets = [frozenset(pair) for pair in combinations(items, 2)]
    for replicate in range(null_replicates):
        # A genuine no-interaction null: preserve additive main effects and
        # noise, but remove the planted pair dividend. Use independent seeds.
        null_items, _, null_losses = _coalition_table(
            seed + 1_000_003 + replicate, interaction=0.0
        )
        null_result = compute_flis(null_losses, null_items)
        null.append(max(abs(null_result.interactions[pair]) for pair in pair_sets))
    p_value = (1 + sum(value >= abs(observed) for value in null)) / (null_replicates + 1)
    return {
        "seed": seed,
        "observed_true_pair_dividend": float(observed),
        "true_pair_positive": int(observed > 0),
        "null_max_abs_pair_interaction_q95": float(np.quantile(null, 0.95)),
        "no_interaction_null_p_value": float(p_value),
        "significant_attribution": int(p_value <= 0.05),
    }


def _approximation_audit(seed: int):
    rng = np.random.default_rng(seed + 172_901)
    dimension = 4
    gradient = rng.normal(scale=0.15, size=dimension)
    matrix = rng.normal(scale=0.12, size=(dimension, dimension))
    hessian = (matrix + matrix.T) / 2.0
    beta = float(rng.uniform(-0.025, 0.025))
    cubic = (0, 1, 2)

    def loss(mask):
        x = np.zeros(dimension)
        for index in mask:
            x[index] = 1.0
        return float(
            1.0 + gradient @ x + 0.5 * x @ hessian @ x
            + beta * x[0] * x[1] * x[2]
        )

    items = tuple(range(dimension))
    coalition_losses = {
        frozenset(group): loss(group)
        for size in range(dimension + 1)
        for group in combinations(items, size)
    }
    exact = compute_flis(coalition_losses, items)
    # D^3 of beta*x0*x1*x2 has six nonzero entries, each beta.
    # Its Frobenius norm sqrt(6)*|beta| upper-bounds the spectral
    # trilinear operator norm, uniformly on the entire intervention cube.
    m3 = math.sqrt(6.0) * abs(beta)
    requested = [
        group for size in range(1, dimension + 1)
        for group in combinations(items, size)
    ]
    approx = approximate_flis_from_loss_derivatives(
        gradient.tolist(), hessian.tolist(), third_derivative_bound=m3,
        subsets=requested,
    )
    contained = []
    errors = []
    bounds = []
    for group in requested:
        key = frozenset(group)
        exact_value = exact.interactions[key]
        lower, upper = approx.interval(group)
        contained.append(lower - 1e-12 <= exact_value <= upper + 1e-12)
        errors.append(abs(approx.interactions[key] - exact_value))
        bounds.append(approx.absolute_error_bounds[key])
    return {
        "seed": seed,
        "intervals_checked": len(contained),
        "intervals_containing_exact": int(sum(contained)),
        "max_abs_error": max(errors),
        "max_certified_bound": max(bounds),
        "valid_m3": m3,
    }


def _mean_ci(values):
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    # 1.96 is a descriptive large-sample interval; not a cluster-robust
    # or confirmatory interval for a population of real tasks.
    return {"mean": mean, "se": se, "ci95_normal": [mean - 1.96 * se, mean + 1.96 * se]}


def run_s3(*, seeds: int = 50, null_replicates: int = 256):
    if seeds < 2 or null_replicates < 99:
        raise ValueError("S3 requires >=2 seeds and >=99 no-interaction null replicates per seed")
    attribution = [_null_attribution(seed, null_replicates) for seed in range(seeds)]
    approximation = [_approximation_audit(seed) for seed in range(seeds)]
    learner_runs, learner_summary = run_simulation(
        seeds=seeds, discovery_episodes=10, validation_episodes=20,
        support_size=24, query_size=128, noise=0.1,
    )
    by_seed = {}
    for row in learner_runs:
        by_seed.setdefault(int(row["seed"]), {})[row["method"]] = float(row["validation_mse"])
    paired = {}
    for comparator in ("no_change", "random_pair", "greedy_pair", "singleton_only", "shuffled_flis", "polynomial_crossing", "oracle"):
        differences = [
            methods["exact_flis"] - methods[comparator]
            for methods in by_seed.values()
        ]
        paired[comparator] = _mean_ci(differences)
    methods = {row["method"]: row for row in learner_summary}
    return {
        "status": "exploratory_synthetic_only",
        "warning": (
            "Synthetic mechanism and learner evidence only; no real-world, causal, "
            "population-generalization, or novelty claim is established."
        ),
        "configuration": {"seeds": seeds, "null_replicates_per_seed": null_replicates},
        "attribution": {
            "positive_true_pair_rate": statistics.fmean(row["true_pair_positive"] for row in attribution),
            "significant_attribution_rate": statistics.fmean(row["significant_attribution"] for row in attribution),
            "median_no_interaction_null_p_value": statistics.median(row["no_interaction_null_p_value"] for row in attribution),
            "runs": attribution,
        },
        "approximation": {
            "interval_containment_rate": (
                sum(row["intervals_containing_exact"] for row in approximation)
                / sum(row["intervals_checked"] for row in approximation)
            ),
            "intervals_checked": sum(row["intervals_checked"] for row in approximation),
            "max_abs_error": max(row["max_abs_error"] for row in approximation),
            "max_certified_bound": max(row["max_certified_bound"] for row in approximation),
            "runs": approximation,
        },
        "learner": {
            "methods": methods,
            "paired_exact_flis_minus_comparator_mse": paired,
            "true_pair_selection_rate": methods["exact_flis"]["true_pair_selection_rate"],
            "runs": learner_runs,
        },
    }


def write_results(result, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "s3-flis-attribution-results.json"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    for section, key in (("attribution", "runs"), ("approximation", "runs")):
        rows = result[section][key]
        path = output / f"s3-{section}-runs.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    learner_rows = result["learner"]["runs"]
    with (output / "s3-learner-runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(learner_rows[0]))
        writer.writeheader()
        for row in learner_rows:
            item = dict(row)
            item["selected_relationships"] = ";".join(item["selected_relationships"])
            writer.writerow(item)
    return json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--null-replicates", type=int, default=256)
    parser.add_argument("--output-dir", default="benchmark-results/s3")
    args = parser.parse_args(argv)
    result = run_s3(seeds=args.seeds, null_replicates=args.null_replicates)
    path = write_results(result, args.output_dir)
    print(json.dumps({
        "attribution": {key: value for key, value in result["attribution"].items() if key != "runs"},
        "approximation": {key: value for key, value in result["approximation"].items() if key != "runs"},
        "learner": {
            "true_pair_selection_rate": result["learner"]["true_pair_selection_rate"],
            "paired_exact_flis_minus_comparator_mse": result["learner"]["paired_exact_flis_minus_comparator_mse"],
        },
        "artifact": str(path),
    }, indent=2))


if __name__ == "__main__":
    main()
