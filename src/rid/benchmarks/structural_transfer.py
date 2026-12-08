"""Synthetic few-shot experiment for higher-order relationship discovery.

This experiment creates tasks whose target contains a product of two latent
relationships. A learner only receives few support examples per task. Candidate
relationships are evaluated on discovery tasks, selected, and scored on fresh
validation tasks. The exact FLIS method can identify a positive interaction
between two individually weak relationships.

This is a mechanism-isolation simulation, not a real-world benchmark or proof
that RID outperforms general-purpose ML frameworks.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from itertools import combinations
from pathlib import Path

try:
    import numpy as np
except ImportError:  # keep the core RID install and CLI --help dependency-light
    np = None

from rid.core.flis import compute_flis
from rid.structure import RIDStructure, Relationship
from rid.benchmarks.structural_baselines import (
    polynomial_ridge_query_loss,
    rbf_kernel_ridge_query_loss,
    tune_polynomial_baseline,
    tune_rbf_kernel_baseline,
)

NODES = ("a", "b", "c", "d", "e")
CANDIDATES = (
    ("r_ab", Relationship("a", "b", "latent")),
    ("r_cd", Relationship("c", "d", "latent")),
    ("r_ae", Relationship("a", "e", "distractor")),
    ("r_be", Relationship("b", "e", "distractor")),
)
TRUE_PAIR = ("r_ab", "r_cd")
METHODS = ("no_change", "random_pair", "greedy_pair", "singleton_only",
           "exact_flis", "shuffled_flis", "all_edges", "polynomial_crossing",
           "polynomial_tuned", "rbf_kernel_tuned", "oracle")


def _structure(edge_ids):
    selected = dict(CANDIDATES)
    return RIDStructure(NODES, tuple(selected[item] for item in edge_ids))


def _episode(rng, support_size, query_size, noise):
    coefficient = float(rng.normal(1.0, 0.15))
    support_x = rng.normal(size=(support_size, 5))
    query_x = rng.normal(size=(query_size, 5))

    def target(x):
        signal = coefficient * x[:, 0] * x[:, 1] * x[:, 2] * x[:, 3]
        return signal + 0.15 * x[:, 0] - 0.1 * x[:, 3] + rng.normal(
            scale=noise, size=len(x)
        )

    return support_x, target(support_x), query_x, target(query_x)


def _design(structure, x):
    return np.asarray(structure.transform(x.tolist()), dtype=np.float64)


def _fit_query_loss(structure, episode, ridge=1.0):
    support_x, support_y, query_x, query_y = episode
    train = _design(structure, support_x)
    query = _design(structure, query_x)
    train = np.column_stack((np.ones(len(train)), train))
    query = np.column_stack((np.ones(len(query)), query))
    penalty = np.eye(train.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ support_y)
    residual = query @ weights - query_y
    return float(np.mean(residual * residual))


def _fit_polynomial_crossing_loss(episode, ridge=1.0):
    """Strong non-structural baseline with every 4-way raw-feature crossing."""
    support_x, support_y, query_x, query_y = episode

    def design(x):
        columns = [x[:, index] for index in range(x.shape[1])]
        columns.extend(
            np.prod(x[:, indices], axis=1)
            for indices in combinations(range(x.shape[1]), 4)
        )
        return np.column_stack(columns)

    train = np.column_stack((np.ones(len(support_x)), design(support_x)))
    query = np.column_stack((np.ones(len(query_x)), design(query_x)))
    penalty = np.eye(train.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ support_y)
    residual = query @ weights - query_y
    return float(np.mean(residual * residual))


def _coalition_losses(episodes):
    ids = tuple(item[0] for item in CANDIDATES)
    losses = {}
    for size in range(len(ids) + 1):
        for coalition in combinations(ids, size):
            graph = _structure(coalition)
            losses[frozenset(coalition)] = statistics.fmean(
                _fit_query_loss(graph, episode) for episode in episodes
            )
    return losses


def _shapley_from_dividends(result, ids):
    values = {}
    for item in ids:
        values[item] = sum(
            dividend / len(coalition)
            for coalition, dividend in result.interactions.items()
            if item in coalition
        )
    return values


def _select_methods(losses, seed):
    ids = tuple(item[0] for item in CANDIDATES)
    flis = compute_flis(losses, ids)
    shapley = _shapley_from_dividends(flis, ids)
    exact = tuple(sorted(ids, key=lambda item: (-shapley[item], item))[:2])
    singleton = tuple(sorted(
        ids,
        key=lambda item: (-flis.improvements[frozenset((item,))], item)
    )[:2])

    greedy = []
    for _ in range(2):
        remaining = [item for item in ids if item not in greedy]
        best = max(
            remaining,
            key=lambda item: (
                losses[frozenset(greedy)]
                - losses[frozenset((*greedy, item))],
                item,
            ),
        )
        greedy.append(best)

    rng = np.random.default_rng(seed)
    random_pair = tuple(sorted([str(item) for item in rng.choice(ids, size=2, replace=False).tolist()]))
    # Shuffle relation labels while preserving coalition outcomes, then apply
    # selected labels to the original graph: a label-mismatch negative control.
    shuffle_rng = np.random.default_rng(seed + 91_337)
    shuffled_labels = shuffle_rng.permutation(np.asarray(ids, dtype=object)).tolist()
    label_map = dict(zip(ids, shuffled_labels))
    shuffled_losses = {
        frozenset(label_map[item] for item in coalition): loss
        for coalition, loss in losses.items()
    }
    shuffled_result = compute_flis(shuffled_losses, ids)
    shuffled_shapley = _shapley_from_dividends(shuffled_result, ids)
    shuffled = tuple(sorted(ids, key=lambda item: (-shuffled_shapley[item], item))[:2])
    return {
        "no_change": (),
        "random_pair": random_pair,
        "greedy_pair": tuple(greedy),
        "singleton_only": singleton,
        "exact_flis": exact,
        "shuffled_flis": shuffled,
        "all_edges": ids,
        "polynomial_crossing": (),
        "polynomial_tuned": (),
        "rbf_kernel_tuned": (),
        "oracle": TRUE_PAIR,
    }, flis, shapley


def _mean_se(values):
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, se


def run_one(seed=0, *, discovery_episodes=12, validation_episodes=24,
            support_size=24, query_size=256, noise=0.1):
    """Run one independent discovery/validation replicate."""
    if np is None:
        raise RuntimeError(
            "NumPy is required for this simulation; install it with "
            "'python -m pip install ridpy[structural]'."
        )
    if discovery_episodes < 2 or validation_episodes < 2:
        raise ValueError("at least two discovery and validation episodes are required")
    if support_size < 8 or query_size < 2:
        raise ValueError("support_size must be >=8 and query_size >=2")
    if noise < 0 or not math.isfinite(noise):
        raise ValueError("noise must be finite and non-negative")

    discovery_rng = np.random.default_rng(seed * 2 + 101)
    validation_rng = np.random.default_rng(seed * 2 + 202)
    discovery = [
        _episode(discovery_rng, support_size, query_size, noise)
        for _ in range(discovery_episodes)
    ]
    validation = [
        _episode(validation_rng, support_size, query_size, noise)
        for _ in range(validation_episodes)
    ]
    losses = _coalition_losses(discovery)
    selections, flis, shapley = _select_methods(losses, seed + 303)
    # Each non-structural baseline receives 16 configurations. Tuning sees
    # discovery episodes only; the validation episodes remain untouched.
    tuned_polynomial = tune_polynomial_baseline(discovery)
    tuned_rbf = tune_rbf_kernel_baseline(discovery)

    outcomes = []
    for method in METHODS:
        chosen = selections[method]
        baseline_hyperparameters = {}
        if method == "polynomial_crossing":
            query_losses = [
                _fit_polynomial_crossing_loss(episode) for episode in validation
            ]
            discovery_loss = statistics.fmean(
                _fit_polynomial_crossing_loss(episode) for episode in discovery
            )
        elif method == "polynomial_tuned":
            baseline_hyperparameters = tuned_polynomial
            query_losses = [
                polynomial_ridge_query_loss(episode, **tuned_polynomial)
                for episode in validation
            ]
            discovery_loss = statistics.fmean(
                polynomial_ridge_query_loss(episode, **tuned_polynomial)
                for episode in discovery
            )
        elif method == "rbf_kernel_tuned":
            baseline_hyperparameters = tuned_rbf
            query_losses = [
                rbf_kernel_ridge_query_loss(episode, **tuned_rbf)
                for episode in validation
            ]
            discovery_loss = statistics.fmean(
                rbf_kernel_ridge_query_loss(episode, **tuned_rbf)
                for episode in discovery
            )
        else:
            graph = _structure(chosen)
            query_losses = [_fit_query_loss(graph, episode) for episode in validation]
            discovery_loss = losses[frozenset(chosen)]
        mean_loss, se = _mean_se(query_losses)
        outcomes.append({
            "seed": seed,
            "method": method,
            "selected_relationships": list(chosen),
            "selected_count": len(chosen),
            "baseline_hyperparameters_json": json.dumps(baseline_hyperparameters, sort_keys=True),
            "validation_mse": mean_loss,
            "validation_mse_se": se,
            "discovery_mse": discovery_loss,
            "true_pair_selected": int(set(chosen) == set(TRUE_PAIR)),
            "true_pair_interaction_dividend": flis.interactions.get(
                frozenset(TRUE_PAIR), 0.0
            ),
            "shapley_r_ab": shapley["r_ab"],
            "shapley_r_cd": shapley["r_cd"],
            "shapley_r_ae": shapley["r_ae"],
            "shapley_r_be": shapley["r_be"],
        })
    return outcomes


def run_simulation(seeds=20, **kwargs):
    if seeds < 2:
        raise ValueError("at least two seeds are required for uncertainty summaries")
    runs = []
    for seed in range(seeds):
        runs.extend(run_one(seed, **kwargs))
    summaries = []
    for method in METHODS:
        rows = [row for row in runs if row["method"] == method]
        means, ses = zip(*[
            (row["validation_mse"], row["validation_mse_se"]) for row in rows
        ])
        mean_loss, between_seed_se = _mean_se(list(means))
        summaries.append({
            "method": method,
            "seeds": len(rows),
            "mean_validation_mse": mean_loss,
            "between_seed_se": between_seed_se,
            "mean_within_seed_se": statistics.fmean(ses),
            "true_pair_selection_rate": statistics.fmean(
                row["true_pair_selected"] for row in rows
            ),
            "mean_selected_relationships": statistics.fmean(
                row["selected_count"] for row in rows
            ),
        })
    return runs, summaries


def write_results(runs, summaries, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "rid_structural_transfer_runs.csv"
    summary_path = output / "rid_structural_transfer_summary.csv"
    json_path = output / "rid_structural_transfer_results.json"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0]))
        writer.writeheader()
        for row in runs:
            item = dict(row)
            item["selected_relationships"] = ";".join(item["selected_relationships"])
            writer.writerow(item)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    json_path.write_text(json.dumps({
        "experiment": "few-shot higher-order relationship discovery",
        "status": "synthetic_simulation",
        "warning": (
            "Synthetic mechanism-isolation evidence only. It does not establish "
            "real-world transfer, novelty, or superiority over PyTorch/TensorFlow."
        ),
        "configuration": {
            "seeds": len({row["seed"] for row in runs}),
        },
        "methods": summaries,
        "raw_runs": runs,
    }, indent=2), encoding="utf-8")
    return raw_path, summary_path, json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--discovery-episodes", type=int, default=12)
    parser.add_argument("--validation-episodes", type=int, default=24)
    parser.add_argument("--support-size", type=int, default=24)
    parser.add_argument("--query-size", type=int, default=256)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--output-dir", default="benchmark-results")
    args = parser.parse_args(argv)
    if args.seeds < 2:
        parser.error("--seeds must be >= 2")
    runs, summaries = run_simulation(
        args.seeds,
        discovery_episodes=args.discovery_episodes,
        validation_episodes=args.validation_episodes,
        support_size=args.support_size,
        query_size=args.query_size,
        noise=args.noise,
    )
    paths = write_results(runs, summaries, args.output_dir)
    print("Method | validation MSE (lower is better) | true-pair selection")
    for row in summaries:
        print(
            f"{row['method']} | {row['mean_validation_mse']:.6f} "
            f"+/- {row['between_seed_se']:.6f} | "
            f"{row['true_pair_selection_rate']:.3f}"
        )
    print("Artifacts:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
