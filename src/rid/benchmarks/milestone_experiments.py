"""Reproducible exploratory experiments for RID milestones S2-S6.

All experiments in this module are controlled synthetic studies. They test
mechanisms, implementation, and protocol behavior; they are not substitutes
for independently sourced real-world datasets or confirmatory evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
import tracemalloc
from itertools import combinations
from pathlib import Path

import numpy as np

from rid.benchmarks.structural_transfer import run_simulation as run_s3_simulation
from rid.benchmarks.synthetic import Config as S5Config
from rid.benchmarks.synthetic import run_benchmark as run_s5_benchmark
from rid.benchmarks.s2_structural import prepare_s2_structural_arms


# S2: sequential learning with fixed old-task evaluation banks ----------------

S2_METHODS = (
    "sequential_finetune",
    "uniform_replay",
    "relation_weighted_replay",
    "diagonal_ewc",
    "rid_flis_structural_update",
    "matched_nonrelational_capacity_control",
    "rid_flis_structural_relation_replay",
    "matched_nonrelational_relation_replay_control",
    "rid_flis_structural_ewc",
    "matched_nonrelational_ewc_control",
)


def _s2_make_tasks(seed: int, n_tasks: int, n_features: int,
                   train_size: int, eval_size: int):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(3, n_features))
    latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-12)
    shared = rng.normal(scale=0.18, size=n_features)
    tasks = []
    for task_id in range(n_tasks):
        coefficients = rng.normal(scale=0.55, size=3)
        weight = shared + coefficients @ latent + rng.normal(scale=0.08, size=n_features)
        x_train = rng.normal(size=(train_size, n_features))
        x_eval = rng.normal(size=(eval_size, n_features))
        # Shared planted interaction gives the structural-update arm a
        # genuine relational signal while retaining task-specific linear drift.
        y_train = (x_train @ weight + 0.55 * x_train[:, 0] * x_train[:, 1]
                   + rng.normal(scale=0.10, size=train_size))
        y_eval = (x_eval @ weight + 0.55 * x_eval[:, 0] * x_eval[:, 1]
                  + rng.normal(scale=0.10, size=eval_size))
        signature = np.linalg.solve(
            x_train.T @ x_train / train_size + 0.05 * np.eye(n_features),
            x_train.T @ y_train / train_size,
        )
        tasks.append({
            "x_train": x_train, "y_train": y_train,
            "x_eval": x_eval, "y_eval": y_eval,
            "signature": signature,
        })
    order = rng.permutation(n_tasks).tolist()
    return [tasks[index] for index in order]


def _s2_train_one(method: str, tasks, seed: int, *, updates: int,
                  batch_size: int, replay_per_task: int, learning_rate: float):
    rng = np.random.default_rng(seed)
    dimension = tasks[0]["x_train"].shape[1]
    theta = np.zeros(dimension, dtype=float)
    memory: list[tuple[int, np.ndarray, np.ndarray]] = []
    memory_by_task: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    signatures: dict[int, np.ndarray] = {}
    ewc_anchors: list[tuple[np.ndarray, np.ndarray]] = []
    risk_rows = [[
        float(np.mean((task["x_eval"] @ theta - task["y_eval"]) ** 2))
        for task in tasks
    ]]
    acquisition_losses = []
    max_memory_examples = 0

    for task_index, task in enumerate(tasks):
        max_memory_examples = max(
            max_memory_examples, len(memory_by_task) * replay_per_task
        )
        x_current, y_current = task["x_train"], task["y_train"]
        current_signature = task["signature"]
        for _ in range(updates):
            total_batch = batch_size
            if method in {
                "uniform_replay", "relation_weighted_replay",
                "rid_flis_structural_relation_replay",
                "matched_nonrelational_relation_replay_control",
            } and memory:
                replay_count = batch_size // 3
                current_count = batch_size - replay_count
                current_indices = rng.integers(0, len(x_current), size=current_count)
                x_batch = [x_current[current_indices]]
                y_batch = [y_current[current_indices]]
                prior_ids = sorted(memory_by_task)
                if method == "uniform_replay":
                    probabilities = np.full(len(prior_ids), 1.0 / len(prior_ids))
                else:
                    current_norm = np.linalg.norm(current_signature) + 1e-12
                    similarities = np.asarray([
                        float(np.dot(current_signature, signatures[item]) /
                              (current_norm * (np.linalg.norm(signatures[item]) + 1e-12)))
                        for item in prior_ids
                    ])
                    logits = np.exp(np.clip((similarities - similarities.max()) * 3.0, -20, 0))
                    probabilities = logits / logits.sum()
                chosen_ids = rng.choice(prior_ids, size=replay_count, replace=True, p=probabilities)
                replay_x, replay_y = [], []
                for old_id in chosen_ids:
                    old_x, old_y = memory_by_task[int(old_id)]
                    index = int(rng.integers(0, len(old_x)))
                    replay_x.append(old_x[index])
                    replay_y.append(old_y[index])
                x_batch.append(np.asarray(replay_x))
                y_batch.append(np.asarray(replay_y))
                xb, yb = np.vstack(x_batch), np.concatenate(y_batch)
            else:
                indices = rng.integers(0, len(x_current), size=total_batch)
                xb, yb = x_current[indices], y_current[indices]

            gradient = xb.T @ (xb @ theta - yb) / len(xb)
            if method in {
                "diagonal_ewc", "rid_flis_structural_ewc",
                "matched_nonrelational_ewc_control",
            } and ewc_anchors:
                penalty_gradient = np.zeros_like(theta)
                for anchor, importance in ewc_anchors:
                    penalty_gradient += importance * (theta - anchor)
                gradient += 0.12 * penalty_gradient
            theta -= learning_rate * gradient

        if method in {
            "uniform_replay", "relation_weighted_replay",
            "rid_flis_structural_relation_replay",
            "matched_nonrelational_relation_replay_control",
        }:
            indices = rng.choice(len(x_current), size=min(replay_per_task, len(x_current)), replace=False)
            memory_by_task[task_index] = (x_current[indices].copy(), y_current[indices].copy())
            signatures[task_index] = current_signature.copy()
        elif method in {
            "diagonal_ewc", "rid_flis_structural_ewc",
            "matched_nonrelational_ewc_control",
        }:
            importance = np.mean(x_current ** 2, axis=0)
            ewc_anchors.append((theta.copy(), importance.copy()))

        acquisition_losses.append(float(np.mean(
            (task["x_eval"] @ theta - task["y_eval"]) ** 2
        )))
        risk_rows.append([
            float(np.mean((item["x_eval"] @ theta - item["y_eval"]) ** 2))
            for item in tasks
        ])

    risks = np.asarray(risk_rows, dtype=float)
    final_risk = risks[-1]
    forgetting = []
    for task_index in range(len(tasks)):
        best_after_acquisition = float(np.min(risks[task_index + 1:, task_index]))
        forgetting.append(float(final_risk[task_index] - best_after_acquisition))
    return {
        "mean_forgetting": float(np.mean(forgetting)),
        "mean_final_old_task_risk": float(np.mean(final_risk)),
        "mean_acquisition_risk": float(np.mean(acquisition_losses)),
        "mean_backward_transfer": float(np.mean(final_risk - risks[0])),
        "forgetting_by_task": forgetting,
        "risk_matrix": risks.tolist(),
        "memory_examples_max": max_memory_examples,
    }


def run_s2(*, seeds: int = 30, n_tasks: int = 6, n_features: int = 12,
           train_size: int = 96, eval_size: int = 256, updates: int = 60,
           batch_size: int = 48, replay_per_task: int = 16):
    if seeds < 2 or n_tasks < 2 or n_features < 8 or updates < 1:
        raise ValueError("S2 requires >=2 seeds/tasks, >=8 features, and positive updates")
    runs = []
    for seed in range(seeds):
        tasks = _s2_make_tasks(seed + 71_003, n_tasks, n_features, train_size, eval_size)
        rid_tasks, matched_control_tasks, structure_audit = prepare_s2_structural_arms(
            tasks, seed=seed + 19_021
        )
        method_tasks = {
            "rid_flis_structural_update": rid_tasks,
            "matched_nonrelational_capacity_control": matched_control_tasks,
            "rid_flis_structural_relation_replay": rid_tasks,
            "matched_nonrelational_relation_replay_control": matched_control_tasks,
            "rid_flis_structural_ewc": rid_tasks,
            "matched_nonrelational_ewc_control": matched_control_tasks,
        }
        for method_index, method in enumerate(S2_METHODS):
            training_tasks = method_tasks.get(method, tasks)
            result = _s2_train_one(
                method, training_tasks, seed * 1009 + method_index,
                updates=updates, batch_size=batch_size,
                replay_per_task=replay_per_task, learning_rate=0.025,
            )
            runs.append({
                "seed": seed, "method": method,
                "selected_relationships_json": json.dumps(
                    structure_audit["selected_relationships"]
                ) if method in method_tasks else "[]",
                "selected_relation_count": (
                    structure_audit["selected_relation_count"] if method in method_tasks else 0
                ),
                "rid_added_feature_count": structure_audit["rid_added_feature_count"],
                "matched_control_added_feature_count": structure_audit["matched_control_added_feature_count"],
                "structural_selection_json": json.dumps(structure_audit, sort_keys=True)
                    if method == "rid_flis_structural_update" else "{}",
                **{key: value for key, value in result.items()
                   if key not in {"risk_matrix", "forgetting_by_task"}},
                "forgetting_by_task_json": json.dumps(result["forgetting_by_task"]),
                "risk_matrix_json": json.dumps(result["risk_matrix"]),
            })
    summary = []
    for method in S2_METHODS:
        group = [row for row in runs if row["method"] == method]
        item = {"method": method, "seeds": len(group)}
        for metric in ("mean_forgetting", "mean_final_old_task_risk",
                       "mean_acquisition_risk", "mean_backward_transfer"):
            values = [float(row[metric]) for row in group]
            mean = statistics.fmean(values)
            se = statistics.stdev(values) / math.sqrt(len(values))
            item[metric] = mean
            item[metric + "_normal_95ci"] = [mean - 1.96 * se, mean + 1.96 * se]
        item["max_memory_examples"] = max(int(row["memory_examples_max"]) for row in group)
        baseline = {row["seed"]: row for row in runs
                    if row["method"] == "sequential_finetune"}
        for metric in ("mean_forgetting", "mean_final_old_task_risk",
                       "mean_acquisition_risk", "mean_backward_transfer"):
            paired = [
                float(row[metric]) - float(baseline[int(row["seed"])][metric])
                for row in group
            ]
            paired_mean = statistics.fmean(paired)
            paired_se = statistics.stdev(paired) / math.sqrt(len(paired))
            item[metric + "_paired_delta_vs_finetune"] = paired_mean
            item[metric + "_paired_delta_normal_95ci_vs_finetune"] = [
                paired_mean - 1.96 * paired_se, paired_mean + 1.96 * paired_se
            ]
        summary.append(item)
    return runs, summary


# S4: paired fixed-workload quality and resource profile -----------------------

def run_s4(*, repetitions: int = 40, seed: int = 20261208):
    if repetitions < 3:
        raise ValueError("S4 requires at least three timed repetitions")
    rng = np.random.default_rng(seed)
    x_train = rng.normal(size=(384, 24))
    x_query = rng.normal(size=(256, 24))
    weights = rng.normal(size=24)
    y_train = x_train @ weights + 0.35 * x_train[:, 0] * x_train[:, 1] + rng.normal(scale=.12, size=384)
    y_query = x_query @ weights + 0.35 * x_query[:, 0] * x_query[:, 1] + rng.normal(scale=.12, size=256)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]

    def design(x, relation):
        if relation == "plain_linear":
            return np.column_stack((np.ones(len(x)), x))
        if relation == "six_relation_features":
            cross = np.column_stack([x[:, a] * x[:, b] for a, b in pairs])
            return np.column_stack((np.ones(len(x)), x, cross))
        raise ValueError(relation)

    rows = []
    for method in ("plain_linear", "six_relation_features"):
        train = design(x_train, method)
        query = design(x_query, method)
        penalty = np.eye(train.shape[1]) * 0.1
        penalty[0, 0] = 0.0
        def operation():
            fitted = np.linalg.solve(train.T @ train + penalty, train.T @ y_train)
            return query @ fitted
        for _ in range(3):
            operation()
        timings = []
        if tracemalloc.is_tracing():
            raise RuntimeError("S4 requires tracemalloc to be inactive before measurement")
        tracemalloc.start()
        try:
            for _ in range(repetitions):
                started = time.perf_counter()
                prediction = operation()
                timings.append(time.perf_counter() - started)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        fitted = np.linalg.solve(train.T @ train + penalty, train.T @ y_train)
        residual = query @ fitted - y_query
        rows.append({
            "method": method, "repetitions": repetitions,
            "mean_wall_seconds": statistics.fmean(timings),
            "median_wall_seconds": statistics.median(timings),
            "wall_seconds_sd": statistics.pstdev(timings),
            "peak_traced_python_bytes": int(peak),
            "design_columns_including_intercept": int(train.shape[1]),
            "trainable_parameters": int(train.shape[1]),
            "query_mse": float(np.mean(residual ** 2)),
            "measurement_scope": "single-process CPU wall time and Python tracemalloc; no FLOPs/energy claim",
        })
    return rows


# S6: shared frozen relation dictionary across four synthetic task families ----

S6_FAMILIES = ("molecular_graph", "non_molecular_graph", "tabular", "sequence")
S6_TRUE_PAIRS = {
    "molecular_graph": (0, 1),
    "non_molecular_graph": (2, 3),
    "tabular": (4, 5),
    "sequence": (0, 3),
}


def _s6_features(family: str, rng, count: int, dimension: int = 8):
    raw = rng.normal(size=(count, dimension))
    if family == "molecular_graph":
        adjacency = np.eye(dimension) * 0.5
        for index in range(dimension):
            adjacency[index, (index + 1) % dimension] = 0.25
            adjacency[index, (index - 1) % dimension] = 0.25
        return raw @ adjacency
    if family == "non_molecular_graph":
        communities = np.repeat(np.arange(4), 2)
        latent = rng.normal(size=(count, 4))
        return raw + 0.45 * latent[:, communities]
    if family == "tabular":
        return np.sign(raw) * (np.exp(np.minimum(np.abs(raw) * 0.35, 4.0)) - 1.0)
    if family == "sequence":
        output = raw.copy()
        for column in range(1, dimension):
            output[:, column] += 0.65 * output[:, column - 1]
        return output
    raise ValueError(f"unknown family: {family}")


def _s6_episode(family: str, seed: int, support_size: int = 32, query_size: int = 128):
    rng = np.random.default_rng(seed)
    dimension = 8
    x_support = _s6_features(family, rng, support_size, dimension)
    x_query = _s6_features(family, rng, query_size, dimension)
    linear_weights = np.asarray([0.3, -0.2, 0.15, 0.25, -0.1, 0.2, 0.1, -0.15])
    pair = S6_TRUE_PAIRS[family]
    def target(x):
        return (x @ linear_weights + 0.7 * x[:, pair[0]] * x[:, pair[1]]
                + rng.normal(scale=0.15, size=len(x)))
    return x_support, target(x_support), x_query, target(x_query)


def _s6_design(x, pairs):
    cross = np.column_stack([x[:, a] * x[:, b] for a, b in pairs]) if pairs else np.empty((len(x), 0))
    return np.column_stack((np.ones(len(x)), x, cross))


def _s6_ridge(episode, pairs):
    xs, ys, xq, yq = episode
    train, query = _s6_design(xs, pairs), _s6_design(xq, pairs)
    penalty = np.eye(train.shape[1]) * 0.2
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(train.T @ train + penalty, train.T @ ys)
    return float(np.mean((query @ coefficients - yq) ** 2))


def run_s6(*, seeds: int = 30, discovery_episodes_per_family: int = 6,
           query_episodes_per_family: int = 12):
    if seeds < 2 or discovery_episodes_per_family < 2 or query_episodes_per_family < 2:
        raise ValueError("S6 requires >=2 seeds and >=2 episodes per family")
    all_pairs = list(combinations(range(8), 2))
    runs, summaries = [], []
    for seed in range(seeds):
        discovery = {
            family: [
                _s6_episode(family, seed * 100_003 + family_index * 1_009 + episode)
                for episode in range(discovery_episodes_per_family)
            ]
            for family_index, family in enumerate(S6_FAMILIES)
        }
        scores = []
        for pair in all_pairs:
            per_family = []
            for family in S6_FAMILIES:
                gains = [
                    _s6_ridge(episode, ()) - _s6_ridge(episode, (pair,))
                    for episode in discovery[family]
                ]
                per_family.append(statistics.fmean(gains))
            scores.append((statistics.fmean(per_family), pair))
        selected_pairs = tuple(pair for _, pair in sorted(scores, reverse=True)[:4])
        core_payload = json.dumps(sorted(selected_pairs), separators=(",", ":"))
        core_id = hashlib.sha256(core_payload.encode()).hexdigest()[:16]
        for family_index, family in enumerate(S6_FAMILIES):
            query_episodes = [
                _s6_episode(
                    family,
                    9_000_000 + seed * 100_003 + family_index * 1_009 + episode,
                )
                for episode in range(query_episodes_per_family)
            ]
            for episode_index, episode in enumerate(query_episodes):
                linear_loss = _s6_ridge(episode, ())
                selected_loss = _s6_ridge(episode, selected_pairs)
                all_pairs_loss = _s6_ridge(episode, all_pairs)
                runs.append({
                    "seed": seed, "family": family, "episode": episode_index,
                    "frozen_core_id": core_id,
                    "selected_pairs": ";".join(f"{a}-{b}" for a, b in selected_pairs),
                    "linear_query_mse": linear_loss,
                    "shared_relation_core_query_mse": selected_loss,
                    "all_pairwise_query_mse": all_pairs_loss,
                    "paired_gain_shared_core": linear_loss - selected_loss,
                    "paired_gain_all_pairs": linear_loss - all_pairs_loss,
                })
    for family in S6_FAMILIES:
        group = [row for row in runs if row["family"] == family]
        for method, key in (
            ("shared_relation_core", "paired_gain_shared_core"),
            ("all_pairwise", "paired_gain_all_pairs"),
        ):
            # Query episodes share the discovery-selected core within a seed.
            # Aggregate within seed first; seeds are the independent replicates.
            seed_means = [
                statistics.fmean(row[key] for row in group if row["seed"] == seed)
                for seed in range(seeds)
            ]
            mean = statistics.fmean(seed_means)
            se = statistics.stdev(seed_means) / math.sqrt(len(seed_means))
            loss_key = (
                "shared_relation_core_query_mse" if method == "shared_relation_core"
                else "all_pairwise_query_mse"
            )
            seed_loss_means = [
                statistics.fmean(row[loss_key] for row in group if row["seed"] == seed)
                for seed in range(seeds)
            ]
            summaries.append({
                "family": family, "method": method,
                "query_episodes": len(group), "independent_seed_clusters": seeds,
                "mean_gain_over_linear": mean,
                "seed_cluster_normal_95ci": [mean - 1.96 * se, mean + 1.96 * se],
                "mean_query_mse": statistics.fmean(seed_loss_means),
            })
    return runs, summaries


def _write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"cannot write empty result table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_all(*, s2_seeds: int = 30, s3_seeds: int = 50,
            s4_repetitions: int = 40, s5_seeds: int = 100,
            s6_seeds: int = 30, output_dir: str = "milestone-results"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    s2_runs, s2_summary = run_s2(seeds=s2_seeds)
    s3_runs, s3_summary = run_s3_simulation(
        seeds=s3_seeds, discovery_episodes=10, validation_episodes=20,
        support_size=24, query_size=128, noise=0.1,
    )
    s4_rows = run_s4(repetitions=s4_repetitions)
    s5_cfg = S5Config(
        seeds=s5_seeds, support_tasks=80, query_tasks=250,
        output_dir=str(output / "s5-internal"),
    )
    s5_runs, s5_summary = run_s5_benchmark(s5_cfg)
    s6_runs, s6_summary = run_s6(seeds=s6_seeds)
    _write_csv(output / "s2-runs.csv", s2_runs)
    _write_csv(output / "s2-summary.csv", s2_summary)
    _write_csv(output / "s3-runs.csv", s3_runs)
    _write_csv(output / "s3-summary.csv", s3_summary)
    _write_csv(output / "s4-efficiency.csv", s4_rows)
    _write_csv(output / "s5-reliability.csv", s5_summary)
    _write_csv(output / "s6-runs.csv", s6_runs)
    _write_csv(output / "s6-summary.csv", s6_summary)
    result = {
        "status": "exploratory_synthetic_experiments",
        "warning": (
            "These runs validate mechanisms on generated tasks only. They do not "
            "establish real-world milestone success, causal effects, or superiority."
        ),
        "configuration": {
            "s2_seeds": s2_seeds, "s3_seeds": s3_seeds,
            "s4_repetitions": s4_repetitions, "s5_seeds": s5_seeds,
            "s6_seeds": s6_seeds,
        },
        "S2": {"runs": len(s2_runs), "summary": s2_summary},
        "S3": {"runs": len(s3_runs), "summary": s3_summary},
        "S4": {"summary": s4_rows},
        "S5": {"runs": len(s5_runs), "summary": s5_summary},
        "S6": {"runs": len(s6_runs), "summary": s6_summary},
    }
    (output / "milestone-results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-seeds", type=int, default=30)
    parser.add_argument("--s3-seeds", type=int, default=50)
    parser.add_argument("--s4-repetitions", type=int, default=40)
    parser.add_argument("--s5-seeds", type=int, default=100)
    parser.add_argument("--s6-seeds", type=int, default=30)
    parser.add_argument("--output-dir", default="milestone-results")
    args = parser.parse_args(argv)
    result = run_all(
        s2_seeds=args.s2_seeds, s3_seeds=args.s3_seeds,
        s4_repetitions=args.s4_repetitions, s5_seeds=args.s5_seeds,
        s6_seeds=args.s6_seeds, output_dir=args.output_dir,
    )
    for name in ("S2", "S3", "S4", "S5", "S6"):
        print(f"{name}: {result[name]}")
    print(f"Artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()
