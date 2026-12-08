"""Real-data domain-incremental S2 pilot on scikit-learn's digits dataset.

Four rotated views of the same held-out-split handwritten-digit dataset form a
small controlled domain stream. This is a real dataset with synthetic domain
transformations, not a natural continual-learning benchmark.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
from scipy.stats import t as student_t

from rid.core import compute_flis
from rid.structure import RIDStructure, Relationship, StructuralIntervention


CANDIDATE_EDGES = ((27, 28), (27, 35), (28, 36), (35, 36))
METHODS = (
    "finetune",
    "uniform_replay",
    "diagonal_ewc",
    "rid_structure_finetune",
    "matched_nonrelational_finetune",
    "rid_structure_ewc",
    "matched_nonrelational_ewc",
)


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _fit_probe(x_train, y_train, x_eval, y_eval, epochs=30):
    """Small deterministic softmax probe used only for first-task discovery."""
    classes = np.arange(10)
    weights = np.zeros((x_train.shape[1], 10), dtype=float)
    bias = np.zeros(10, dtype=float)
    one_hot = np.eye(10)[y_train]
    for _ in range(epochs):
        probs = _softmax(x_train @ weights + bias)
        grad_w = x_train.T @ (probs - one_hot) / len(x_train) + 1e-3 * weights
        grad_b = (probs - one_hot).mean(axis=0)
        weights -= 0.15 * grad_w
        bias -= 0.15 * grad_b
    probs = _softmax(x_eval @ weights + bias)
    return float(log_loss(y_eval, probs, labels=classes))


def _load_domain_stream(seed):
    data = load_digits()
    images = data.images.astype(np.float64) / 16.0
    labels = data.target.astype(int)
    train_ids, test_ids = train_test_split(
        np.arange(len(labels)), test_size=0.25, random_state=seed,
        stratify=labels,
    )
    train_domains, test_domains = [], []
    for turns in range(4):
        train_images = np.rot90(images[train_ids], k=turns, axes=(1, 2)).copy()
        test_images = np.rot90(images[test_ids], k=turns, axes=(1, 2)).copy()
        train_domains.append(train_images.reshape(len(train_ids), -1))
        test_domains.append(test_images.reshape(len(test_ids), -1))
    return train_domains, test_domains, labels[train_ids], labels[test_ids]


def _select_structure(x_train, y_train, seed):
    rng = np.random.default_rng(seed + 51_991)
    order = rng.permutation(len(x_train))
    midpoint = len(order) // 2
    discovery, validation = order[:midpoint], order[midpoint:]
    nodes = tuple(f"x{i}" for i in range(x_train.shape[1]))
    empty = RIDStructure(nodes)
    relationships = [
        Relationship(f"x{a}", f"x{b}", "pixel_interaction", 1.0)
        for a, b in CANDIDATE_EDGES
    ]
    losses, structures, subsets = {}, {}, {}
    for size in range(len(CANDIDATE_EDGES) + 1):
        for subset in combinations(range(len(CANDIDATE_EDGES)), size):
            structure = empty
            for index in subset:
                structure = StructuralIntervention(
                    f"pixel-edge-{index}", "add", relationships[index]
                ).apply(structure)
            x_d = np.asarray(structure.transform(x_train[discovery]))
            x_v = np.asarray(structure.transform(x_train[validation]))
            if x_d.shape[1] > x_train.shape[1]:
                extra_mean = x_d[:, x_train.shape[1]:].mean(axis=0, keepdims=True)
                extra_scale = np.maximum(
                    x_d[:, x_train.shape[1]:].std(axis=0, keepdims=True), 1e-6
                )
                x_d = np.column_stack((
                    x_d[:, :x_train.shape[1]],
                    (x_d[:, x_train.shape[1]:] - extra_mean) / extra_scale,
                ))
                x_v = np.column_stack((
                    x_v[:, :x_train.shape[1]],
                    (x_v[:, x_train.shape[1]:] - extra_mean) / extra_scale,
                ))
            coalition = frozenset(f"r{i}" for i in subset)
            losses[coalition] = _fit_probe(
                x_d, y_train[discovery], x_v, y_train[validation]
            )
            structures[coalition] = structure
            subsets[coalition] = subset
    ids = tuple(f"r{i}" for i in range(len(CANDIDATE_EDGES)))
    flis = compute_flis(losses, ids)
    baseline = losses[frozenset()]
    ranked = []
    for coalition, loss in losses.items():
        improvement = flis.reconstructed_improvement(coalition)
        penalized = improvement - 0.001 * len(coalition)
        ranked.append((penalized, improvement, -len(coalition),
                       tuple(sorted(coalition)), coalition))
    _, _, _, _, chosen = max(ranked)
    structure = structures[chosen]
    selected = subsets[chosen]
    return structure, {
        "selected_relationships": [
            f"{CANDIDATE_EDGES[i][0]}-{CANDIDATE_EDGES[i][1]}"
            for i in selected
        ],
        "selected_relation_count": len(selected),
        "discovery_validation_loss_empty": baseline,
        "discovery_validation_loss_selected": losses[chosen],
        "flis_interactions": {
            ",".join(sorted(key)): float(value)
            for key, value in flis.interactions.items()
        },
        "selection_split": "first rotation training split only",
    }


def _make_feature_maps(train_domains, test_domains, structure):
    rid_train_raw = [np.asarray(structure.transform(x)) for x in train_domains]
    rid_test_raw = [np.asarray(structure.transform(x)) for x in test_domains]
    k = len(structure.relationships)
    if k:
        rid_mean = rid_train_raw[0][:, 64:].mean(axis=0, keepdims=True)
        rid_scale = np.maximum(
            rid_train_raw[0][:, 64:].std(axis=0, keepdims=True), 1e-6
        )
        rid_train = [
            np.column_stack((x[:, :64], (x[:, 64:] - rid_mean) / rid_scale))
            for x in rid_train_raw
        ]
        rid_test = [
            np.column_stack((x[:, :64], (x[:, 64:] - rid_mean) / rid_scale))
            for x in rid_test_raw
        ]
    else:
        rid_train, rid_test = rid_train_raw, rid_test_raw

    selected_pairs = [
        (int(rel.source[1:]), int(rel.target[1:]))
        for rel in structure.relationships
    ]

    def control_channels(x):
        if not selected_pairs:
            return np.empty((len(x), 0))
        return np.column_stack([
            0.5 * (x[:, left] ** 2 + x[:, right] ** 2)
            for left, right in selected_pairs
        ])

    first_channels = control_channels(train_domains[0])
    square_mean = first_channels.mean(axis=0, keepdims=True)
    square_scale = np.maximum(first_channels.std(axis=0, keepdims=True), 1e-6)

    def raw_control(x):
        channels = control_channels(x)
        standardized = (channels - square_mean) / square_scale
        if k > 1:
            interactions = np.column_stack([
                standardized[:, i] * standardized[:, j]
                for i, j in combinations(range(k), 2)
            ])
        else:
            interactions = np.empty((len(x), 0))
        return np.column_stack((x, standardized, interactions))

    control_train_raw = [raw_control(x) for x in train_domains]
    control_test_raw = [raw_control(x) for x in test_domains]
    if k > 1:
        first_standardized = (first_channels - square_mean) / square_scale
        first_pair = np.column_stack([
            first_standardized[:, i] * first_standardized[:, j]
            for i, j in combinations(range(k), 2)
        ])
        pair_mean = first_pair.mean(axis=0, keepdims=True)
        pair_scale = np.maximum(first_pair.std(axis=0, keepdims=True), 1e-6)

        def standardize_pairs(collection):
            result = []
            for raw in collection:
                base = raw[:, :64 + k]
                pair = raw[:, 64 + k:]
                result.append(np.column_stack((base, (pair - pair_mean) / pair_scale)))
            return result

        control_train = standardize_pairs(control_train_raw)
        control_test = standardize_pairs(control_test_raw)
    else:
        control_train, control_test = control_train_raw, control_test_raw
    return rid_train, rid_test, control_train, control_test, {
        "rid_added_features": rid_train[0].shape[1] - 64,
        "control_added_features": control_train[0].shape[1] - 64,
    }

def _fisher_diagonal(x, y, weights, bias):
    probs = _softmax(x @ weights + bias)
    # Diagonal Fisher for softmax-linear weights and bias.
    fisher_w = np.zeros_like(weights)
    for cls in range(10):
        fisher_w[:, cls] = np.mean(
            (x ** 2) * (probs[:, cls] * (1.0 - probs[:, cls]))[:, None],
            axis=0,
        )
    fisher_b = np.mean(probs * (1.0 - probs), axis=0)
    return fisher_w, fisher_b


def _train_stream(train_domains, test_domains, y_train, y_test, *, method, seed,
                  epochs=8, batch_size=64, memory_per_domain=20, ewc_lambda=0.2):
    rng = np.random.default_rng(seed + 7_777)
    feature_dim = train_domains[0].shape[1]
    weights = np.zeros((feature_dim, 10), dtype=float)
    bias = np.zeros(10, dtype=float)
    anchors = []
    memory_x, memory_y = [], []
    risk_matrix = np.full((4, 4), np.nan)
    acquisition = []
    for task_idx in range(4):
        x_current = train_domains[task_idx]
        y_current = y_train
        x_fit, y_fit = x_current, y_current
        if method == "uniform_replay" and memory_x:
            x_fit = np.vstack((x_fit, *memory_x))
            y_fit = np.concatenate((y_fit, *memory_y))
        for _ in range(epochs):
            order = rng.permutation(len(x_fit))
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                xb, yb = x_fit[batch], y_fit[batch]
                probs = _softmax(xb @ weights + bias)
                targets = np.eye(10)[yb]
                grad_w = xb.T @ (probs - targets) / len(batch) + 1e-3 * weights
                grad_b = (probs - targets).mean(axis=0)
                if method in {"diagonal_ewc", "rid_structure_ewc",
                              "matched_nonrelational_ewc"} and anchors:
                    for fisher_w, fisher_b, anchor_w, anchor_b in anchors:
                        grad_w += ewc_lambda * fisher_w * (weights - anchor_w)
                        grad_b += ewc_lambda * fisher_b * (bias - anchor_b)
                weights -= 0.03 * grad_w
                bias -= 0.03 * grad_b
        # Record risks on every fixed domain query bank after this update.
        for domain_idx in range(task_idx + 1):
            probs = _softmax(test_domains[domain_idx] @ weights + bias)
            risk_matrix[task_idx, domain_idx] = log_loss(
                y_test, probs, labels=np.arange(10)
            )
        acquisition.append(risk_matrix[task_idx, task_idx])
        if method in {"diagonal_ewc", "rid_structure_ewc",
                      "matched_nonrelational_ewc"}:
            fisher_w, fisher_b = _fisher_diagonal(
                x_current, y_current, weights, bias
            )
            anchors.append((fisher_w, fisher_b, weights.copy(), bias.copy()))
        if method == "uniform_replay":
            selected = rng.choice(
                len(x_current), size=min(memory_per_domain, len(x_current)),
                replace=False,
            )
            memory_x.append(x_current[selected].copy())
            memory_y.append(y_current[selected].copy())
    initial = np.diag(risk_matrix)
    final = risk_matrix[3, :]
    old = np.arange(3)
    forgetting = float(np.mean(final[old] - initial[old]))
    return {
        "mean_forgetting": forgetting,
        "final_old_task_risk": float(np.mean(final[old])),
        "acquisition_risk": float(np.mean(acquisition)),
        "final_mean_all_domain_risk": float(np.mean(final)),
        "risk_matrix": [
            [float(value) if np.isfinite(value) else None for value in row]
            for row in risk_matrix
        ],
        "max_memory_examples": int(sum(len(x) for x in memory_x)),
    }


def _paired_seed_contrasts(rows):
    from collections import defaultdict

    by_seed = defaultdict(dict)
    for row in rows:
        by_seed[int(row["seed"])][row["method"]] = row
    comparisons = (
        ("rid_structure_finetune", "matched_nonrelational_finetune"),
        ("rid_structure_ewc", "matched_nonrelational_ewc"),
        ("rid_structure_ewc", "rid_structure_finetune"),
        ("diagonal_ewc", "finetune"),
        ("uniform_replay", "finetune"),
    )
    metrics = ("mean_forgetting", "final_old_task_risk", "acquisition_risk")
    output = []
    for left, right in comparisons:
        shared = sorted(
            seed for seed, methods in by_seed.items()
            if left in methods and right in methods
        )
        for metric in metrics:
            differences = np.asarray([
                by_seed[seed][left][metric] - by_seed[seed][right][metric]
                for seed in shared
            ], dtype=float)
            if differences.size < 2:
                mean = lower = upper = float("nan")
            else:
                mean = float(differences.mean())
                standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
                critical = float(student_t.ppf(0.975, differences.size - 1))
                lower = mean - critical * standard_error
                upper = mean + critical * standard_error
            output.append({
                "left_method": left,
                "right_method": right,
                "metric": metric,
                "estimand": "paired left-minus-right difference; independent unit is split seed",
                "n_independent_seeds": int(differences.size),
                "mean_difference": mean,
                "t_interval_95_lower": float(lower),
                "t_interval_95_upper": float(upper),
                "positive_favors": right,
                "negative_favors": left,
            })
    return output


def run_real_digits_s2(*, seeds=10, epochs=8, batch_size=64):
    if seeds < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("seeds must be >=2 and epochs/batch_size positive")
    rows = []
    for seed in range(seeds):
        train_domains, test_domains, y_train, y_test = _load_domain_stream(seed)
        structure, audit = _select_structure(train_domains[0], y_train, seed)
        rid_tr, rid_te, ctrl_tr, ctrl_te, feature_audit = _make_feature_maps(
            train_domains, test_domains, structure
        )
        feature_sets = {
            "finetune": (train_domains, test_domains),
            "uniform_replay": (train_domains, test_domains),
            "diagonal_ewc": (train_domains, test_domains),
            "rid_structure_finetune": (rid_tr, rid_te),
            "matched_nonrelational_finetune": (ctrl_tr, ctrl_te),
            "rid_structure_ewc": (rid_tr, rid_te),
            "matched_nonrelational_ewc": (ctrl_tr, ctrl_te),
        }
        for method in METHODS:
            x_tr, x_te = feature_sets[method]
            result = _train_stream(
                x_tr, x_te, y_train, y_test, method=method,
                seed=seed * 1009, epochs=epochs,
                batch_size=batch_size,
            )
            rows.append({
                "seed": seed, "method": method,
                "selected_relationships_json": json.dumps(audit["selected_relationships"]),
                "selected_relation_count": audit["selected_relation_count"],
                **feature_audit, **result,
            })
    summary = []
    for method in METHODS:
        values = [row for row in rows if row["method"] == method]
        summary.append({
            "method": method,
            "seeds": len(values),
            **{
                metric: float(np.mean([row[metric] for row in values]))
                for metric in ("mean_forgetting", "final_old_task_risk",
                               "acquisition_risk", "final_mean_all_domain_risk")
            },
            "mean_max_memory_examples": float(np.mean([
                row["max_memory_examples"] for row in values
            ])),
        })
    paired_comparisons = _paired_seed_contrasts(rows)
    return rows, summary, paired_comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="s2-real-digits-results")
    args = parser.parse_args(argv)
    rows, summary, paired_comparisons = run_real_digits_s2(
        seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (out / "paired-comparisons.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_comparisons[0]))
        writer.writeheader()
        writer.writerows(paired_comparisons)
    (out / "results.json").write_text(json.dumps({
        "dataset": "scikit-learn handwritten digits",
        "domain_stream": "four 90-degree rotations",
        "seeds": args.seeds, "epochs": args.epochs,
        "summary": summary, "paired_comparisons": paired_comparisons, "runs": rows,
    }, indent=2, allow_nan=False) + "\n")
    print("S2 real-data exploratory pilot completed.")
    for row in summary:
        print(row)
    print("Paired seed-level contrasts:")
    for row in paired_comparisons:
        print(row)


if __name__ == "__main__":
    main()
