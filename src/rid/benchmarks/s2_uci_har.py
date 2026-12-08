"""Subject-incremental S2 pilot on the UCI Human Activity Recognition dataset.

The official subject-disjoint train/test split is preserved. Training subjects
form sequential tasks; each subject's training rows are split into task-train
and within-subject query partitions. The official test subjects are never used
for structure selection or updates and provide a final external-subject check.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from rid.core import compute_flis
from rid.structure import RIDStructure, Relationship, StructuralIntervention


CANDIDATE_FEATURE_PAIRS = (
    ("tBodyAcc-mean()-X", "tBodyAcc-mean()-Y"),
    ("tBodyAcc-mean()-X", "tBodyAcc-mean()-Z"),
    ("tGravityAcc-mean()-X", "tGravityAcc-mean()-Y"),
    ("tBodyGyro-mean()-X", "tBodyGyro-mean()-Y"),
)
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


def _read_features(data_dir):
    root = Path(data_dir)
    if (root / "UCI HAR Dataset").is_dir():
        root = root / "UCI HAR Dataset"
    feature_file = root / "features.txt"
    if not feature_file.exists():
        matches = list(root.rglob("features.txt"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one UCI HAR features.txt under {root}; found {len(matches)}"
            )
        feature_file = matches[0]
        root = feature_file.parent
    names = []
    for line in feature_file.read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            names.append(parts[1])
    if len(names) != 561:
        raise ValueError(f"expected 561 UCI HAR feature names, found {len(names)}")
    indices = {}
    for feature_name in {name for pair in CANDIDATE_FEATURE_PAIRS for name in pair}:
        matches = [i for i, name in enumerate(names) if name == feature_name]
        if not matches:
            raise ValueError(f"required semantic feature is missing: {feature_name}")
        indices[feature_name] = matches[0]

    def load_split(split):
        folder = root / split
        x = np.loadtxt(folder / f"X_{split}.txt", dtype=np.float64)
        y = np.loadtxt(folder / f"y_{split}.txt", dtype=np.int64).reshape(-1) - 1
        subjects = np.loadtxt(
            folder / f"subject_{split}.txt", dtype=np.int64
        ).reshape(-1)
        if x.shape != (len(y), 561) or len(subjects) != len(y):
            raise ValueError(f"misaligned UCI HAR {split} arrays")
        if not np.isfinite(x).all() or not set(np.unique(y)).issubset(set(range(6))):
            raise ValueError(f"invalid UCI HAR {split} values")
        return x, y, subjects

    x_train, y_train, subjects_train = load_split("train")
    x_test, y_test, subjects_test = load_split("test")
    if set(np.unique(subjects_train)) & set(np.unique(subjects_test)):
        raise ValueError("official UCI HAR train/test subject split is not disjoint")
    pairs = tuple(
        (indices[left], indices[right]) for left, right in CANDIDATE_FEATURE_PAIRS
    )
    return root, x_train, y_train, subjects_train, x_test, y_test, subjects_test, pairs


def _subject_domains(x, y, subjects, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(subjects))
    train_domains, query_domains = [], []
    train_labels, query_labels = [], []
    for subject in order:
        indices = np.flatnonzero(subjects == subject)
        local_train, local_query = train_test_split(
            indices, test_size=0.25, random_state=seed + int(subject),
            stratify=y[indices],
        )
        train_domains.append(x[local_train])
        query_domains.append(x[local_query])
        train_labels.append(y[local_train])
        query_labels.append(y[local_query])
    return (
        train_domains, train_labels, query_domains, query_labels,
        [int(value) for value in order],
    )


def _select_structure(x, y, pairs, seed):
    rng = np.random.default_rng(seed + 31_337)
    order = rng.permutation(len(x))
    discovery, validation = order[:len(order) // 2], order[len(order) // 2:]
    nodes = tuple(f"x{i}" for i in range(x.shape[1]))
    empty = RIDStructure(nodes)
    relationships = tuple(
        Relationship(f"x{left}", f"x{right}", "sensor_interaction", 1.0)
        for left, right in pairs
    )
    losses, structures, subsets = {}, {}, {}
    for size in range(len(relationships) + 1):
        for subset in combinations(range(len(relationships)), size):
            structure = empty
            for index in subset:
                structure = StructuralIntervention(
                    f"sensor-edge-{index}", "add", relationships[index]
                ).apply(structure)
            x_discovery = np.asarray(structure.transform(x[discovery]))
            x_validation = np.asarray(structure.transform(x[validation]))
            if x_discovery.shape[1] > x.shape[1]:
                mean = x_discovery[:, x.shape[1]:].mean(axis=0, keepdims=True)
                scale = np.maximum(
                    x_discovery[:, x.shape[1]:].std(axis=0, keepdims=True), 1e-6
                )
                x_discovery = np.column_stack((
                    x_discovery[:, :x.shape[1]],
                    (x_discovery[:, x.shape[1]:] - mean) / scale,
                ))
                x_validation = np.column_stack((
                    x_validation[:, :x.shape[1]],
                    (x_validation[:, x.shape[1]:] - mean) / scale,
                ))
            estimator = LogisticRegression(
                C=0.1, solver="lbfgs", max_iter=250, random_state=seed
            ).fit(x_discovery, y[discovery])
            probabilities = estimator.predict_proba(x_validation)
            loss = log_loss(y[validation], probabilities, labels=np.arange(6))
            coalition = frozenset(f"r{i}" for i in subset)
            losses[coalition] = float(loss)
            structures[coalition] = structure
            subsets[coalition] = subset
    ids = tuple(f"r{i}" for i in range(len(relationships)))
    flis = compute_flis(losses, ids)
    ranked = []
    for coalition, loss in losses.items():
        improvement = flis.reconstructed_improvement(coalition)
        score = improvement - 0.001 * len(coalition)
        ranked.append((score, improvement, -len(coalition), tuple(sorted(coalition)), coalition))
    chosen = max(ranked)[-1]
    selected = subsets[chosen]
    return structures[chosen], {
        "selected_relationships": [
            f"{pairs[i][0]}-{pairs[i][1]}" for i in selected
        ],
        "selected_relation_count": len(selected),
        "flis_interactions": {
            ",".join(sorted(key)): float(value)
            for key, value in flis.interactions.items()
        },
        "selection_split": "first training subject only; discovery/validation split",
    }


def _make_features(train_domains, query_domains, external_x, structure, pairs):
    rid_train_raw = [np.asarray(structure.transform(x)) for x in train_domains]
    rid_query_raw = [np.asarray(structure.transform(x)) for x in query_domains]
    rid_external_raw = np.asarray(structure.transform(external_x))
    k = len(structure.relationships)
    base_dim = train_domains[0].shape[1]
    if k:
        rid_mean = rid_train_raw[0][:, base_dim:].mean(axis=0, keepdims=True)
        rid_scale = np.maximum(
            rid_train_raw[0][:, base_dim:].std(axis=0, keepdims=True), 1e-6
        )
        rid_train = [
            np.column_stack((x[:, :base_dim], (x[:, base_dim:] - rid_mean) / rid_scale))
            for x in rid_train_raw
        ]
        rid_query = [
            np.column_stack((x[:, :base_dim], (x[:, base_dim:] - rid_mean) / rid_scale))
            for x in rid_query_raw
        ]
        rid_external = np.column_stack((
            rid_external_raw[:, :base_dim],
            (rid_external_raw[:, base_dim:] - rid_mean) / rid_scale,
        ))
    else:
        rid_train, rid_query, rid_external = (
            rid_train_raw, rid_query_raw, rid_external_raw
        )

    selected_feature_pairs = [
        (int(relationship.source[1:]), int(relationship.target[1:]))
        for relationship in structure.relationships
    ]
    def raw_control(x):
        squares = np.column_stack([
            0.5 * (x[:, left] ** 2 + x[:, right] ** 2)
            for left, right in selected_feature_pairs
        ]) if selected_feature_pairs else np.empty((len(x), 0))
        return np.column_stack((
            x,
            (squares - square_mean) / square_scale,
            np.column_stack([
                ((squares[:, i] - square_mean[0, i]) / square_scale[0, i])
                * ((squares[:, j] - square_mean[0, j]) / square_scale[0, j])
                for i, j in combinations(range(len(selected_feature_pairs)), 2)
            ]) if len(selected_feature_pairs) > 1 else np.empty((len(x), 0)),
        ))

    first_squares = np.column_stack([
        0.5 * (train_domains[0][:, left] ** 2 + train_domains[0][:, right] ** 2)
        for left, right in selected_feature_pairs
    ]) if selected_feature_pairs else np.empty((len(train_domains[0]), 0))
    square_mean = first_squares.mean(axis=0, keepdims=True)
    square_scale = np.maximum(first_squares.std(axis=0, keepdims=True), 1e-6)
    control_train_raw = [raw_control(x) for x in train_domains]
    control_query_raw = [raw_control(x) for x in query_domains]
    control_external_raw = raw_control(external_x)
    if len(selected_feature_pairs) > 1:
        first_sq = (first_squares - square_mean) / square_scale
        first_pairs = np.column_stack([
            first_sq[:, i] * first_sq[:, j]
            for i, j in combinations(range(first_sq.shape[1]), 2)
        ])
        pair_mean = first_pairs.mean(axis=0, keepdims=True)
        pair_scale = np.maximum(first_pairs.std(axis=0, keepdims=True), 1e-6)
        def normalize_pair(collection):
            result = []
            for raw in collection:
                base = raw[:, :base_dim + len(selected_feature_pairs)]
                pair = raw[:, base_dim + len(selected_feature_pairs):]
                result.append(np.column_stack((base, (pair - pair_mean) / pair_scale)))
            return result
        control_train = normalize_pair(control_train_raw)
        control_query = normalize_pair(control_query_raw)
        base_external = control_external_raw[:, :base_dim + len(selected_feature_pairs)]
        pair_external = control_external_raw[:, base_dim + len(selected_feature_pairs):]
        control_external = np.column_stack((
            base_external, (pair_external - pair_mean) / pair_scale
        ))
    else:
        control_train, control_query = control_train_raw, control_query_raw
        control_external = control_external_raw
    return rid_train, rid_query, rid_external, control_train, control_query, control_external, {
        "rid_added_features": rid_train[0].shape[1] - base_dim,
        "control_added_features": control_train[0].shape[1] - base_dim,
        "matched_feature_count": rid_train[0].shape[1] == control_train[0].shape[1],
    }


def _fisher_diagonal(x, y, weights, bias):
    probabilities = _softmax(x @ weights + bias)
    fisher_w = np.zeros_like(weights)
    for cls in range(6):
        fisher_w[:, cls] = np.mean(
            (x ** 2) * (
                probabilities[:, cls] * (1.0 - probabilities[:, cls])
            )[:, None],
            axis=0,
        )
    return fisher_w, np.mean(probabilities * (1.0 - probabilities), axis=0)


def _train_stream(train_domains, train_labels, query_domains, query_labels,
                  external_x, external_y, *, method, seed, epochs, batch_size,
                  memory_cap=80, ewc_lambda=0.1):
    rng = np.random.default_rng(seed)
    weights = np.zeros((train_domains[0].shape[1], 6), dtype=float)
    bias = np.zeros(6, dtype=float)
    anchors, memory_x, memory_y = [], [], []
    n_tasks = len(train_domains)
    risk = np.full((n_tasks, n_tasks), np.nan)
    acquisition = []
    for task_idx, (x_current, y_current) in enumerate(zip(train_domains, train_labels)):
        x_fit, y_fit = x_current, y_current
        if method == "uniform_replay" and memory_x:
            x_fit = np.vstack((x_fit, *memory_x))
            y_fit = np.concatenate((y_fit, *memory_y))
        for _ in range(epochs):
            order = rng.permutation(len(x_fit))
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                xb, yb = x_fit[batch], y_fit[batch]
                probabilities = _softmax(xb @ weights + bias)
                targets = np.eye(6)[yb]
                grad_w = xb.T @ (probabilities - targets) / len(batch) + 1e-4 * weights
                grad_b = (probabilities - targets).mean(axis=0)
                if method in {"diagonal_ewc", "rid_structure_ewc",
                              "matched_nonrelational_ewc"} and anchors:
                    for fisher_w, fisher_b, anchor_w, anchor_b in anchors:
                        grad_w += ewc_lambda * fisher_w * (weights - anchor_w)
                        grad_b += ewc_lambda * fisher_b * (bias - anchor_b)
                weights -= 0.015 * grad_w
                bias -= 0.015 * grad_b
        for old_idx in range(task_idx + 1):
            probs = _softmax(query_domains[old_idx] @ weights + bias)
            risk[task_idx, old_idx] = log_loss(
                query_labels[old_idx], probs, labels=np.arange(6)
            )
        acquisition.append(risk[task_idx, task_idx])
        if method in {"diagonal_ewc", "rid_structure_ewc",
                      "matched_nonrelational_ewc"}:
            fisher_w, fisher_b = _fisher_diagonal(
                x_current, y_current, weights, bias
            )
            anchors.append((fisher_w, fisher_b, weights.copy(), bias.copy()))
        if method == "uniform_replay":
            take = min(4, len(x_current))
            chosen = rng.choice(len(x_current), size=take, replace=False)
            memory_x.append(x_current[chosen].copy())
            memory_y.append(y_current[chosen].copy())
            total = sum(len(values) for values in memory_x)
            if total > memory_cap:
                all_x, all_y = np.vstack(memory_x), np.concatenate(memory_y)
                keep = rng.choice(len(all_x), size=memory_cap, replace=False)
                memory_x, memory_y = [all_x[keep]], [all_y[keep]]
    final = risk[-1]
    old = np.arange(max(0, n_tasks - 1))
    forgetting = float(np.mean(final[old] - np.diag(risk)[old])) if len(old) else 0.0
    external_probs = _softmax(external_x @ weights + bias)
    return {
        "mean_forgetting": forgetting,
        "final_old_task_risk": float(np.mean(final[old])) if len(old) else 0.0,
        "acquisition_risk": float(np.mean(acquisition)),
        "final_external_subject_risk": float(log_loss(
            external_y, external_probs, labels=np.arange(6)
        )),
        "risk_matrix": [
            [float(v) if np.isfinite(v) else None for v in row] for row in risk
        ],
        "max_memory_examples": int(sum(len(v) for v in memory_x)),
    }


def _paired_seed_contrasts(rows):
    from collections import defaultdict
    grouped = defaultdict(dict)
    for row in rows:
        grouped[int(row["seed"])][row["method"]] = row
    comparisons = (
        ("rid_structure_finetune", "matched_nonrelational_finetune"),
        ("rid_structure_ewc", "matched_nonrelational_ewc"),
        ("rid_structure_ewc", "rid_structure_finetune"),
        ("diagonal_ewc", "finetune"),
        ("uniform_replay", "finetune"),
    )
    metrics = (
        "mean_forgetting", "final_old_task_risk",
        "acquisition_risk", "final_external_subject_risk",
    )
    output = []
    for left, right in comparisons:
        seeds = sorted(s for s, methods in grouped.items()
                       if left in methods and right in methods)
        for metric in metrics:
            differences = np.asarray([
                grouped[s][left][metric] - grouped[s][right][metric]
                for s in seeds
            ], dtype=float)
            mean = float(differences.mean())
            se = float(differences.std(ddof=1) / np.sqrt(len(differences)))
            critical = float(student_t.ppf(0.975, len(differences) - 1))
            output.append({
                "left_method": left, "right_method": right, "metric": metric,
                "n_independent_seeds": len(differences),
                "mean_left_minus_right": mean,
                "t_interval_95": [mean - critical * se, mean + critical * se],
                "positive_favors": right, "negative_favors": left,
            })
    return output


def run_uci_har_s2(data_dir, *, seeds=10, epochs=8, batch_size=64):
    if seeds < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("seeds must be >=2 and epochs/batch_size positive")
    (root, x_train, y_train, subjects_train, x_test, y_test,
     subjects_test, pairs) = _read_features(data_dir)
    rows = []
    for seed in range(seeds):
        (train_domains, train_labels, query_domains, query_labels,
         subject_order) = _subject_domains(x_train, y_train, subjects_train, seed)
        structure, audit = _select_structure(
            train_domains[0], train_labels[0], pairs, seed
        )
        (
            rid_train, rid_query, rid_external,
            ctrl_train, ctrl_query, ctrl_external, feature_audit
        ) = _make_features(train_domains, query_domains, x_test, structure, pairs)
        feature_sets = {
            "finetune": (train_domains, query_domains, x_test),
            "uniform_replay": (train_domains, query_domains, x_test),
            "diagonal_ewc": (train_domains, query_domains, x_test),
            "rid_structure_finetune": (rid_train, rid_query, rid_external),
            "matched_nonrelational_finetune": (ctrl_train, ctrl_query, ctrl_external),
            "rid_structure_ewc": (rid_train, rid_query, rid_external),
            "matched_nonrelational_ewc": (ctrl_train, ctrl_query, ctrl_external),
        }
        for method in METHODS:
            x_domains, q_domains, external_features = feature_sets[method]
            result = _train_stream(
                x_domains, train_labels, q_domains, query_labels,
                external_features, y_test, method=method, seed=seed * 1009,
                epochs=epochs, batch_size=batch_size,
            )
            rows.append({
                "seed": seed, "method": method,
                "training_subject_order": json.dumps(subject_order),
                "official_test_subjects": json.dumps(sorted(np.unique(subjects_test).tolist())),
                "selected_relationships_json": json.dumps(audit["selected_relationships"]),
                "selected_relation_count": audit["selected_relation_count"],
                **feature_audit, **result,
            })
    summary = []
    for method in METHODS:
        values = [row for row in rows if row["method"] == method]
        summary.append({
            "method": method, "seeds": len(values),
            **{
                metric: float(np.mean([row[metric] for row in values]))
                for metric in (
                    "mean_forgetting", "final_old_task_risk",
                    "acquisition_risk", "final_external_subject_risk",
                )
            },
        })
    return rows, summary, _paired_seed_contrasts(rows), {
        "dataset": "UCI Human Activity Recognition Using Smartphones",
        "official_train_test_subject_split_preserved": True,
        "training_subject_count": int(len(np.unique(subjects_train))),
        "external_test_subject_count": int(len(np.unique(subjects_test))),
        "training_subjects": sorted(np.unique(subjects_train).tolist()),
        "external_test_subjects": sorted(np.unique(subjects_test).tolist()),
        "feature_count": int(x_train.shape[1]),
        "candidate_semantic_feature_pairs": [list(pair) for pair in CANDIDATE_FEATURE_PAIRS],
        "candidate_feature_indices": [list(pair) for pair in pairs],
        "structure_selection": "FLIS over all 16 coalitions on first training subject only",
        "evaluation": "within-subject held-out query banks plus official held-out subjects",
        "source_directory": str(root),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="s2-uci-har-results")
    args = parser.parse_args(argv)
    rows, summary, paired, metadata = run_uci_har_s2(
        args.data_dir, seeds=args.seeds, epochs=args.epochs, batch_size=args.batch_size
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in (
        ("runs.csv", rows), ("summary.csv", summary), ("paired-comparisons.csv", paired)
    ):
        with (out / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "results.json").write_text(json.dumps({
        "metadata": metadata, "summary": summary,
        "paired_comparisons": paired, "runs": rows,
        "seeds": args.seeds, "epochs": args.epochs,
    }, indent=2, allow_nan=False) + "\n")
    print("UCI HAR S2 real-data pilot completed.")
    print(json.dumps(metadata, indent=2))
    for row in summary:
        print(row)
    for row in paired:
        print(row)


if __name__ == "__main__":
    main()
