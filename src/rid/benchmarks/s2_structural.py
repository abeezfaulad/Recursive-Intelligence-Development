"""Actual RID graph-update arm for the S2 sequential-retention pilot.

The structure is selected once from a discovery/validation split of the first
stream task, then frozen for the stream. This is an exploratory synthetic
mechanism test, not a confirmatory retention result.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np

from rid.core import compute_flis
from rid.structure import RIDStructure, Relationship, StructuralIntervention


CANDIDATE_EDGES = ((0, 1), (2, 3), (4, 5), (6, 7))


def _ridge_prediction(x_train, y_train, x_eval, ridge=0.05):
    design = np.column_stack((np.ones(len(x_train)), x_train))
    evaluation = np.column_stack((np.ones(len(x_eval)), x_eval))
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(design.T @ design / len(design) + penalty,
                               design.T @ y_train / len(design))
    return evaluation @ weights


def select_rid_structure(tasks, *, seed: int = 0):
    """Select relation additions by exact FLIS on first-task discovery data."""
    if not tasks:
        raise ValueError("tasks must not be empty")
    task = tasks[0]
    x, y = task["x_train"], task["y_train"]
    if x.shape[1] < 8 or len(x) < 12:
        raise ValueError("S2 RID selection requires >=8 features and 12 train rows")
    rng = np.random.default_rng(seed + 91_117)
    order = rng.permutation(len(x))
    midpoint = len(order) // 2
    discovery, validation = order[:midpoint], order[midpoint:]
    edges = CANDIDATE_EDGES
    nodes = tuple(f"x{i}" for i in range(x.shape[1]))
    empty = RIDStructure(nodes)
    relationships = [
        Relationship(f"x{a}", f"x{b}", "interaction", 1.0)
        for a, b in edges
    ]
    losses = {}
    structures = {}
    for size in range(len(edges) + 1):
        for subset in combinations(range(len(edges)), size):
            structure = empty
            for index in subset:
                intervention = StructuralIntervention(
                    f"add-{edges[index][0]}-{edges[index][1]}",
                    "add", relationships[index],
                )
                structure = intervention.apply(structure)
            x_discovery = np.asarray(structure.transform(x[discovery]))
            x_validation = np.asarray(structure.transform(x[validation]))
            prediction = _ridge_prediction(
                x_discovery, y[discovery], x_validation
            )
            coalition = frozenset(f"r{index}" for index in subset)
            losses[coalition] = float(np.mean((prediction - y[validation]) ** 2))
            structures[coalition] = (structure, subset)
    ids = tuple(f"r{index}" for index in range(len(edges)))
    flis = compute_flis(losses, ids)
    # FLIS reconstructs each coalition's improvement as the sum of its
    # interaction dividends. A small, fixed complexity penalty discourages
    # gratuitous edges; it is not tuned on stream evaluation outcomes.
    baseline = losses[frozenset()]
    ranked = []
    for coalition, loss in losses.items():
        improvement = flis.reconstructed_improvement(coalition)
        penalized = improvement - 0.002 * len(coalition)
        ranked.append((penalized, improvement, -len(coalition),
                       tuple(sorted(coalition)), coalition))
    _, _, _, _, chosen = max(ranked)
    structure, subset = structures[chosen]
    return structure, {
        "selected_relationships": [f"{edges[i][0]}-{edges[i][1]}" for i in subset],
        "selected_candidate_ids": sorted(chosen),
        "discovery_validation_loss_empty": baseline,
        "discovery_validation_loss_selected": losses[chosen],
        "flis_interactions": {
            ",".join(sorted(key)): float(value)
            for key, value in flis.interactions.items()
        },
        "selection_partition": "first-task train split; half discovery / half validation",
        "frozen_for_stream": True,
    }


def _transform_tasks(tasks, structure):
    transformed = []
    for task in tasks:
        x_train = np.asarray(structure.transform(task["x_train"]))
        x_eval = np.asarray(structure.transform(task["x_eval"]))
        signature = np.linalg.solve(
            x_train.T @ x_train / len(x_train) + 0.05 * np.eye(x_train.shape[1]),
            x_train.T @ task["y_train"] / len(x_train),
        )
        transformed.append({
            **task, "x_train": x_train, "x_eval": x_eval,
            "signature": signature,
        })
    return transformed


def prepare_s2_structural_arms(tasks, *, seed: int = 0):
    """Return actual RID-structure and feature-count-matched nonrelational arms."""
    structure, audit = select_rid_structure(tasks, seed=seed)
    rid_tasks = _transform_tasks(tasks, structure)
    selected_count = len(structure.relationships)
    # Parameter-count control: append the same number of squared channels and
    # all pairwise products among them, matching RIDStructure.transform's
    # appended feature count while removing graph-edge semantics.
    control_tasks = []
    for task in tasks:
        x_train, x_eval = task["x_train"], task["x_eval"]
        indices = list(range(selected_count))
        if selected_count:
            raw_square_train = x_train[:, indices] ** 2
            raw_square_eval = x_eval[:, indices] ** 2
            square_mean = raw_square_train.mean(axis=0, keepdims=True)
            square_scale = raw_square_train.std(axis=0, keepdims=True)
            square_scale = np.maximum(square_scale, 1e-6)
            square_train = (raw_square_train - square_mean) / square_scale
            square_eval = (raw_square_eval - square_mean) / square_scale
        else:
            square_train = np.empty((len(x_train), 0))
            square_eval = np.empty((len(x_eval), 0))
        if selected_count > 1:
            pair_train = np.column_stack([
                square_train[:, i] * square_train[:, j]
                for i, j in combinations(range(selected_count), 2)
            ])
            pair_eval = np.column_stack([
                square_eval[:, i] * square_eval[:, j]
                for i, j in combinations(range(selected_count), 2)
            ])
            pair_mean = pair_train.mean(axis=0, keepdims=True)
            pair_scale = np.maximum(pair_train.std(axis=0, keepdims=True), 1e-6)
            pair_train = (pair_train - pair_mean) / pair_scale
            pair_eval = (pair_eval - pair_mean) / pair_scale
        else:
            pair_train = np.empty((len(x_train), 0))
            pair_eval = np.empty((len(x_eval), 0))
        train = np.column_stack((x_train, square_train, pair_train))
        evaluation = np.column_stack((x_eval, square_eval, pair_eval))
        signature = np.linalg.solve(
            train.T @ train / len(train) + 0.05 * np.eye(train.shape[1]),
            train.T @ task["y_train"] / len(train),
        )
        control_tasks.append({
            **task, "x_train": train, "x_eval": evaluation,
            "signature": signature,
        })
    audit["selected_relation_count"] = selected_count
    audit["rid_added_feature_count"] = (
        len(rid_tasks[0]["x_train"][0]) - len(tasks[0]["x_train"][0])
    )
    audit["matched_control_added_feature_count"] = (
        len(control_tasks[0]["x_train"][0]) - len(tasks[0]["x_train"][0])
    )
    return rid_tasks, control_tasks, audit
