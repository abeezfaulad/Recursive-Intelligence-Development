"""Two-way pigeonhole bootstrap for crossed task/scaffold effects.

Rows represent one assay-task by molecular-scaffold cell and contain a paired
RID-minus-baseline risk difference. The estimand gives every task equal weight
and, within each task, gives every scaffold with observed labels equal weight.

The bootstrap independently resamples task IDs and scaffold IDs. It is a
cluster-aware descriptive inferential procedure, not automatically a valid
confidence sequence or a universal solution to arbitrary dependence. The
study-specific sampling design and simulation calibration remain mandatory.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np


def two_way_pigeonhole_bootstrap(
    rows: Iterable[Mapping],
    *,
    task_key: str = "task_id",
    scaffold_key: str = "scaffold_id",
    effect_key: str = "difference",
    n_resamples: int = 5000,
    seed: int = 2026,
    confidence: float = 0.95,
) -> dict:
    """Estimate an equal-task/equal-scaffold effect and two-way percentile interval.

    Each (task, scaffold) pair must occur exactly once. Missing cells are
    allowed; the bootstrap averages the available scaffold cells within each
    sampled task, then averages equally across the sampled task draws.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not 0.5 < float(confidence) < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")

    grouped: dict[object, dict[object, float]] = defaultdict(dict)
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each row must be a mapping")
        try:
            task = row[task_key]
            scaffold = row[scaffold_key]
            effect = float(row[effect_key])
        except KeyError as exc:
            raise ValueError(f"row is missing required key {exc.args[0]!r}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError("effect values must be finite numbers") from exc
        if task is None or scaffold is None:
            raise ValueError("task and scaffold identifiers cannot be null")
        if not np.isfinite(effect):
            raise ValueError("effect values must be finite")
        if scaffold in grouped[task]:
            raise ValueError("duplicate task/scaffold cells are not allowed")
        grouped[task][scaffold] = effect

    tasks = tuple(sorted(grouped, key=repr))
    scaffolds = tuple(sorted(
        {scaffold for cells in grouped.values() for scaffold in cells},
        key=repr,
    ))
    if len(tasks) < 2 or len(scaffolds) < 2:
        raise ValueError("at least two task clusters and two scaffold clusters are required")
    if any(not cells for cells in grouped.values()):
        raise ValueError("each task must have at least one observed scaffold cell")

    task_means = {
        task: float(np.mean(list(grouped[task].values())))
        for task in tasks
    }
    point = float(np.mean(list(task_means.values())))

    rng = np.random.default_rng(seed)
    n_tasks = len(tasks)
    n_scaffolds = len(scaffolds)
    scaffold_index = {scaffold: index for index, scaffold in enumerate(scaffolds)}
    scaffold_indices = {
        task: np.asarray(
            [scaffold_index[scaffold] for scaffold in grouped[task]],
            dtype=np.int64,
        )
        for task in tasks
    }
    effects = {
        task: np.asarray(list(grouped[task].values()), dtype=float)
        for task in tasks
    }

    replicates = np.empty(n_resamples, dtype=float)
    for replicate in range(n_resamples):
        sampled_tasks = rng.integers(0, n_tasks, size=n_tasks)
        sampled_scaffolds = rng.integers(0, n_scaffolds, size=n_scaffolds)
        scaffold_weights = np.bincount(sampled_scaffolds, minlength=n_scaffolds)
        task_values = []
        for task_index in sampled_tasks:
            task = tasks[int(task_index)]
            indices = scaffold_indices[task]
            weights = scaffold_weights[indices]
            total_weight = int(weights.sum())
            if total_weight == 0:
                # This is extremely unlikely when the scaffold population is
                # large; resample this task draw rather than assign a fake zero.
                positive = np.flatnonzero(scaffold_weights)
                available = [
                    task
                    for task in tasks
                    if np.any(scaffold_weights[scaffold_indices[task]] > 0)
                ]
                if not available:
                    raise RuntimeError("bootstrap draw contains no observed task/scaffold cells")
                task = available[int(rng.integers(0, len(available)))]
                indices = scaffold_indices[task]
                weights = scaffold_weights[indices]
                total_weight = int(weights.sum())
            task_values.append(float(np.dot(effects[task], weights) / total_weight))
        replicates[replicate] = float(np.mean(task_values))

    alpha = 1.0 - float(confidence)
    lower, upper = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    upper_one_sided = float(np.quantile(replicates, float(confidence)))
    return {
        "estimand": "equal-task mean of within-task equal-scaffold paired effects",
        "point_estimate": point,
        "two_sided_confidence": float(confidence),
        "two_sided_percentile_interval": [float(lower), float(upper)],
        "one_sided_upper_confidence_bound": upper_one_sided,
        "task_cluster_count": n_tasks,
        "scaffold_cluster_count": n_scaffolds,
        "observed_task_scaffold_cells": int(sum(len(value) for value in grouped.values())),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "task_means": {str(task): value for task, value in task_means.items()},
        "limitations": [
            "Percentile pigeonhole bootstrap requires independent task and scaffold sampling clusters.",
            "Task and scaffold effects may be crossed; this resamples both dimensions but cannot validate the sampling assumptions.",
            "Small task-cluster counts can make bootstrap tails unstable; report task-level effects and sensitivity analyses.",
            "This is not a time-uniform confidence sequence and does not correct adaptive reuse of confirmatory data.",
        ],
    }


__all__ = ["two_way_pigeonhole_bootstrap"]
