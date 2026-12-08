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
        for _attempt in range(100):
            sampled_scaffolds = rng.integers(0, n_scaffolds, size=n_scaffolds)
            scaffold_weights = np.bincount(sampled_scaffolds, minlength=n_scaffolds)
            if all(
                np.any(scaffold_weights[scaffold_indices[tasks[int(index)]]] > 0)
                for index in sampled_tasks
            ):
                break
        else:
            raise RuntimeError(
                "could not draw scaffold clusters covering every sampled task"
            )
        task_values = []
        for task_index in sampled_tasks:
            task = tasks[int(task_index)]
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



def two_way_class_balanced_pigeonhole_bootstrap(
    rows: Iterable[Mapping],
    *,
    task_key: str = "task_id",
    scaffold_key: str = "scaffold_id",
    class_key: str = "class_id",
    effect_key: str = "difference",
    positive_label: str = "positive",
    negative_label: str = "negative",
    n_resamples: int = 5000,
    seed: int = 2026,
    confidence: float = 0.95,
) -> dict:
    """Crossed task/scaffold bootstrap for equal-class, equal-scaffold task risk.

    For each task, the estimand is one half the mean positive-class scaffold
    effect plus one half the mean negative-class scaffold effect. Tasks are
    weighted equally. Scaffold IDs are sampled as a shared second cluster
    dimension, while preserving class-specific available task/scaffold cells.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not 0.5 < float(confidence) < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")

    grouped: dict[object, dict[str, dict[object, float]]] = defaultdict(
        lambda: {positive_label: {}, negative_label: {}}
    )
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each row must be a mapping")
        try:
            task = row[task_key]
            scaffold = row[scaffold_key]
            class_id = row[class_key]
            effect = float(row[effect_key])
        except KeyError as exc:
            raise ValueError(f"row is missing required key {exc.args[0]!r}") from exc
        if task is None or scaffold is None:
            raise ValueError("task and scaffold identifiers cannot be null")
        if class_id not in (positive_label, negative_label):
            raise ValueError("class_id must be the declared positive or negative label")
        if not np.isfinite(effect):
            raise ValueError("effect values must be finite")
        cell = grouped[task][class_id]
        if scaffold in cell:
            raise ValueError("duplicate task/scaffold/class cells are not allowed")
        cell[scaffold] = effect

    tasks = tuple(sorted(grouped, key=repr))
    scaffolds = tuple(sorted(
        {scaffold for classes in grouped.values()
         for cell in classes.values() for scaffold in cell},
        key=repr,
    ))
    if len(tasks) < 2 or len(scaffolds) < 2:
        raise ValueError("at least two task clusters and two scaffold clusters are required")
    for task in tasks:
        if not grouped[task][positive_label] or not grouped[task][negative_label]:
            raise ValueError("every task must contain both positive and negative scaffold cells")

    task_means = {}
    for task in tasks:
        positive_mean = float(np.mean(list(grouped[task][positive_label].values())))
        negative_mean = float(np.mean(list(grouped[task][negative_label].values())))
        task_means[task] = 0.5 * (positive_mean + negative_mean)
    point = float(np.mean(list(task_means.values())))

    rng = np.random.default_rng(seed)
    n_tasks = len(tasks)
    n_scaffolds = len(scaffolds)
    scaffold_index = {scaffold: index for index, scaffold in enumerate(scaffolds)}
    effect_arrays = {}
    scaffold_arrays = {}
    for task in tasks:
        for class_id in (positive_label, negative_label):
            cell = grouped[task][class_id]
            cell_scaffolds = tuple(cell)
            scaffold_arrays[(task, class_id)] = np.asarray(
                [scaffold_index[value] for value in cell_scaffolds],
                dtype=np.int64,
            )
            effect_arrays[(task, class_id)] = np.asarray(
                [cell[value] for value in cell_scaffolds],
                dtype=float,
            )

    replicates = np.empty(n_resamples, dtype=float)
    for replicate in range(n_resamples):
        sampled_tasks = rng.integers(0, n_tasks, size=n_tasks)
        for _attempt in range(100):
            sampled_scaffolds = rng.integers(0, n_scaffolds, size=n_scaffolds)
            weights = np.bincount(sampled_scaffolds, minlength=n_scaffolds)
            covered = True
            for task_index in sampled_tasks:
                task = tasks[int(task_index)]
                for class_id in (positive_label, negative_label):
                    if not np.any(weights[scaffold_arrays[(task, class_id)]] > 0):
                        covered = False
                        break
                if not covered:
                    break
            if covered:
                break
        else:
            raise RuntimeError(
                "could not draw scaffold clusters covering both classes in every sampled task"
            )

        task_values = []
        for task_index in sampled_tasks:
            task = tasks[int(task_index)]
            class_values = []
            for class_id in (positive_label, negative_label):
                indices = scaffold_arrays[(task, class_id)]
                class_weights = weights[indices]
                class_values.append(float(
                    np.dot(effect_arrays[(task, class_id)], class_weights)
                    / class_weights.sum()
                ))
            task_values.append(0.5 * (class_values[0] + class_values[1]))
        replicates[replicate] = float(np.mean(task_values))

    alpha = 1.0 - float(confidence)
    lower, upper = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimand": (
            "equal-task mean of one-half equal-scaffold positive-class risk "
            "plus one-half equal-scaffold negative-class risk"
        ),
        "point_estimate": point,
        "two_sided_confidence": float(confidence),
        "two_sided_percentile_interval": [float(lower), float(upper)],
        "one_sided_upper_confidence_bound": float(np.quantile(replicates, confidence)),
        "task_cluster_count": n_tasks,
        "scaffold_cluster_count": n_scaffolds,
        "observed_task_scaffold_class_cells": int(sum(
            len(cell) for classes in grouped.values() for cell in classes.values()
        )),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "task_means": {str(task): value for task, value in task_means.items()},
        "limitations": [
            "Percentile pigeonhole bootstrap assumes independent task and scaffold sampling clusters.",
            "The task and scaffold dimensions are crossed; both are resampled, but assumptions require study-specific justification.",
            "Small task-cluster counts can make bootstrap tails unstable; report task-level effects and sensitivity analyses.",
            "This is not a time-uniform confidence sequence and does not correct adaptive reuse of confirmatory data.",
        ],
    }




def two_way_class_balanced_cluster_robust_interval(
    rows: Iterable[Mapping],
    *,
    task_key: str = "task_id",
    scaffold_key: str = "scaffold_id",
    class_key: str = "class_id",
    effect_key: str = "difference",
    positive_label: str = "positive",
    negative_label: str = "negative",
    confidence: float = 0.95,
) -> dict:
    """CR1-style two-way cluster-robust interval for the class-balanced mean.

    Rows are task × scaffold × class paired effects. The point estimate gives
    tasks equal weight and gives positive/negative classes equal weight within
    each task, with equal scaffold weights within each task/class. The variance
    uses task and scaffold cluster score sums minus their task×scaffold
    intersection, with finite-cluster corrections. This is a sensitivity
    estimator, not a universal guarantee; independent sampling across both
    cluster dimensions is still required.
    """
    from scipy.stats import t as student_t

    if not 0.5 < float(confidence) < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    grouped: dict[object, dict[str, dict[object, float]]] = defaultdict(
        lambda: {positive_label: {}, negative_label: {}}
    )
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("each row must be a mapping")
        try:
            task = row[task_key]
            scaffold = row[scaffold_key]
            class_id = row[class_key]
            effect = float(row[effect_key])
        except KeyError as exc:
            raise ValueError(f"row is missing required key {exc.args[0]!r}") from exc
        if task is None or scaffold is None:
            raise ValueError("task and scaffold identifiers cannot be null")
        if class_id not in (positive_label, negative_label):
            raise ValueError("class_id must be the declared positive or negative label")
        if not np.isfinite(effect):
            raise ValueError("effect values must be finite")
        cell = grouped[task][class_id]
        if scaffold in cell:
            raise ValueError("duplicate task/scaffold/class cells are not allowed")
        cell[scaffold] = effect

    tasks = tuple(sorted(grouped, key=repr))
    scaffolds = tuple(sorted(
        {scaffold for classes in grouped.values()
         for cell in classes.values() for scaffold in cell},
        key=repr,
    ))
    if len(tasks) < 2 or len(scaffolds) < 2:
        raise ValueError("at least two task and scaffold clusters are required")

    observations = []
    for task in tasks:
        for class_id in (positive_label, negative_label):
            cells = grouped[task][class_id]
            if not cells:
                raise ValueError("every task must contain both classes")
            weight = 1.0 / (len(tasks) * 2.0 * len(cells))
            for scaffold, effect in cells.items():
                observations.append((task, scaffold, class_id, effect, weight))
    point = float(sum(effect * weight for _, _, _, effect, weight in observations))
    task_scores: dict[object, float] = defaultdict(float)
    scaffold_scores: dict[object, float] = defaultdict(float)
    intersection_scores: dict[tuple[object, object], float] = defaultdict(float)
    for task, scaffold, _class_id, effect, weight in observations:
        score = weight * (effect - point)
        task_scores[task] += score
        scaffold_scores[scaffold] += score
        intersection_scores[(task, scaffold)] += score

    n_tasks = len(task_scores)
    n_scaffolds = len(scaffold_scores)
    n_intersections = len(intersection_scores)
    if min(n_tasks, n_scaffolds, n_intersections) < 2:
        raise ValueError("insufficient independent clusters for two-way inference")
    task_component = (n_tasks / (n_tasks - 1.0)) * sum(
        value * value for value in task_scores.values()
    )
    scaffold_component = (n_scaffolds / (n_scaffolds - 1.0)) * sum(
        value * value for value in scaffold_scores.values()
    )
    intersection_component = (n_intersections / (n_intersections - 1.0)) * sum(
        value * value for value in intersection_scores.values()
    )
    raw_variance = float(
        task_component + scaffold_component - intersection_component
    )
    variance = max(0.0, raw_variance)
    standard_error = float(np.sqrt(variance))
    degrees_freedom = min(n_tasks, n_scaffolds) - 1
    critical = float(student_t.ppf(
        0.5 + float(confidence) / 2.0, degrees_freedom
    ))
    one_sided_critical = float(student_t.ppf(float(confidence), degrees_freedom))
    return {
        "estimand": (
            "equal-task mean of one-half equal-scaffold positive-class effect "
            "plus one-half equal-scaffold negative-class effect"
        ),
        "point_estimate": point,
        "standard_error_two_way_cluster_robust": standard_error,
        "degrees_of_freedom": degrees_freedom,
        "confidence": float(confidence),
        "t_interval": [
            float(point - critical * standard_error),
            float(point + critical * standard_error),
        ],
        "one_sided_upper_confidence_bound": float(
            point + one_sided_critical * standard_error
        ),
        "raw_variance": raw_variance,
        "variance_clipped_to_zero": bool(raw_variance < 0.0),
        "task_cluster_count": n_tasks,
        "scaffold_cluster_count": n_scaffolds,
        "task_scaffold_intersection_count": n_intersections,
        "observed_task_scaffold_class_cells": len(observations),
        "limitations": [
            "CR1-style multiway cluster variance assumes independent task clusters and independent scaffold clusters.",
            "The interval is a sensitivity analysis; finite-cluster corrections do not fix arbitrary dependence or informative missingness.",
            "The task-level degrees of freedom are used conservatively when task count is the smaller cluster dimension.",
            "This is not a confirmatory guarantee without design-specific simulation calibration.",
        ],
    }


__all__ = [
    "two_way_pigeonhole_bootstrap",
    "two_way_class_balanced_pigeonhole_bootstrap",
    "two_way_class_balanced_cluster_robust_interval",
]
