import numpy as np
import pytest

from rid.benchmarks.gnn_lab.goodpcba_preflight import (
    audit_few_shot_task_feasibility,
)


def _balanced_labels(task_count: int, *, positive_first: bool = True):
    rows = []
    for task in range(task_count):
        column = ([1.0] * 5 + [0.0] * 5) if positive_first else ([0.0] * 5 + [1.0] * 5)
        rows.append(column)
    return np.asarray(rows, dtype=float).T


def _feasibility_inputs(task_count: int = 4):
    train = _balanced_labels(task_count)
    train_groups = np.arange(100, 100 + train.shape[0], dtype=np.int64)

    discovery = np.asarray(
        [[1.0] * task_count, [1.0] * task_count,
         [0.0] * task_count, [0.0] * task_count],
        dtype=float,
    )
    discovery_groups = np.asarray([1000, 1001, 1002, 1003], dtype=np.int64)

    validation = np.asarray(
        [[0.0] * task_count, [1.0] * task_count,
         [0.0] * task_count, [1.0] * task_count],
        dtype=float,
    )
    validation_groups = np.asarray([2000, 2001, 2002, 2003], dtype=np.int64)
    return train, train_groups, discovery, discovery_groups, validation, validation_groups


def test_five_shot_feasibility_requires_distinct_training_scaffolds_and_query_groups():
    result = audit_few_shot_task_feasibility(
        *_feasibility_inputs(),
        seed=17,
        minimum_eligible_tasks=4,
    )
    assert result["status"] == "feasibility_screen_passed_not_preregistered"
    assert result["eligible_task_count"] == 4
    assert result["task_split_counts"] == {
        "meta_train_task_ids": 2,
        "development_task_ids": 1,
        "confirmatory_task_ids": 1,
    }
    assert result["support_design"]["total_support_examples_per_task"] == 10
    assert all(item["eligible"] for item in result["task_details"])


def test_few_shot_feasibility_is_deterministic_for_a_frozen_seed():
    inputs = _feasibility_inputs()
    first = audit_few_shot_task_feasibility(*inputs, seed=91, minimum_eligible_tasks=4)
    second = audit_few_shot_task_feasibility(*inputs, seed=91, minimum_eligible_tasks=4)
    assert first["task_splits"] == second["task_splits"]


def test_five_shot_screen_rejects_reused_training_scaffolds():
    inputs = list(_feasibility_inputs())
    train = inputs[0].copy()
    groups = inputs[1].copy()
    groups[:5] = 100
    inputs[1] = groups
    result = audit_few_shot_task_feasibility(
        *inputs,
        seed=1,
        minimum_eligible_tasks=4,
    )
    assert result["eligible_task_count"] == 0
    assert all(not task["support_feasible"] for task in result["task_details"])
    assert result["status"] == "insufficient_eligible_tasks_for_predeclared_allocation"


def test_few_shot_screen_requires_both_classes_in_discovery_and_validation():
    inputs = list(_feasibility_inputs())
    inputs[2] = np.ones_like(inputs[2])
    result = audit_few_shot_task_feasibility(
        *inputs,
        seed=1,
        minimum_eligible_tasks=4,
    )
    assert result["eligible_task_count"] == 0
    assert all(not task["discovery_query_feasible"] for task in result["task_details"])


def test_few_shot_audit_rejects_mismatched_task_dimensions():
    inputs = list(_feasibility_inputs())
    inputs[2] = inputs[2][:, :2]
    with pytest.raises(ValueError, match="dimensions"):
        audit_few_shot_task_feasibility(*inputs)


def test_few_shot_audit_rejects_non_binary_observed_labels():
    inputs = list(_feasibility_inputs())
    inputs[0][0, 0] = 2.0
    with pytest.raises(ValueError, match="binary"):
        audit_few_shot_task_feasibility(*inputs)


def test_five_shot_screen_requires_ten_distinct_support_scaffolds_across_classes():
    inputs = list(_feasibility_inputs())
    train_labels = inputs[0]
    # Five scaffold groups each contain both classes, so class counts are
    # individually sufficient but ten independent support scaffolds do not exist.
    inputs[1] = np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
    train_labels = np.vstack([
        np.asarray([[1.0] * train_labels.shape[1]] * 5),
        np.asarray([[0.0] * train_labels.shape[1]] * 5),
    ])
    inputs[0] = train_labels
    result = audit_few_shot_task_feasibility(
        *inputs,
        seed=3,
        minimum_eligible_tasks=4,
    )
    assert result["eligible_task_count"] == 0
    assert all(
        task["train"]["positive_scaffold_groups"] == 5
        and task["train"]["negative_scaffold_groups"] == 5
        and task["train"]["distinct_support_scaffold_union"] == 5
        and not task["support_feasible"]
        for task in result["task_details"]
    )
