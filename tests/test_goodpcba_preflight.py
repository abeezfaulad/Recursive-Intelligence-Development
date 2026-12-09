from types import SimpleNamespace

import numpy as np
import pytest

from rid.benchmarks.gnn_lab.goodpcba_preflight import (
    _graph_vector,
    _summarize_labels,
    partition_validation_groups,
    validate_group_disjointness,
)


def test_scaffold_group_splits_must_be_disjoint():
    counts = validate_group_disjointness({
        "train": [1, 1, 2, 3],
        "ood_validation": [4, 5],
    })
    assert counts == {"train": 3, "ood_validation": 2}


def test_scaffold_group_overlap_is_rejected():
    with pytest.raises(ValueError, match="group leakage"):
        validate_group_disjointness({
            "train": [1, 2, 3],
            "ood_validation": [3, 4],
        })


def test_validation_groups_partition_deterministically_without_leakage():
    group_ids = np.repeat(np.arange(10, 30), [2] * 20)
    first = partition_validation_groups(group_ids, seed=42)
    second = partition_validation_groups(group_ids, seed=42)
    assert first == second

    discovery_groups, validation_groups, discovery_idx, validation_idx = first
    assert set(discovery_groups).isdisjoint(validation_groups)
    assert set(discovery_groups) | set(validation_groups) == set(group_ids)
    assert set(discovery_idx).isdisjoint(validation_idx)
    assert set(discovery_idx) | set(validation_idx) == set(range(len(group_ids)))
    assert len(discovery_idx) + len(validation_idx) == len(group_ids)


def test_validation_partition_requires_at_least_two_groups():
    with pytest.raises(ValueError, match="at least two"):
        partition_validation_groups([5, 5, 5], seed=1)


def test_graph_vector_reads_one_scaffold_id_per_graph():
    data = SimpleNamespace(domain_id=np.asarray([[3], [4], [4]], dtype=np.int64))
    slices = {"domain_id": np.asarray([0, 1, 2, 3], dtype=np.int64)}
    assert _graph_vector(data, slices, "domain_id").tolist() == [3, 4, 4]


def test_graph_vector_rejects_negative_scaffold_ids():
    data = SimpleNamespace(domain_id=np.asarray([-1, 2], dtype=np.int64))
    slices = {"domain_id": np.asarray([0, 1, 2], dtype=np.int64)}
    with pytest.raises(ValueError, match="non-negative"):
        _graph_vector(data, slices, "domain_id")



def test_label_summary_allows_graphs_with_no_observed_tasks():
    labels = np.asarray([
        [1.0, np.nan, 0.0],
        [np.nan, np.nan, np.nan],
        [0.0, 1.0, np.nan],
    ])
    summary = _summarize_labels(labels, 3, "fixture.pt")
    assert summary["label_task_count"] == 3
    assert summary["observed_label_count"] == 4
    assert summary["missing_label_count"] == 5
    assert summary["graphs_with_no_observed_labels"] == 1
    assert summary["tasks_with_both_classes"] == 1


def test_label_summary_rejects_non_binary_observed_values():
    with pytest.raises(ValueError, match="must be binary"):
        _summarize_labels(np.asarray([[0.0, 2.0]]), 1, "fixture.pt")


def test_official_ood_test_archive_member_is_not_selected_or_inspected():
    from rid.benchmarks.gnn_lab.goodpcba_preflight import SELECTED_MEMBERS

    assert "GOODPCBA/scaffold/processed/covariate_train.pt" in SELECTED_MEMBERS
    assert "GOODPCBA/scaffold/processed/covariate_val.pt" in SELECTED_MEMBERS
    assert "GOODPCBA/scaffold/processed/covariate_test.pt" not in SELECTED_MEMBERS
