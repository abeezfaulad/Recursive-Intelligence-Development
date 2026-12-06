from types import SimpleNamespace

import numpy as np
import pytest

from rid.benchmarks.gnn_lab.goodpcba_preflight import (
    _graph_vector,
    partition_validation_groups,
    validate_group_disjointness,
)


def test_scaffold_group_splits_must_be_disjoint():
    counts = validate_group_disjointness({
        "train": [1, 1, 2, 3],
        "ood_validation": [4, 5],
        "ood_test": [6, 7],
    })
    assert counts == {"train": 3, "ood_validation": 2, "ood_test": 2}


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
