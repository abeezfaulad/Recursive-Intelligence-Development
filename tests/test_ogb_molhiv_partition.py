import numpy as np
import pytest

from rid.benchmarks.gnn_lab.ogb_molhiv import stratified_partition


def test_stratified_partition_is_disjoint_and_complete_for_requested_sizes():
    labels = np.asarray([0] * 80 + [1] * 20)
    parts = stratified_partition(labels, [10, 20, 15, 25], seed=7)
    assert [len(part) for part in parts] == [10, 20, 15, 25]
    combined = np.concatenate(parts)
    assert len(set(combined.tolist())) == len(combined)
    assert all(set(np.unique(labels[part])) == {0, 1} for part in parts)


def test_stratified_partition_is_deterministic():
    labels = np.asarray([0] * 70 + [1] * 30)
    first = stratified_partition(labels, [20, 20, 20], seed=42)
    second = stratified_partition(labels, [20, 20, 20], seed=42)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_stratified_partition_rejects_oversized_or_invalid_requests():
    labels = np.asarray([0] * 9 + [1])
    with pytest.raises(ValueError):
        stratified_partition(labels, [11], seed=1)
    with pytest.raises(ValueError):
        stratified_partition(labels, [-1], seed=1)
    with pytest.raises(ValueError):
        stratified_partition(np.zeros(10), [2], seed=1)


def test_ogb_experiment_never_reads_or_evaluates_official_test_split():
    import inspect
    from rid.benchmarks.gnn_lab import ogb_molhiv

    source = inspect.getsource(ogb_molhiv.run_ogb_molhiv)
    assert 'split["test"]' not in source
    assert "official_test" not in source
    assert "official_valid" in source
    assert "official_valid_roc_auc_difference" in source
