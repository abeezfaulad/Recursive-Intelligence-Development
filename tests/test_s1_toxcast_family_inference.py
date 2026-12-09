import pytest

np = pytest.importorskip("numpy")

from rid.benchmarks.s1_toxcast_fewshot import _family_cluster_bootstrap


def test_family_bootstrap_targets_equal_family_weighting_with_unequal_sizes():
    # Family A has two tasks with mean 0; family B has three tasks with mean 1.
    # Equal-family estimate is 0.5, while task-weighted estimate is 0.6.
    result = _family_cluster_bootstrap(
        {0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 1.0},
        {0: "A", 1: "A", 2: "B", 3: "B", 4: "B"},
        seed=123,
        replicates=2000,
    )
    assert result["mean_family_weighted_candidate_minus_control"] == pytest.approx(0.5)
    assert result["mean_task_weighted_candidate_minus_control"] == pytest.approx(0.6)
    assert result["mean_candidate_minus_control"] == pytest.approx(0.6)
    assert result["interval_estimand"] == "equal-weight mean of within-family mean task differences"
    assert result["family_cluster_count"] == 2
    assert result["task_count"] == 5


def test_family_bootstrap_is_deterministic():
    args = (
        {0: -0.2, 1: 0.1, 2: 0.3, 3: -0.4},
        {0: "A", 1: "A", 2: "B", 3: "C"},
    )
    first = _family_cluster_bootstrap(*args, seed=77, replicates=500)
    second = _family_cluster_bootstrap(*args, seed=77, replicates=500)
    assert first == second


def test_family_bootstrap_marks_single_cluster_as_non_inferential():
    result = _family_cluster_bootstrap(
        {0: 0.1, 1: 0.2},
        {0: "only", 1: "only"},
        seed=1,
    )
    assert result["status"] == "insufficient_independent_clusters_for_interval"
    assert result["family_cluster_bootstrap_95pct_interval"] is None
    assert result["bootstrap_replicates"] == 0


def test_family_bootstrap_rejects_missing_group_mapping():
    with pytest.raises(ValueError, match="mapping is missing"):
        _family_cluster_bootstrap(
            {0: 0.1, 1: 0.2},
            {0: "A"},
            seed=1,
        )


def test_family_bootstrap_rejects_nonpositive_replicates():
    with pytest.raises(ValueError, match="replicates must be positive"):
        _family_cluster_bootstrap(
            {0: 0.1, 1: 0.2},
            {0: "A", 1: "B"},
            seed=1,
            replicates=0,
        )
