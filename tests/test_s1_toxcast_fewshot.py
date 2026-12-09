import pytest

pytest.importorskip("numpy")

from rid.benchmarks.s1_toxcast_fewshot import _family_cluster_bootstrap


def test_single_observed_family_reports_means_without_inferential_interval():
    result = _family_cluster_bootstrap(
        {1: -0.2, 2: 0.1},
        {1: "family-a", 2: "family-a"},
        seed=7,
    )
    assert result["status"] == "insufficient_independent_clusters_for_interval"
    assert result["mean_task_weighted_candidate_minus_control"] == pytest.approx(-0.05)
    assert result["mean_family_weighted_candidate_minus_control"] == pytest.approx(-0.05)
    assert result["family_cluster_bootstrap_95pct_interval"] is None
    assert result["candidate_wins_task_fraction"] == pytest.approx(0.5)
    assert result["candidate_wins_family_fraction"] == pytest.approx(1.0)
    assert result["family_cluster_count"] == 1
    assert result["bootstrap_replicates"] == 0


def test_empty_observations_report_no_interval_without_crashing():
    result = _family_cluster_bootstrap({}, {}, seed=7)
    assert result["status"] == "insufficient_independent_clusters_for_interval"
    assert result["mean_candidate_minus_control"] is None
    assert result["mean_task_weighted_candidate_minus_control"] is None
    assert result["mean_family_weighted_candidate_minus_control"] is None
    assert result["candidate_wins_task_fraction"] is None
    assert result["candidate_wins_family_fraction"] is None
    assert result["family_cluster_bootstrap_95pct_interval"] is None


def test_family_bootstrap_uses_equal_family_weight_not_pooled_task_weight():
    differences = {1: -0.2, 2: 0.1, 3: -0.4}
    groups = {1: "family-a", 2: "family-a", 3: "family-b"}
    result = _family_cluster_bootstrap(
        differences, groups, seed=7, replicates=100
    )
    assert result["mean_task_weighted_candidate_minus_control"] == pytest.approx(
        (-0.2 + 0.1 - 0.4) / 3
    )
    assert result["mean_family_weighted_candidate_minus_control"] == pytest.approx(
        ((-0.2 + 0.1) / 2 + -0.4) / 2
    )
    assert result["interval_estimand"] == (
        "equal-weight mean of within-family mean task differences"
    )
    assert result["bootstrap_replicates"] == 100
    assert len(result["family_cluster_bootstrap_95pct_interval"]) == 2


def test_family_bootstrap_is_deterministic():
    args = ({1: -0.2, 2: 0.1, 3: -0.4}, {1: "family-a", 2: "family-a", 3: "family-b"})
    first = _family_cluster_bootstrap(*args, seed=7, replicates=100)
    second = _family_cluster_bootstrap(*args, seed=7, replicates=100)
    assert first == second


def test_missing_group_mapping_is_rejected_before_group_lookup():
    with pytest.raises(ValueError, match="missing one or more"):
        _family_cluster_bootstrap({1: 0.2}, {}, seed=7)


def test_nonpositive_bootstrap_replicate_count_is_rejected():
    with pytest.raises(ValueError, match="replicates must be positive"):
        _family_cluster_bootstrap({1: 0.2}, {1: "family-a"}, seed=7, replicates=0)
