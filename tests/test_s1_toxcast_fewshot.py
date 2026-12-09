import pytest

pytest.importorskip("numpy")

from rid.benchmarks.s1_toxcast_fewshot import _family_cluster_bootstrap


def test_single_observed_family_reports_mean_without_inferential_interval():
    result = _family_cluster_bootstrap(
        {1: -0.2, 2: 0.1},
        {1: "family-a", 2: "family-a"},
        seed=7,
    )
    assert result["status"] == "insufficient_independent_clusters_for_interval"
    assert result["mean_candidate_minus_control"] == pytest.approx(-0.05)
    assert result["family_cluster_bootstrap_95pct_interval"] is None
    assert result["candidate_wins_task_fraction"] == pytest.approx(0.5)
    assert result["family_cluster_count"] == 1
    assert result["bootstrap_replicates"] == 0


def test_empty_observations_report_no_interval_without_crashing():
    result = _family_cluster_bootstrap({}, {}, seed=7)
    assert result["status"] == "insufficient_independent_clusters_for_interval"
    assert result["mean_candidate_minus_control"] is None
    assert result["candidate_wins_task_fraction"] is None
    assert result["family_cluster_bootstrap_95pct_interval"] is None


def test_two_families_produce_deterministic_descriptive_interval():
    args = ({1: -0.2, 2: 0.1, 3: -0.4}, {1: "family-a", 2: "family-a", 3: "family-b"})
    first = _family_cluster_bootstrap(*args, seed=7, replicates=100)
    second = _family_cluster_bootstrap(*args, seed=7, replicates=100)
    assert first == second
    assert first["family_cluster_count"] == 2
    assert first["bootstrap_replicates"] == 100
    assert len(first["family_cluster_bootstrap_95pct_interval"]) == 2


def test_missing_group_mapping_is_rejected():
    with pytest.raises(ValueError, match="missing one or more"):
        _family_cluster_bootstrap({1: 0.2}, {}, seed=7)
