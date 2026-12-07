import pytest

from rid.benchmarks.structural_aggregation import aggregate_structural_episode_runs
from rid.benchmarks.structural_episode import MethodOutcome, StructuralEpisodeResult


def result(episode, seed, *, baseline=1.0, random=0.8, greedy=0.9, rid=None):
    outcomes = (
        MethodOutcome("no_change", "none", baseline, None, None, False),
        MethodOutcome("random", "r", random, None, None, False),
        MethodOutcome("greedy", "g", greedy, None, None, False),
        MethodOutcome("rid", "rid", rid, None, None, rid is None),
    )
    return StructuralEpisodeResult(episode, outcomes, (), None, seed)


def test_aggregator_averages_seeds_before_cluster_bootstrap():
    results = [
        result("e1", 1, baseline=1.0, random=0.8),
        result("e1", 2, baseline=1.2, random=0.8),
        result("e2", 1, baseline=1.0, random=0.7),
        result("e2", 2, baseline=1.0, random=0.9),
        result("e3", 1, baseline=1.0, random=0.5),
        result("e3", 2, baseline=1.0, random=0.5),
        result("e4", 1, baseline=1.0, random=1.0),
        result("e4", 2, baseline=1.0, random=1.0),
    ]
    report = aggregate_structural_episode_runs(
        results,
        cluster_ids={"e1": "A", "e2": "A", "e3": "A", "e4": "B"},
        bootstrap_replicates=500,
        random_seed=7,
    )
    comparison = report["paired_comparisons"]["random_vs_no_change"]
    assert report["episodes"] == 4
    assert report["seed_runs"] == 8
    assert comparison["paired_episode_count"] == 4
    assert comparison["paired_seed_comparison_count"] == 8
    assert comparison["observation_weighted_mean_gain"] == pytest.approx(0.25)
    # Cluster A has three episodes and mean gain 1/3; cluster B has one at 0.
    assert comparison["equal_cluster_weighted_mean_gain"] == pytest.approx(1 / 6)
    assert comparison["cluster_bootstrap_percentile_interval"] is not None
    assert report["aggregation"]["seed_handling"].startswith("average paired seed")


def test_aggregator_reports_rid_abstention_and_selection_conditioned_pairs():
    results = [
        result("e1", 1, rid=None),
        result("e1", 2, rid=0.6),
        result("e2", 1, rid=None),
        result("e2", 2, rid=None),
    ]
    report = aggregate_structural_episode_runs(
        results, cluster_ids={"e1": "A", "e2": "B"}, bootstrap_replicates=100
    )
    rid = report["methods"]["rid"]
    assert rid["total_seed_runs"] == 4
    assert rid["selected_seed_runs"] == 1
    assert rid["abstained_seed_runs"] == 3
    assert rid["selection_coverage"] == pytest.approx(0.25)
    comparison = report["paired_comparisons"]["rid_vs_no_change"]
    assert comparison["paired_seed_comparison_count"] == 1
    assert comparison["paired_episode_count"] == 1
    assert comparison["cluster_bootstrap_percentile_interval"] is None
    assert comparison["unconditional_seed_comparison_count"] == 4
    assert comparison["unconditional_episode_count"] == 2
    assert comparison["unconditional_observation_weighted_mean_gain"] == pytest.approx(0.1)
    assert comparison["unconditional_cluster_bootstrap_percentile_interval"] is not None
    assert rid["unconditional_mean_query_loss_with_no_change_fallback"] == pytest.approx(0.9)


def test_aggregator_requires_cluster_mapping_and_unique_episode_seed_pairs():
    one = result("e1", 1)
    with pytest.raises(ValueError, match="missing independent cluster"):
        aggregate_structural_episode_runs([one], cluster_ids={})
    with pytest.raises(ValueError, match="duplicate episode_id/random_seed"):
        aggregate_structural_episode_runs(
            [one, one], cluster_ids={"e1": "A"}
        )


def test_aggregator_rejects_inconsistent_methods_and_invalid_outcomes():
    good = result("e1", 1)
    bad = StructuralEpisodeResult(
        "e2",
        (MethodOutcome("no_change", "none", 1.0, None, None, False),),
        (), None, 1,
    )
    with pytest.raises(ValueError, match="same policy methods"):
        aggregate_structural_episode_runs(
            [good, bad], cluster_ids={"e1": "A", "e2": "B"}
        )


def test_aggregator_rejects_abstaining_baseline_without_fallback_loss():
    bad = StructuralEpisodeResult(
        "e1",
        (
            MethodOutcome("no_change", "none", None, None, None, True),
            MethodOutcome("random", "r", 0.8, None, None, False),
            MethodOutcome("greedy", "g", 0.9, None, None, False),
            MethodOutcome("rid", "rid", None, None, None, True),
        ),
        (), None, 1,
    )
    with pytest.raises(ValueError, match="baseline method must provide"):
        aggregate_structural_episode_runs(
            [bad], cluster_ids={"e1": "cluster-a"}
        )
