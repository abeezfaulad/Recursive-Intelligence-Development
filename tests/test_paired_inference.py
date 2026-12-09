import pytest

from rid.benchmarks.paired_inference import (
    cluster_bootstrap_mean,
    bounded_cluster_hoeffding,
    paired_cluster_report,
)


def test_paired_report_uses_rid_minus_control_and_cluster_units():
    result = paired_cluster_report(
        rid_losses=[0.2, 0.3, 0.4, 0.5],
        control_losses=[0.3, 0.4, 0.5, 0.6],
        cluster_ids=["g1", "g1", "g2", "g2"],
        n_resamples=500,
        seed=7,
    )
    assert result["estimate"] == pytest.approx(-0.1)
    assert result["n_observations"] == 4
    assert result["n_clusters"] == 2
    assert result["lower"] <= result["estimate"] <= result["upper"]
    assert "negative values favor RID" in result["interpretation"]


def test_cluster_bootstrap_is_reproducible():
    args = dict(
        differences=[-1.0, -0.5, 0.2, 0.4, -0.8, 0.1],
        cluster_ids=["a", "a", "b", "b", "c", "c"],
        n_resamples=1000,
        seed=42,
    )
    assert cluster_bootstrap_mean(**args) == cluster_bootstrap_mean(**args)


def test_bonferroni_family_widens_interval():
    base = dict(
        differences=[-0.4, -0.2, 0.1, 0.3, -0.1, 0.2],
        cluster_ids=list("aabbcc"),
        n_resamples=3000,
        seed=3,
    )
    one = cluster_bootstrap_mean(**base, family_size=1)
    many = cluster_bootstrap_mean(**base, family_size=5)
    assert many["lower"] <= one["lower"]
    assert many["upper"] >= one["upper"]


def test_cluster_weighting_gives_each_cluster_equal_weight():
    # Cluster A has three observations with mean 0; cluster B has one with mean 1.
    # Observation weighting gives 0.25, while cluster weighting gives 0.50.
    args = dict(
        differences=[0.0, 0.0, 0.0, 1.0],
        cluster_ids=["a", "a", "a", "b"],
        n_resamples=2000,
        seed=19,
    )
    observation = cluster_bootstrap_mean(**args, weighting="observation")
    cluster = cluster_bootstrap_mean(**args, weighting="cluster")
    assert observation["estimate"] == pytest.approx(0.25)
    assert cluster["estimate"] == pytest.approx(0.5)
    assert cluster["weighting"] == "cluster"
    assert cluster["estimand"].startswith("cluster_weighted")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"differences": [], "cluster_ids": []},
        {"differences": [1.0], "cluster_ids": []},
        {"differences": [float("nan"), 1.0], "cluster_ids": ["a", "b"]},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "a"]},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "b"], "confidence": 1.0},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "b"], "n_resamples": 99},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "b"], "family_size": 0},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "b"], "seed": -1},
        {"differences": [1.0, 2.0], "cluster_ids": ["a", "b"], "weighting": "unknown"},
    ],
)
def test_invalid_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        cluster_bootstrap_mean(**kwargs)


def test_rid_and_control_length_must_match():
    with pytest.raises(ValueError):
        paired_cluster_report([0.1], [0.2, 0.3], ["g1"])


def test_bounded_cluster_hoeffding_uses_cluster_means_and_familywise_radius():
    one = bounded_cluster_hoeffding(
        differences=[-0.2, -0.4, 0.1, 0.3, -0.1],
        cluster_ids=["a", "a", "b", "b", "c"],
        absolute_bound=1.0,
        confidence=0.95,
        family_size=1,
    )
    many = bounded_cluster_hoeffding(
        differences=[-0.2, -0.4, 0.1, 0.3, -0.1],
        cluster_ids=["a", "a", "b", "b", "c"],
        absolute_bound=1.0,
        confidence=0.95,
        family_size=8,
    )
    assert one["estimate"] == pytest.approx((-0.3 + 0.2 - 0.1) / 3)
    assert many["radius"] >= one["radius"]
    assert many["lower"] <= one["lower"]
    assert many["upper"] >= one["upper"]
    assert one["n_clusters"] == 3
    assert one["n_observations"] == 5


@pytest.mark.parametrize(
    "differences, ids, bound",
    [
        ([], [], 1.0),
        ([0.1], ["a"], 1.0),
        ([0.1, 0.2], ["a"], 1.0),
        ([0.1, 1.1], ["a", "b"], 1.0),
        ([float("nan"), 0.1], ["a", "b"], 1.0),
        ([0.1, 0.2], ["a", "b"], 0.0),
    ],
)
def test_bounded_cluster_hoeffding_rejects_invalid_bounds_and_units(differences, ids, bound):
    with pytest.raises(ValueError):
        bounded_cluster_hoeffding(
            differences, ids, absolute_bound=bound
        )
