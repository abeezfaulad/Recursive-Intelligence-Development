import pytest

from rid.benchmarks.paired_inference import (
    cluster_bootstrap_mean,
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
    ],
)
def test_invalid_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        cluster_bootstrap_mean(**kwargs)


def test_rid_and_control_length_must_match():
    with pytest.raises(ValueError):
        paired_cluster_report([0.1], [0.2, 0.3], ["g1"])
