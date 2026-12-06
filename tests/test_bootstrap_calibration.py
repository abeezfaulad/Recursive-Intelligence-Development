import pytest

from rid.benchmarks.bootstrap_calibration import (
    simulate_cluster_bootstrap_calibration,
)


def test_calibration_is_reproducible_and_reports_design():
    kwargs = dict(
        n_simulations=30,
        n_clusters=8,
        cluster_sizes=[1, 1, 2, 2, 3, 3, 4, 4],
        true_effect=0.0,
        cluster_sd=0.3,
        within_cluster_sd=0.4,
        n_resamples=200,
        seed=17,
    )
    first = simulate_cluster_bootstrap_calibration(**kwargs)
    second = simulate_cluster_bootstrap_calibration(**kwargs)
    assert first == second
    assert first["n_observations"] == 20
    assert first["n_clusters"] == 8
    assert 0.0 <= first["coverage_rate"] <= 1.0
    assert 0.0 <= first["empirical_type_i_error_rate"] <= 1.0
    assert first["empirical_power"] is None


def test_nonzero_effect_reports_power_not_type_i_error():
    result = simulate_cluster_bootstrap_calibration(
        n_simulations=20,
        n_clusters=6,
        cluster_sizes=2,
        true_effect=0.8,
        cluster_sd=0.1,
        within_cluster_sd=0.1,
        n_resamples=100,
        seed=9,
    )
    assert result["empirical_type_i_error_rate"] is None
    assert 0.0 <= result["empirical_power"] <= 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_simulations": 19},
        {"n_clusters": 1},
        {"n_clusters": 3, "cluster_sizes": [1, 2]},
        {"n_clusters": 2, "cluster_sizes": [1, 0]},
        {"cluster_sd": -0.1},
        {"within_cluster_sd": float("inf")},
        {"n_resamples": 99},
        {"seed": -1},
        {"weighting": "other"},
    ],
)
def test_invalid_calibration_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        simulate_cluster_bootstrap_calibration(**kwargs)
