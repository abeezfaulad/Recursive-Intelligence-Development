"""Tests for matched-budget non-structural baselines."""
import numpy as np

from rid.benchmarks.structural_baselines import (
    POLYNOMIAL_DEGREES,
    RIDGE_GRID,
    RBF_LENGTH_SCALES,
    polynomial_design,
    polynomial_ridge_query_loss,
    rbf_kernel_ridge_query_loss,
    tune_polynomial_baseline,
    tune_rbf_kernel_baseline,
)


def _episode(seed=3):
    rng = np.random.default_rng(seed)
    support_x = rng.normal(size=(28, 5))
    query_x = rng.normal(size=(48, 5))
    support_y = support_x[:, 0] * support_x[:, 1] * support_x[:, 2] * support_x[:, 3]
    query_y = query_x[:, 0] * query_x[:, 1] * query_x[:, 2] * query_x[:, 3]
    return support_x, support_y, query_x, query_y


def test_polynomial_design_contains_all_monomials_through_degree():
    X = np.asarray([[1.0, 2.0, 3.0]])
    assert polynomial_design(X, 1).shape == (1, 3)
    assert polynomial_design(X, 2).shape == (1, 9)
    assert polynomial_design(X, 4).shape == (1, 69)


def test_discovery_tuners_choose_only_declared_hyperparameters():
    episodes = [_episode(1), _episode(2), _episode(3)]
    polynomial = tune_polynomial_baseline(episodes)
    kernel = tune_rbf_kernel_baseline(episodes)
    assert polynomial["degree"] in POLYNOMIAL_DEGREES
    assert polynomial["ridge"] in RIDGE_GRID
    assert kernel["length_scale"] in RBF_LENGTH_SCALES
    assert kernel["alpha"] in RIDGE_GRID


def test_polynomial_and_rbf_query_losses_are_finite():
    episode = _episode()
    assert np.isfinite(polynomial_ridge_query_loss(
        episode, degree=4, ridge=0.1
    ))
    assert np.isfinite(rbf_kernel_ridge_query_loss(
        episode, length_scale=1.0, alpha=0.1
    ))


def test_tuning_is_deterministic_for_fixed_discovery_episodes():
    episodes = [_episode(11), _episode(12)]
    assert tune_polynomial_baseline(episodes) == tune_polynomial_baseline(episodes)
    assert tune_rbf_kernel_baseline(episodes) == tune_rbf_kernel_baseline(episodes)
