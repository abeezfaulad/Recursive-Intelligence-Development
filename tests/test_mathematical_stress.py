"""Seeded numerical stress checks for RID's conditional deterministic bounds.

These tests are regression checks over finite generated examples. They do not
replace the analytic proofs or certify the assumptions for arbitrary models.
"""
from itertools import combinations, permutations

import numpy as np
import pytest

from rid.core import compute_flis, approximate_flis_from_loss_derivatives
from rid.benchmarks.gnn_fewshot import query_mse_stability_bound


def _all_nonempty_subsets(items):
    return [
        subset
        for size in range(1, len(items) + 1)
        for subset in combinations(items, size)
    ]


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_random_cubic_losses_obey_flis_taylor_remainder(dimension):
    rng = np.random.default_rng(20261206 + dimension)
    items = list(range(dimension))
    subsets = _all_nonempty_subsets(items)

    for _ in range(20):
        gradient = rng.normal(size=dimension)
        raw_hessian = rng.normal(size=(dimension, dimension))
        hessian = (raw_hessian + raw_hessian.T) / 2.0

        raw_tensor = rng.normal(size=(dimension, dimension, dimension))
        tensor = sum(
            np.transpose(raw_tensor, axes=axes)
            for axes in permutations(range(3))
        ) / 6.0
        # Frobenius norm upper-bounds the Euclidean trilinear operator norm.
        third_derivative_bound = float(np.linalg.norm(tensor.ravel()))

        def loss(x):
            return float(
                gradient @ x
                + 0.5 * x @ hessian @ x
                + np.einsum("ijk,i,j,k", tensor, x, x, x) / 6.0
            )

        coalition_losses = {}
        for size in range(dimension + 1):
            for coalition in combinations(items, size):
                corner = np.zeros(dimension)
                corner[list(coalition)] = 1.0
                coalition_losses[frozenset(coalition)] = loss(corner)

        exact = compute_flis(coalition_losses, items)
        approximation = approximate_flis_from_loss_derivatives(
            loss_gradient=gradient,
            loss_hessian=hessian,
            third_derivative_bound=third_derivative_bound,
            subsets=subsets,
        )

        for subset in subsets:
            key = frozenset(subset)
            observed_error = abs(
                exact.interactions[key] - approximation.interactions[key]
            )
            assert observed_error <= approximation.absolute_error_bounds[key] + 1e-9


@pytest.mark.parametrize("seed", range(30))
def test_random_ridge_updates_obey_finite_and_contractive_bounds(seed):
    rng = np.random.default_rng(seed + 8100)
    n_support = int(rng.integers(3, 10))
    n_features = int(rng.integers(2, 7))
    z_continuous = rng.normal(size=(n_support, n_features))
    z_discrete = rng.normal(size=(n_support, n_features))
    labels = rng.normal(size=n_support)
    ridge = float(rng.uniform(0.05, 1.0))
    spectral_bound = max(
        np.linalg.norm(z_continuous, 2),
        np.linalg.norm(z_discrete, 2),
    )
    smoothness = spectral_bound**2 / n_support + ridge
    step_size = 0.5 / smoothness
    steps = 12

    w_continuous = np.zeros(n_features)
    w_discrete = np.zeros(n_features)
    max_iterate_norm = 0.0
    for _ in range(steps):
        grad_continuous = (
            z_continuous.T @ (z_continuous @ w_continuous - labels)
            / n_support
            + ridge * w_continuous
        )
        grad_discrete = (
            z_discrete.T @ (z_discrete @ w_discrete - labels)
            / n_support
            + ridge * w_discrete
        )
        w_continuous -= step_size * grad_continuous
        w_discrete -= step_size * grad_discrete
        max_iterate_norm = max(
            max_iterate_norm,
            float(np.linalg.norm(w_continuous)),
            float(np.linalg.norm(w_discrete)),
        )

    delta_z = float(np.linalg.norm(z_continuous - z_discrete, 2))
    y_norm = float(np.linalg.norm(labels))
    epsilon_gradient = (
        delta_z * (2.0 * spectral_bound * max_iterate_norm + y_norm)
        / n_support
    )
    actual_distance = float(np.linalg.norm(w_continuous - w_discrete))

    finite_bound = (
        epsilon_gradient / smoothness
        * ((1.0 + step_size * smoothness) ** steps - 1.0)
    )
    contraction = max(
        abs(1.0 - step_size * ridge),
        abs(1.0 - step_size * smoothness),
    )
    contractive_bound = (
        step_size * epsilon_gradient
        * (1.0 - contraction**steps) / (1.0 - contraction)
    )

    assert actual_distance <= finite_bound + 1e-9
    assert actual_distance <= contractive_bound + 1e-9


@pytest.mark.parametrize("seed", range(50))
def test_random_finite_query_mse_inequality(seed):
    rng = np.random.default_rng(seed + 1900)
    n_query = int(rng.integers(2, 20))
    n_features = int(rng.integers(1, 8))
    query_continuous = rng.normal(size=(n_query, n_features))
    query_discrete = rng.normal(size=(n_query, n_features))
    weights_continuous = rng.normal(size=n_features)
    weights_discrete = rng.normal(size=n_features)
    labels = rng.normal(size=n_query)

    result = query_mse_stability_bound(
        query_continuous,
        query_discrete,
        weights_continuous,
        weights_discrete,
        labels,
    )
    assert result["bound_holds"]
    assert (
        result["observed_absolute_query_mse_difference"]
        <= result["query_mse_difference_upper_bound"] + 1e-10
    )
