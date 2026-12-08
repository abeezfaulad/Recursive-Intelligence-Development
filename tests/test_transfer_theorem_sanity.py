"""Numerical sanity checks for the conditional few-shot stability theorem.

These tests verify the recurrence on a controlled strongly-convex quadratic.
They do not prove that a RID neural model satisfies the theorem assumptions.
"""
import numpy as np


def _gradient_step(theta, hessian, linear_term, step_size):
    return theta - step_size * (hessian @ theta - linear_term)


def test_quadratic_adaptation_stays_inside_structural_stability_bound():
    rng = np.random.default_rng(20261208)
    dimension = 8
    raw = rng.normal(size=(dimension, dimension))
    hessian = raw.T @ raw + 2.0 * np.eye(dimension)
    eigenvalues = np.linalg.eigvalsh(hessian)
    mu, smoothness = float(eigenvalues.min()), float(eigenvalues.max())
    step_size = 1.0 / smoothness
    contraction = max(abs(1.0 - step_size * mu), abs(1.0 - step_size * smoothness))
    assert 0.0 <= contraction < 1.0

    theta_c = rng.normal(size=dimension)
    theta_d = theta_c + 0.15 * rng.normal(size=dimension)
    initial_gap = float(np.linalg.norm(theta_c - theta_d))

    direction = rng.normal(size=dimension)
    direction /= np.linalg.norm(direction)
    gradient_perturbation = 0.03
    linear_c = np.zeros(dimension)
    linear_d = gradient_perturbation * direction

    eta = step_size
    observed = []
    certified = []
    for iteration in range(21):
        actual_gap = float(np.linalg.norm(theta_c - theta_d))
        bound = (
            contraction**iteration * initial_gap
            + eta * gradient_perturbation
            * (1.0 - contraction**iteration) / (1.0 - contraction)
        )
        observed.append(actual_gap)
        certified.append(bound)
        assert actual_gap <= bound + 1e-12

        theta_c = _gradient_step(theta_c, hessian, linear_c, eta)
        theta_d = _gradient_step(theta_d, hessian, linear_d, eta)

    assert observed[-1] < observed[0]
    assert certified[-1] >= observed[-1]
    assert len(observed) == 21


def test_zero_structural_perturbation_preserves_identical_iterates():
    rng = np.random.default_rng(42)
    dimension = 5
    raw = rng.normal(size=(dimension, dimension))
    hessian = raw.T @ raw + np.eye(dimension)
    theta_c = rng.normal(size=dimension)
    theta_d = theta_c.copy()
    linear = rng.normal(size=dimension)
    eta = 0.5 / float(np.linalg.eigvalsh(hessian).max())

    for _ in range(30):
        theta_c = _gradient_step(theta_c, hessian, linear, eta)
        theta_d = _gradient_step(theta_d, hessian, linear, eta)
        np.testing.assert_allclose(theta_c, theta_d, rtol=0.0, atol=1e-14)
