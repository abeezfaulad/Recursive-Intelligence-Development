"""Matched-budget polynomial and RBF-kernel baselines for structural transfer.

Hyperparameters are selected only on discovery episodes. Validation episodes
are used once for final reporting. Each baseline receives 16 candidate
configurations, matching the declared 4 x 4 tuning budget.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from statistics import fmean

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised by dependency-light installs
    np = None


POLYNOMIAL_DEGREES = (1, 2, 3, 4)
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0)
RBF_LENGTH_SCALES = (0.25, 0.5, 1.0, 2.0)


def _require_numpy():
    if np is None:
        raise RuntimeError(
            "NumPy is required for matched baselines; install ridpy[structural]."
        )


def polynomial_design(X, degree: int):
    """All monomials of total degree 1..degree, including repeated powers."""
    _require_numpy()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a finite, non-empty 2D array")
    if isinstance(degree, bool) or not isinstance(degree, int) or not 1 <= degree <= 4:
        raise ValueError("degree must be an integer in [1, 4]")
    columns = [
        np.prod(X[:, indices], axis=1)
        for order in range(1, degree + 1)
        for indices in combinations_with_replacement(range(X.shape[1]), order)
    ]
    return np.column_stack(columns)


def polynomial_ridge_query_loss(episode, *, degree: int, ridge: float) -> float:
    """Fit polynomial ridge on support and return independent query MSE."""
    _require_numpy()
    support_x, support_y, query_x, query_y = episode
    train = np.column_stack((np.ones(len(support_x)), polynomial_design(support_x, degree)))
    query = np.column_stack((np.ones(len(query_x)), polynomial_design(query_x, degree)))
    penalty = np.eye(train.shape[1], dtype=np.float64) * float(ridge)
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(train.T @ train + penalty, train.T @ support_y)
    residual = query @ weights - query_y
    return float(np.mean(residual * residual))


def _rbf_kernel(X, Z, length_scale: float):
    x_norm = np.sum(X * X, axis=1)[:, None]
    z_norm = np.sum(Z * Z, axis=1)[None, :]
    squared = np.maximum(x_norm + z_norm - 2.0 * X @ Z.T, 0.0)
    return np.exp(-squared / (2.0 * length_scale * length_scale))


def rbf_kernel_ridge_query_loss(episode, *, length_scale: float, alpha: float) -> float:
    """Fit RBF kernel ridge on support and return independent query MSE."""
    _require_numpy()
    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("length_scale must be finite and positive")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    support_x, support_y, query_x, query_y = episode
    train_kernel = _rbf_kernel(support_x, support_x, float(length_scale))
    query_kernel = _rbf_kernel(query_x, support_x, float(length_scale))
    coefficients = np.linalg.solve(
        train_kernel + float(alpha) * np.eye(len(support_x)), support_y
    )
    residual = query_kernel @ coefficients - query_y
    return float(np.mean(residual * residual))


def tune_polynomial_baseline(discovery_episodes):
    """Choose degree and ridge penalty by mean discovery-query MSE (16 configs)."""
    _require_numpy()
    best = None
    for degree in POLYNOMIAL_DEGREES:
        for ridge in RIDGE_GRID:
            score = fmean(
                polynomial_ridge_query_loss(episode, degree=degree, ridge=ridge)
                for episode in discovery_episodes
            )
            key = (score, degree, ridge)
            if best is None or key < best[0]:
                best = (key, {"degree": degree, "ridge": ridge})
    return dict(best[1])


def tune_rbf_kernel_baseline(discovery_episodes):
    """Choose RBF length scale and alpha by mean discovery-query MSE (16 configs)."""
    _require_numpy()
    best = None
    for length_scale in RBF_LENGTH_SCALES:
        for alpha in RIDGE_GRID:
            score = fmean(
                rbf_kernel_ridge_query_loss(
                    episode, length_scale=length_scale, alpha=alpha
                )
                for episode in discovery_episodes
            )
            key = (score, length_scale, alpha)
            if best is None or key < best[0]:
                best = (key, {"length_scale": length_scale, "alpha": alpha})
    return dict(best[1])


__all__ = [
    "POLYNOMIAL_DEGREES",
    "RIDGE_GRID",
    "RBF_LENGTH_SCALES",
    "polynomial_design",
    "polynomial_ridge_query_loss",
    "rbf_kernel_ridge_query_loss",
    "tune_polynomial_baseline",
    "tune_rbf_kernel_baseline",
]
