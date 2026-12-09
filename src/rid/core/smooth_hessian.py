"""Monte Carlo Gaussian-smoothed Hessian estimates from gradient evaluations.

This implements a Stein-identity estimator for the Hessian of a Gaussian-
smoothed scalar function. It does not estimate the classical pointwise Hessian
of a ReLU network, and its reported standard errors are Monte Carlo standard
errors rather than finite-sample confidence guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class SmoothHessianEstimate:
    """Symmetric smoothed-Hessian estimate and elementwise Monte Carlo SE."""

    hessian: np.ndarray
    standard_error: np.ndarray
    sigma: float
    samples: int
    seed: int
    estimand: str = "Hessian of Gaussian-convolved scalar function"


def estimate_gaussian_smoothed_hessian(
    gradient_fn: Callable[[np.ndarray], Sequence[float]],
    point: Sequence[float],
    *,
    sigma: float,
    samples: int = 20_000,
    seed: int = 0,
) -> SmoothHessianEstimate:
    r"""Estimate ∇² E[f(x + σZ)] using Stein's identity.

    For Z~N(0,I), the identity is
        ∇² f_σ(x) = (1/σ) E[∇f(x + σZ) Zᵀ].
    The returned estimate symmetrizes the sample mean. The elementwise SE is
    computed from the symmetrized per-sample contributions. A caller must
    supply a gradient function and justify its existence/integrability under
    the Gaussian perturbation. The smoothing scale sigma is part of the
    scientific estimand, not a numerical tuning parameter to hide.
    """
    if not callable(gradient_fn):
        raise TypeError("gradient_fn must be callable")
    x = np.asarray(point, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("point must be a non-empty finite vector")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.default_rng(seed)
    contributions = np.empty((samples, x.size, x.size), dtype=np.float64)
    for index in range(samples):
        z = rng.normal(size=x.size)
        gradient = np.asarray(gradient_fn(x + sigma * z), dtype=np.float64)
        if gradient.shape != x.shape or not np.all(np.isfinite(gradient)):
            raise ValueError("gradient_fn must return a finite vector matching point")
        raw = np.outer(gradient, z) / sigma
        contributions[index] = (raw + raw.T) * 0.5

    estimate = contributions.mean(axis=0)
    standard_error = contributions.std(axis=0, ddof=1) / np.sqrt(samples)
    return SmoothHessianEstimate(
        hessian=estimate,
        standard_error=standard_error,
        sigma=float(sigma),
        samples=samples,
        seed=seed,
    )
