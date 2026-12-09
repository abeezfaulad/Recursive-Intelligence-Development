"""Conditional smoothness bound for one-step retention on old tasks.

This utility computes a bound from caller-supplied gradient-error and
smoothness certificates. It does not estimate or certify those quantities.
"""
from __future__ import annotations

import numpy as np


def smoothness_retention_bound(
    estimated_old_task_gradient,
    update,
    *,
    gradient_error_bound: float,
    smoothness_bound: float,
) -> dict[str, float]:
    """Upper-bound an old-task loss increase for a proposed parameter update.

    Assumptions supplied by the caller:
      * the old-task loss has smoothness_bound-Lipschitz gradient on the
        entire segment from theta to theta + update;
      * the Euclidean error between the true old-task gradient at theta and
        estimated_old_task_gradient is at most gradient_error_bound.

    Under those assumptions, the loss increase is at most

        g_hat.T @ update + eta * ||update|| + (beta / 2) * ||update||**2.

    The returned number can be negative. A caller may compare bound with a
    prespecified per-task harm budget. This function does not verify either
    certificate and is not itself a retention guarantee.
    """
    gradient = np.asarray(estimated_old_task_gradient, dtype=float)
    delta = np.asarray(update, dtype=float)
    if gradient.ndim != 1 or delta.ndim != 1 or gradient.shape != delta.shape:
        raise ValueError("gradient and update must be finite 1-D vectors of equal shape")
    if gradient.size == 0:
        raise ValueError("gradient and update must be non-empty")
    if not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(delta)):
        raise ValueError("gradient and update must contain only finite values")

    eta = float(gradient_error_bound)
    beta = float(smoothness_bound)
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("gradient_error_bound must be finite and non-negative")
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("smoothness_bound must be finite and non-negative")

    norm_delta = float(np.linalg.norm(delta))
    linear = float(np.dot(gradient, delta))
    estimation = eta * norm_delta
    curvature = 0.5 * beta * norm_delta * norm_delta
    return {
        "linear_term": linear,
        "gradient_estimation_term": estimation,
        "curvature_term": curvature,
        "update_norm": norm_delta,
        "bound": float(linear + estimation + curvature),
    }
