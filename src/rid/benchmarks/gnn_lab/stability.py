"""Local quadratic diagnostics for RID's few-shot stability assumptions.

This module does not certify a nonlinear GINE network. It computes exact
stability quantities for a supplied symmetric quadratic local model, making
the assumptions and the finite-step recurrence executable and testable.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np


def quadratic_adaptation_diagnostics(
    hessian: Any,
    theta_continuous: Any,
    theta_discrete: Any,
    linear_continuous: Any,
    linear_discrete: Any,
    *,
    step_size: float,
    structural_distance: float,
    steps: int = 10,
    symmetry_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Evaluate the transfer recurrence for two quadratic support objectives.

    The objectives are
        L_j(theta) = 0.5 * theta.T @ H @ theta - b_j.T @ theta.

    They share a symmetric Hessian H and differ only in b_j. For this exact
    quadratic model, the gradient-step contraction factor is
        q = ||I - eta H||_2
          = max_i |1 - eta * lambda_i(H)|,
    and the gradient discrepancy is ||b_c - b_d||_2 at every parameter.

    The returned K_g is the *observed local ratio*
    ||b_c-b_d|| / structural_distance, not a uniform theorem constant for
    arbitrary graphs, parameter values, or neural networks. A q < 1 result
    certifies contraction only for this supplied quadratic model.

    This is a diagnostic/sanity tool, not a GINE Hessian extractor and not a
    proof that the nonlinear RID implementation satisfies the theorem.
    """
    h = np.asarray(hessian, dtype=float)
    tc = np.asarray(theta_continuous, dtype=float).reshape(-1)
    td = np.asarray(theta_discrete, dtype=float).reshape(-1)
    bc = np.asarray(linear_continuous, dtype=float).reshape(-1)
    bd = np.asarray(linear_discrete, dtype=float).reshape(-1)

    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] == 0:
        raise ValueError("hessian must be a non-empty square matrix")
    dimension = h.shape[0]
    if any(vector.size != dimension for vector in (tc, td, bc, bd)):
        raise ValueError("parameter and linear-term vectors must match Hessian dimension")
    if not all(np.all(np.isfinite(value)) for value in (h, tc, td, bc, bd)):
        raise ValueError("all inputs must be finite")
    if not np.allclose(h, h.T, rtol=0.0, atol=symmetry_tolerance):
        raise ValueError("hessian must be symmetric within symmetry_tolerance")
    if not isfinite(float(step_size)) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if not isfinite(float(structural_distance)) or structural_distance < 0:
        raise ValueError("structural_distance must be finite and non-negative")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if not isfinite(float(symmetry_tolerance)) or symmetry_tolerance < 0:
        raise ValueError("symmetry_tolerance must be finite and non-negative")

    eigenvalues = np.linalg.eigvalsh(h)
    eta = float(step_size)
    q = float(np.max(np.abs(1.0 - eta * eigenvalues)))
    gradient_discrepancy = float(np.linalg.norm(bc - bd))
    d_g = float(structural_distance)

    if d_g > 0:
        empirical_k_g = gradient_discrepancy / d_g
        structural_ratio_defined = True
    elif gradient_discrepancy == 0:
        empirical_k_g = 0.0
        structural_ratio_defined = True
    else:
        empirical_k_g = None
        structural_ratio_defined = False

    theta_c, theta_d = tc.copy(), td.copy()
    initial_gap = float(np.linalg.norm(theta_c - theta_d))
    observed_gaps = [initial_gap]
    bounds = [initial_gap]
    for t in range(int(steps)):
        theta_c = theta_c - eta * (h @ theta_c - bc)
        theta_d = theta_d - eta * (h @ theta_d - bd)
        observed_gaps.append(float(np.linalg.norm(theta_c - theta_d)))
        geometric_sum = sum(q**power for power in range(t + 1))
        bounds.append(q ** (t + 1) * initial_gap + eta * gradient_discrepancy * geometric_sum)

    tolerance = 1e-10 * max(1.0, max(bounds, default=0.0))
    bound_holds = all(actual <= bound + tolerance for actual, bound in zip(observed_gaps, bounds))
    return {
        "dimension": int(dimension),
        "hessian_eigenvalue_min": float(eigenvalues.min()),
        "hessian_eigenvalue_max": float(eigenvalues.max()),
        "step_size": eta,
        "local_contraction_factor_q": q,
        "contractive_for_supplied_quadratic": bool(q < 1.0),
        "structural_distance": d_g,
        "gradient_discrepancy": gradient_discrepancy,
        "empirical_local_K_g": empirical_k_g,
        "structural_ratio_defined": structural_ratio_defined,
        "initial_parameter_gap": initial_gap,
        "observed_parameter_gaps": tuple(observed_gaps),
        "theoretical_recurrence_bounds": tuple(bounds),
        "recurrence_bound_holds": bool(bound_holds),
        "steps": int(steps),
        "scope": (
            "Exact for the supplied shared-Hessian quadratic objectives only; "
            "not a uniform certificate for nonlinear GINE/RID models."
        ),
    }


__all__ = ["quadratic_adaptation_diagnostics"]
