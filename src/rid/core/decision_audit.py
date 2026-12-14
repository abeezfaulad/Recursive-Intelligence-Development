"""Explain and structurally audit RID decisions and FLIS approximations.

Audits check internal consistency of recorded values. They cannot certify
sample independence, statistical coverage, model derivatives, a third-
derivative bound, or the truth of external evidence.
"""
from __future__ import annotations

from math import comb, isclose, isfinite
from typing import Any

from rid.core.evaluation import CandidateEvaluation
from rid.core.flis_approx import (
    FLISApproximation,
    FullFaceThirdDerivativeCertificate,
    _add_up,
    _best_full_face_certificate,
    _global_interaction_error_certificate,
    _up,
)


def explain_candidate_evaluation(evaluation: CandidateEvaluation, *,
                                retention_weight: float,
                                retention_budget: float,
                                cumulative_retention_budget: float | None = None,
                                prior_cumulative_damage: float = 0.0,
                                tolerance: float = 1e-9) -> dict[str, Any]:
    """Return a human-readable, internally checked explanation of a decision."""
    if not isinstance(evaluation, CandidateEvaluation):
        raise TypeError("evaluation must be a CandidateEvaluation")
    weight, budget, tol = float(retention_weight), float(retention_budget), float(tolerance)
    if not isfinite(weight) or weight < 0:
        raise ValueError("retention_weight must be finite and non-negative")
    if budget < 0 or budget != budget:
        raise ValueError("retention_budget must be non-negative")
    if not isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be finite and non-negative")
    expected_net = (evaluation.future_gain_lcb
                    - weight * evaluation.old_task_damage_ucb
                    - evaluation.candidate.cost)
    if not isclose(expected_net, evaluation.conservative_net_gain,
                   rel_tol=tol, abs_tol=tol):
        raise ValueError("recorded conservative_net_gain is internally inconsistent")
    prior = float(prior_cumulative_damage)
    if not isfinite(prior):
        raise ValueError("prior_cumulative_damage must be finite")
    cumulative_exceeded = False
    cumulative_budget = None
    if cumulative_retention_budget is not None:
        cumulative_budget = float(cumulative_retention_budget)
        if not isfinite(cumulative_budget) or cumulative_budget < 0:
            raise ValueError("cumulative_retention_budget must be finite and non-negative")
        cumulative_exceeded = prior + evaluation.old_task_damage_ucb > cumulative_budget

    reasons: list[str] = []
    if evaluation.future_gain_lcb <= 0:
        reasons.append("future_gain_not_confidently_positive")
    if evaluation.old_task_damage_ucb > budget:
        reasons.append("retention_budget_exceeded")
    if expected_net <= 0:
        reasons.append("conservative_net_gain_not_positive")
    if cumulative_exceeded:
        reasons.append("cumulative_retention_budget_exceeded")
    if tuple(reasons) != evaluation.reasons:
        raise ValueError("recorded rejection reasons do not match the supplied policy")
    if evaluation.accepted != (not reasons):
        raise ValueError("accepted flag does not match the supplied policy")
    checks = {"future_gain_positive": evaluation.future_gain_lcb > 0,
              "retention_within_budget": evaluation.old_task_damage_ucb <= budget,
              "net_gain_positive": expected_net > 0}
    if cumulative_budget is not None:
        checks["cumulative_retention_within_budget"] = not cumulative_exceeded
    return {
        "candidate_id": evaluation.candidate.candidate_id,
        "decision": "accept" if evaluation.accepted else "abstain",
        "checks": checks,
        "metrics": {
            "observations": evaluation.observations,
            "mean_future_gain": evaluation.mean_future_gain,
            "future_gain_lower_bound": evaluation.future_gain_lcb,
            "mean_old_task_damage": evaluation.mean_old_task_damage,
            "old_task_damage_upper_bound": evaluation.old_task_damage_ucb,
            "conservative_net_gain": expected_net,
            "candidate_cost": evaluation.candidate.cost,
        },
        "policy": {
            "retention_weight": weight,
            "retention_budget": budget,
            "cumulative_retention_budget": cumulative_budget,
            "prior_cumulative_damage": prior,
        },
        "reasons": list(reasons),
        "limitations": [
            "This checks recorded decision consistency, not statistical coverage.",
            "Normal-approximation bounds require study-specific calibration.",
            "Raw observations are not retained, so this audit cannot recompute them.",
        ],
    }


def audit_flis_approximation(approximation: FLISApproximation, *,
                             tolerance: float = 1e-9) -> dict[str, Any]:
    """Check estimate/bound structure and recompute the stated Taylor remainder.

    A successful audit does not establish that the caller-supplied third
    derivative bound is valid over the full intervention cube.
    """
    if not isinstance(approximation, FLISApproximation):
        raise TypeError("approximation must be a FLISApproximation")
    tol = float(tolerance)
    if not isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if (isinstance(approximation.dimension, bool)
            or not isinstance(approximation.dimension, int)
            or approximation.dimension < 1):
        raise ValueError("dimension must be a positive integer")
    raw_m3 = approximation.third_derivative_bound
    m3 = None if raw_m3 is None else float(raw_m3)
    if m3 is not None and (not isfinite(m3) or m3 < 0):
        raise ValueError("third_derivative_bound must be finite and non-negative")
    if approximation.gradient_error_bounds and len(approximation.gradient_error_bounds) != approximation.dimension:
        raise ValueError("gradient error-bound dimension mismatch")
    if approximation.hessian_error_bounds and (
        len(approximation.hessian_error_bounds) != approximation.dimension
        or any(len(row) != approximation.dimension for row in approximation.hessian_error_bounds)
    ):
        raise ValueError("Hessian error-bound dimension mismatch")
    gradient_errors = approximation.gradient_error_bounds or (0.0,) * approximation.dimension
    hessian_errors = approximation.hessian_error_bounds or tuple(
        (0.0,) * approximation.dimension for _ in range(approximation.dimension)
    )
    if any(not isfinite(float(v)) or float(v) < 0 for v in gradient_errors):
        raise ValueError("gradient error bounds must be finite and non-negative")
    if any(not isfinite(float(v)) or float(v) < 0 for row in hessian_errors for v in row):
        raise ValueError("Hessian error bounds must be finite and non-negative")
    for i in range(approximation.dimension):
        for j in range(i + 1, approximation.dimension):
            if not isclose(float(hessian_errors[i][j]), float(hessian_errors[j][i]), rel_tol=0.0, abs_tol=tol):
                raise ValueError("Hessian error bounds must be symmetric")
    interaction_keys = set(approximation.interactions)
    if interaction_keys != set(approximation.absolute_error_bounds):
        raise ValueError("interaction and error-bound keys differ")
    methods = dict(approximation.bound_methods)
    local_bounds = dict(approximation.face_local_error_bounds)
    if methods and set(methods) != interaction_keys:
        raise ValueError("interaction and certificate-method keys differ")
    if not set(local_bounds) <= interaction_keys:
        raise ValueError("face-local certificate keys contain an unknown interaction")
    full_face_records = dict(approximation.full_face_certificates)
    if not set(full_face_records) <= interaction_keys:
        raise ValueError("full-face certificate keys contain an unknown interaction")
    checked = 0
    local_checked = 0
    global_checked = 0
    direct_ftc_checked = 0
    full_face_checked = 0
    for subset, estimate in approximation.interactions.items():
        if not isinstance(subset, frozenset) or not subset or any(
            isinstance(index, bool) or not isinstance(index, int)
            or index < 0 or index >= approximation.dimension for index in subset
        ):
            raise ValueError("interaction contains invalid coordinates")
        estimate_value = float(estimate)
        bound_value = float(approximation.absolute_error_bounds[subset])
        if not isfinite(estimate_value) or not isfinite(bound_value) or bound_value < 0:
            raise ValueError("interaction estimates and bounds must be finite; bounds non-negative")
        order = len(subset)
        if m3 is None:
            expected_global = None
            expected_global_method = None
        else:
            expected_global, expected_global_method = _global_interaction_error_certificate(order, m3)
        local_value = float(local_bounds[subset]) if subset in local_bounds else None
        full_face_record = full_face_records.get(subset)
        full_face_candidate = (
            _best_full_face_certificate(tuple(sorted(subset)), (full_face_record,))
            if full_face_record is not None else None
        )
        if full_face_record is not None and full_face_candidate is None:
            raise ValueError("full-face certificate does not cover its recorded interaction")
        method = methods.get(subset, expected_global_method)
        if (method == "full_face_coordinate_partial_direct_ftc") != (full_face_record is not None):
            raise ValueError("full-face certificate provenance does not match the selected bound method")
        if method == "global_operator_norm_taylor":
            if expected_global is None or expected_global_method != method:
                raise ValueError("certificate provenance selects a looser global bound")
            if local_value is not None:
                if not isfinite(local_value) or local_value < 0:
                    raise ValueError("face-local error bounds must be finite and non-negative")
                if local_value <= expected_global:
                    raise ValueError("certificate provenance selects a looser global bound")
            if full_face_candidate is not None and full_face_candidate[0] <= expected_global:
                raise ValueError("certificate provenance omitted a tighter full-face certificate")
            if full_face_record is not None and full_face_candidate is None:
                raise ValueError("full-face certificate does not cover its recorded interaction")
            expected = expected_global
            global_checked += 1
        elif method == "global_operator_norm_direct_ftc":
            if expected_global is None or expected_global_method != method:
                raise ValueError("certificate provenance selects a looser global bound")
            if local_value is not None:
                if not isfinite(local_value) or local_value < 0:
                    raise ValueError("face-local error bounds must be finite and non-negative")
                if local_value <= expected_global:
                    raise ValueError("certificate provenance selects a looser global bound")
            if full_face_candidate is not None and full_face_candidate[0] <= expected_global:
                raise ValueError("certificate provenance omitted a tighter full-face certificate")
            expected = expected_global
            direct_ftc_checked += 1
        elif method == "face_local_third_partial":
            if subset not in local_bounds or order > 3:
                raise ValueError("face-local certificate provenance is incomplete")
            local_value = float(local_bounds[subset])
            if not isfinite(local_value) or local_value < 0:
                raise ValueError("face-local error bounds must be finite and non-negative")
            if expected_global is not None and local_value > expected_global:
                raise ValueError("face-local certificate is looser than the global certificate")
            if full_face_candidate is not None and full_face_candidate[0] < local_value:
                raise ValueError("certificate provenance omitted a tighter full-face certificate")
            expected = local_value
            local_checked += 1
        elif method == "full_face_coordinate_partial_direct_ftc":
            if full_face_record is None or full_face_candidate is None:
                raise ValueError("full-face certificate provenance is incomplete")
            certificate_bound = full_face_candidate[0]
            if expected_global is not None and certificate_bound > expected_global:
                raise ValueError("full-face certificate is looser than the global certificate")
            if local_value is not None:
                if not isfinite(local_value) or local_value < 0:
                    raise ValueError("face-local error bounds must be finite and non-negative")
                if local_value <= certificate_bound:
                    raise ValueError("certificate provenance selects a looser full-face bound")
            expected = certificate_bound
            full_face_checked += 1
        else:
            raise ValueError(f"unknown certificate method {method!r}")
        members = tuple(sorted(subset))
        if len(members) == 1:
            i = members[0]
            derivative_uncertainty = _add_up(float(gradient_errors[i]), _up(0.5 * float(hessian_errors[i][i])))
        elif len(members) == 2:
            i, j = members
            derivative_uncertainty = float(hessian_errors[i][j])
        else:
            derivative_uncertainty = 0.0
        expected = _add_up(expected, derivative_uncertainty)
        # A certificate is a one-sided claim: tolerance must never permit
        # under-reporting the required deterministic error bound. Conservative
        # overestimates are valid; underestimates are rejected exactly.
        if bound_value < expected:
            raise ValueError(f"understated Taylor error bound for interaction {sorted(subset)}")
        checked += 1
    return {
        "valid_internal_structure": True,
        "dimension": approximation.dimension,
        "interactions_checked": checked,
        "global_certificates_checked": global_checked,
        "direct_ftc_certificates_checked": direct_ftc_checked,
        "face_local_certificates_checked": local_checked,
        "full_face_certificates_checked": full_face_checked,
        "third_derivative_bound": m3,
        "taylor_order": approximation.taylor_order,
        "certified_bound_warning": (
            "The audit recomputes the formula but cannot certify the truth of caller-supplied "
            "global or face-local derivative bounds, or authenticate their review provenance."
        ),
    }


__all__ = ["audit_flis_approximation", "explain_candidate_evaluation"]
