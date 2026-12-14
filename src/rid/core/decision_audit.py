"""Explain and structurally audit RID decisions and FLIS approximations.

Audits check internal consistency of recorded values. They cannot certify
sample independence, statistical coverage, model derivatives, a third-
derivative bound, or the truth of external evidence.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb, isclose, isfinite
from typing import Any

from rid.core.evaluation import CandidateEvaluation
from rid.core.flis_approx import (
    FLISApproximation,
    FullFaceThirdDerivativeCertificate,
    _add_up,
    _best_full_face_certificate,
    _compose_error_components,
    _mul_up,
    _normalize_regularity_certificate,
    _regularity_smoothing_error_bound,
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
    baseline_gradient = tuple(float(value) for value in approximation.baseline_loss_gradient)
    baseline_hessian = tuple(tuple(float(value) for value in row) for row in approximation.baseline_loss_hessian)
    if len(baseline_gradient) != approximation.dimension:
        raise ValueError("baseline loss-gradient dimension mismatch")
    if len(baseline_hessian) != approximation.dimension or any(
        len(row) != approximation.dimension for row in baseline_hessian
    ):
        raise ValueError("baseline loss-Hessian dimension mismatch")
    if any(not isfinite(value) for value in baseline_gradient) or any(
        not isfinite(value) for row in baseline_hessian for value in row
    ):
        raise ValueError("baseline loss derivatives must be finite")
    for i in range(approximation.dimension):
        for j in range(approximation.dimension):
            if baseline_hessian[i][j] != baseline_hessian[j][i]:
                raise ValueError("baseline loss-Hessian must be symmetric")
    interaction_keys = set(approximation.interactions)
    if interaction_keys != set(approximation.absolute_error_bounds):
        raise ValueError("interaction and error-bound keys differ")
    regularity = _normalize_regularity_certificate(
        approximation.regularity_certificate,
        tuple(interaction_keys),
        approximation.dimension,
    )
    direct_nonsmooth_route = (
        regularity is not None
        and regularity.route in {"activation_region_partition", "nonsmooth_theorem"}
    )
    methods = dict(approximation.bound_methods)
    local_bounds = dict(approximation.face_local_error_bounds)
    if methods and set(methods) != interaction_keys:
        raise ValueError("interaction and certificate-method keys differ")
    if not set(local_bounds) <= interaction_keys:
        raise ValueError("face-local certificate keys contain an unknown interaction")
    full_face_records = dict(approximation.full_face_certificates)
    if not set(full_face_records) <= interaction_keys:
        raise ValueError("full-face certificate keys contain an unknown interaction")
    if direct_nonsmooth_route and (
        m3 is not None or local_bounds or full_face_records
    ):
        raise ValueError(
            "direct nonsmooth remainder routes cannot be mixed with C3 derivative certificates"
        )
    truncation_bounds = dict(approximation.truncation_error_bounds)
    regularity_bounds = dict(approximation.regularity_approximation_error_bounds)
    derivative_component_bounds = dict(approximation.derivative_estimation_error_bounds)
    measurement_bounds = dict(approximation.measurement_error_bounds)
    distribution_bounds = dict(approximation.distribution_shift_allowances)
    floating_bounds = dict(approximation.floating_point_enclosure_bounds)
    required_component_maps = {
        "truncation": truncation_bounds,
        "regularity-approximation": regularity_bounds,
        "derivative-estimation": derivative_component_bounds,
        "measurement": measurement_bounds,
        "distribution-shift": distribution_bounds,
        "floating-point": floating_bounds,
    }
    for label, component_map in required_component_maps.items():
        if set(component_map) != interaction_keys:
            raise ValueError(f"{label} component keys must match the requested interactions")
        if any(not isfinite(float(value)) or float(value) < 0 for value in component_map.values()):
            raise ValueError(f"{label} components must be finite and non-negative")
    sampling_bounds = dict(approximation.sampling_uncertainty_bounds)
    if not set(sampling_bounds) <= interaction_keys:
        raise ValueError("sampling uncertainty keys contain an unrequested interaction")
    if any(not isfinite(float(value)) or float(value) < 0 for value in sampling_bounds.values()):
        raise ValueError("sampling uncertainty bounds must be finite and non-negative")
    if sampling_bounds:
        if approximation.sampling_confidence_level is None:
            raise ValueError("sampling confidence level is required when sampling bounds are supplied")
        try:
            confidence_level = float(approximation.sampling_confidence_level)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sampling confidence level must be finite") from exc
        if not isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
            raise ValueError("sampling confidence level must lie strictly between zero and one")
        if not isinstance(approximation.sampling_method, str) or not approximation.sampling_method.strip():
            raise ValueError("sampling method provenance is required")
        if not isinstance(approximation.sampling_provenance, str) or not approximation.sampling_provenance.strip():
            raise ValueError("sampling evidence provenance is required")
    elif any(value is not None for value in (
        approximation.sampling_confidence_level,
        approximation.sampling_method,
        approximation.sampling_provenance,
    )):
        raise ValueError("sampling metadata requires sampling uncertainty bounds")
    checked = 0
    local_checked = 0
    global_checked = 0
    direct_ftc_checked = 0
    full_face_checked = 0
    nonsmooth_checked = 0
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
        members = tuple(sorted(subset))
        if len(members) == 1:
            index = members[0]
            expected_estimate = -baseline_gradient[index] - 0.5 * baseline_hessian[index][index]
        elif len(members) == 2:
            left, right = members
            expected_estimate = -baseline_hessian[left][right]
        else:
            expected_estimate = 0.0
        if estimate_value != expected_estimate:
            raise ValueError("FLIS estimate does not match the recorded baseline derivatives")
        order = len(subset)
        if regularity is None:
            expected_regularity = 0.0
        elif regularity.route == "certified_smoothing":
            expected_regularity = _regularity_smoothing_error_bound(
                order, regularity.objective_sup_error_bound
            )
        else:
            expected_regularity = regularity.interaction_error_bounds[subset]
        regularity_value = float(regularity_bounds[subset])
        if regularity_value != expected_regularity:
            raise ValueError("regularity approximation component does not match its certificate")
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
        if direct_nonsmooth_route:
            expected_method = f"regularity_{regularity.route}"
            if method != expected_method:
                raise ValueError("nonsmooth certificate provenance does not match the selected method")
            if subset in local_bounds or subset in full_face_records:
                raise ValueError("nonsmooth certificate must not be mixed with C3 face certificates")
            expected = 0.0
            nonsmooth_checked += 1
        elif method == "global_operator_norm_taylor":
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
            derivative_uncertainty = _add_up(float(gradient_errors[i]), _mul_up(0.5, float(hessian_errors[i][i])))
        elif len(members) == 2:
            i, j = members
            derivative_uncertainty = float(hessian_errors[i][j])
        else:
            derivative_uncertainty = 0.0
        expected_truncation = expected
        truncation_value = float(truncation_bounds[subset])
        derivative_component_value = float(derivative_component_bounds[subset])
        if truncation_value < expected_truncation:
            raise ValueError(f"understated truncation error component for interaction {sorted(subset)}")
        if derivative_component_value < derivative_uncertainty:
            raise ValueError(f"understated derivative-estimation component for interaction {sorted(subset)}")
        measurement_value = float(measurement_bounds[subset])
        distribution_value = float(distribution_bounds[subset])
        if direct_nonsmooth_route and truncation_value != 0.0:
            raise ValueError("direct nonsmooth remainder must be recorded in its regularity component")
        expected_aggregate, expected_floating = _compose_error_components(
            members,
            estimate_value,
            truncation_value,
            derivative_component_value,
            measurement_value,
            distribution_value,
            regularity_value,
            baseline_gradient,
            baseline_hessian,
        )
        floating_value = float(floating_bounds[subset])
        minimum_taylor_radius = (
            Fraction.from_float(expected_truncation)
            + Fraction.from_float(derivative_uncertainty)
        )
        if Fraction.from_float(bound_value) < minimum_taylor_radius:
            raise ValueError(f"understated Taylor error bound for interaction {sorted(subset)}")
        if floating_value != expected_floating:
            raise ValueError(
                f"floating-point enclosure does not match its components for interaction {sorted(subset)}"
            )
        if bound_value != expected_aggregate:
            raise ValueError(
                f"aggregate error bound does not match its components for interaction {sorted(subset)}"
            )
        checked += 1
    return {
        "valid_internal_structure": True,
        "dimension": approximation.dimension,
        "interactions_checked": checked,
        "global_certificates_checked": global_checked,
        "direct_ftc_certificates_checked": direct_ftc_checked,
        "face_local_certificates_checked": local_checked,
        "full_face_certificates_checked": full_face_checked,
        "nonsmooth_certificates_checked": nonsmooth_checked,
        "regularity_components_checked": checked,
        "truncation_components_checked": checked,
        "derivative_estimation_components_checked": checked,
        "measurement_components_checked": checked,
        "distribution_shift_components_checked": checked,
        "floating_point_components_checked": checked,
        "sampling_components_checked": len(sampling_bounds),
        "sampling_confidence_level": approximation.sampling_confidence_level,
        "third_derivative_bound": m3,
        "taylor_order": approximation.taylor_order,
        "certified_bound_warning": (
            "The audit recomputes the component formulas and numeric enclosure. It cannot certify "
            "the truth of caller-supplied derivative/measurement/distribution/regularity bounds, "
            "authenticate review or sampling provenance, or establish statistical coverage."
        ),
    }


__all__ = ["audit_flis_approximation", "explain_candidate_evaluation"]
