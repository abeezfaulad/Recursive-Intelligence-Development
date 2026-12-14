from dataclasses import replace

import pytest

from rid import (
    Candidate,
    FLISRegularityCertificate,
    FullFaceThirdDerivativeCertificate,
    approximate_flis_from_loss_derivatives,
    audit_flis_approximation,
    evaluate_candidate,
    explain_candidate_evaluation,
)


def test_candidate_explanation_reconstructs_accepted_gate():
    result = evaluate_candidate(
        Candidate("candidate-1", "add relation", cost=0.01),
        [0.5, 0.5, 0.5],
        [0.02, 0.02, 0.02],
        retention_weight=1.0,
        retention_budget=0.1,
        confidence_z=1.645,
    )
    report = explain_candidate_evaluation(
        result, retention_weight=1.0, retention_budget=0.1
    )
    assert report["decision"] == "accept"
    assert all(report["checks"].values())


def test_candidate_explanation_rejects_policy_or_record_tampering():
    result = evaluate_candidate(
        Candidate("candidate-2", "unsafe"),
        [-0.2, -0.2],
        [0.2, 0.2],
        retention_budget=0.1,
    )
    with pytest.raises(ValueError, match="rejection reasons"):
        explain_candidate_evaluation(
            result, retention_weight=1.0, retention_budget=0.5
        )
    forged = replace(result, conservative_net_gain=999.0)
    with pytest.raises(ValueError, match="internally inconsistent"):
        explain_candidate_evaluation(
            forged, retention_weight=1.0, retention_budget=0.1
        )


def test_flis_audit_recomputes_conditional_taylor_bound():
    approximation = approximate_flis_from_loss_derivatives(
        [-1.0, -2.0],
        [[2.0, -0.5], [-0.5, 3.0]],
        third_derivative_bound=0.7,
    )
    report = audit_flis_approximation(approximation)
    assert report["valid_internal_structure"] is True
    assert report["interactions_checked"] == 3
    assert "cannot certify" in report["certified_bound_warning"]



def test_flis_audit_recomputes_direct_ftc_certificate():
    approximation = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.05,
        subsets=[(0, 1, 2, 3)],
    )
    report = audit_flis_approximation(approximation)
    assert report["valid_internal_structure"] is True
    assert report["direct_ftc_certificates_checked"] == 1
    assert report["global_certificates_checked"] == 0



def test_flis_audit_recomputes_full_face_certificate_and_domain():
    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2, 3),
        bound=0.01,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="four-variable polynomial",
        verification_state="caller_asserted",
    )
    approximation = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.5,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_certificates=[certificate],
    )
    report = audit_flis_approximation(approximation)
    assert report["valid_internal_structure"] is True
    assert report["full_face_certificates_checked"] == 1


def test_flis_audit_rejects_full_face_certificate_outside_target_domain():
    from types import MappingProxyType

    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2, 3),
        bound=0.01,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="four-variable polynomial",
        verification_state="caller_asserted",
    )
    approximation = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.5,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_certificates=[certificate],
    )
    forged = replace(
        approximation,
        full_face_certificates=MappingProxyType({
            frozenset({0, 1, 2, 3}): FullFaceThirdDerivativeCertificate(
                derivative_multi_index=(0, 1, 2),
                face_coordinates=(0, 1, 2),
                bound=0.01,
                norm="absolute_coordinate_partial",
                proof_method="analytic",
                provenance="incorrectly narrowed domain",
                verification_state="caller_asserted",
            )
        }),
    )
    with pytest.raises(ValueError, match="full-face certificate"):
        audit_flis_approximation(forged)



def test_flis_audit_rejects_global_method_when_no_global_m3_was_supplied():
    approximation = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=None,
        subsets=[(0,)],
        coordinatewise_third_derivative_bounds={(0, 0, 0): 0.06},
    )
    forged = replace(
        approximation,
        bound_methods={frozenset({0}): "global_operator_norm_taylor"},
    )
    with pytest.raises(ValueError, match="looser global bound"):
        audit_flis_approximation(forged)



def test_flis_audit_rejects_understated_component_even_when_aggregate_is_large():
    from types import MappingProxyType

    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=0.0,
        subsets=[(0,)],
        measurement_error_bounds={(0,): 0.1},
    )
    forged = replace(
        result,
        measurement_error_bounds=MappingProxyType({frozenset({0}): 0.0}),
    )
    with pytest.raises(ValueError, match="aggregate error bound does not match"):
        audit_flis_approximation(forged)


def test_flis_audit_rejects_understated_floating_point_component():
    from types import MappingProxyType

    result = approximate_flis_from_loss_derivatives(
        [1.0e16],
        [[1.0]],
        third_derivative_bound=0.0,
        subsets=[(0,)],
    )
    key = frozenset({0})
    forged = replace(
        result,
        floating_point_enclosure_bounds=MappingProxyType({key: 0.0}),
    )
    with pytest.raises(ValueError, match="floating-point enclosure"):
        audit_flis_approximation(forged)



def test_flis_audit_rejects_sampling_bound_without_confidence_metadata():
    from types import MappingProxyType

    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=0.0,
        subsets=[(0,)],
        sampling_uncertainty_bounds={(0,): 0.1},
        sampling_confidence_level=0.95,
        sampling_method="bootstrap",
        sampling_provenance="protocol: sample-a",
    )
    forged = replace(
        result,
        sampling_confidence_level=None,
        sampling_method=None,
        sampling_provenance=None,
        sampling_uncertainty_bounds=MappingProxyType({frozenset({0}): 0.1}),
    )
    with pytest.raises(ValueError, match="sampling confidence level is required"):
        audit_flis_approximation(forged)


def test_flis_audit_rejects_forged_error_bound():
    from rid.core.flis_approx import FLISApproximation
    from types import MappingProxyType

    approximation = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=1.0,
        subsets=[(0,)],
    )
    forged = replace(
        approximation,
        absolute_error_bounds=MappingProxyType({frozenset({0}): 0.0}),
    )
    with pytest.raises(ValueError, match="understated Taylor error bound"):
        audit_flis_approximation(forged)



def test_candidate_explanation_reports_cumulative_retention_block():
    from dataclasses import replace

    result = evaluate_candidate(
        Candidate("candidate-3", "another update"),
        [0.5, 0.5],
        [0.04, 0.04],
        retention_budget=0.1,
    )
    blocked = replace(
        result,
        accepted=False,
        reasons=(*result.reasons, "cumulative_retention_budget_exceeded"),
    )
    report = explain_candidate_evaluation(
        blocked,
        retention_weight=1.0,
        retention_budget=0.1,
        cumulative_retention_budget=0.05,
        prior_cumulative_damage=0.02,
    )
    assert report["decision"] == "abstain"
    assert report["checks"]["cumulative_retention_within_budget"] is False


def test_flis_audit_accepts_valid_face_local_certificates():
    approximation = approximate_flis_from_loss_derivatives(
        [0.1, 0.2],
        [[0.3, 0.1], [0.1, 0.4]],
        third_derivative_bound=1.0,
        coordinatewise_third_derivative_bounds={
            (0, 0, 0): 0.1,
            (1, 1, 1): 0.1,
            (0, 0, 1): 0.1,
            (0, 1, 1): 0.1,
        },
    )

    report = audit_flis_approximation(approximation)

    assert report["valid_internal_structure"] is True
    assert report["interactions_checked"] == 3
    assert report["face_local_certificates_checked"] == 3
    assert report["global_certificates_checked"] == 0


def test_flis_audit_never_accepts_understated_bound_within_tolerance():
    from types import MappingProxyType

    approximation = approximate_flis_from_loss_derivatives(
        [0.1],
        [[0.2]],
        third_derivative_bound=1.0,
    )
    key = frozenset({0})
    required = approximation.absolute_error_bounds[key]
    # This shortfall is smaller than the default audit tolerance. It must
    # still fail because certificate bounds are one-sided safety claims.
    understated = replace(
        approximation,
        absolute_error_bounds=MappingProxyType({key: required - 5e-10}),
    )
    with pytest.raises(ValueError, match="understated Taylor error bound"):
        audit_flis_approximation(understated)


def test_flis_audit_rejects_forged_smoothing_gap_component():
    from types import MappingProxyType

    certificate = FLISRegularityCertificate(
        route="certified_smoothing",
        face_coordinates=(0, 1),
        objective_sup_error_bound=0.01,
        proof_method="uniform gap proof",
        provenance="smoothing audit test",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=0.0,
        subsets=[(0, 1)],
        regularity_certificate=certificate,
    )
    forged = replace(
        result,
        regularity_approximation_error_bounds=MappingProxyType({
            frozenset({0, 1}): 0.0
        }),
    )
    with pytest.raises(ValueError, match="regularity approximation component"):
        audit_flis_approximation(forged)


def test_flis_audit_rejects_nonsmooth_bound_method_tampering():
    certificate = FLISRegularityCertificate(
        route="nonsmooth_theorem",
        face_coordinates=(0,),
        interaction_error_bounds={frozenset({0}): 0.25},
        proof_method="closed-form theorem",
        provenance="ReLU-square kink",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=None,
        subsets=[(0,)],
        regularity_certificate=certificate,
    )
    forged = replace(
        result,
        bound_methods={frozenset({0}): "global_operator_norm_taylor"},
    )
    with pytest.raises(ValueError, match="nonsmooth certificate provenance"):
        audit_flis_approximation(forged)


