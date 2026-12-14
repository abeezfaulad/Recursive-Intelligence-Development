import math

import pytest

from rid.core import (
    audit_flis_approximation,
    FLISRegularityCertificate,
    FullFaceThirdDerivativeCertificate,
    approximate_flis_from_loss_derivatives,
    binary_logistic_affine_third_derivative_bound,
)


def test_quadratic_taylor_model_recovers_singleton_and_pair_interactions():
    # L(x) = 10 - 2*x0 - 3*x1 + x0^2 + 1.5*x1^2 - 4*x0*x1.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[-2.0, -3.0],
        loss_hessian=[[2.0, -4.0], [-4.0, 3.0]],
        third_derivative_bound=0.0,
    )
    assert result.interactions[frozenset({0})] == pytest.approx(1.0)
    assert result.interactions[frozenset({1})] == pytest.approx(1.5)
    assert result.interactions[frozenset({0, 1})] == pytest.approx(4.0)
    assert all(bound == 0.0 for bound in result.absolute_error_bounds.values())


def test_certified_bound_contains_cubic_pair_interaction():
    # Add 0.2*(x0^2*x1 + x0*x1^2) to the quadratic loss above.
    # The third-derivative tensor has Frobenius norm below 1 on the cube,
    # hence its operator norm is also bounded by M3=1.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[-2.0, -3.0],
        loss_hessian=[[2.0, -4.0], [-4.0, 3.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
    )
    exact_pair_interaction = 3.6
    lower, upper = result.interval((0, 1))
    assert lower <= exact_pair_interaction <= upper
    assert result.interactions[frozenset({0, 1})] == pytest.approx(4.0)
    assert result.absolute_error_bounds[frozenset({0, 1})] == pytest.approx(
        (2.0 + (2.0 ** 1.5)) / 6.0
    )


def test_higher_order_interaction_is_zero_estimate_with_nonzero_bound():
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[0.0, 0.0, 0.0],
        loss_hessian=[[0.0] * 3 for _ in range(3)],
        third_derivative_bound=2.0,
        subsets=[(0, 1, 2)],
    )
    key = frozenset({0, 1, 2})
    assert result.interactions[key] == 0.0
    assert result.absolute_error_bounds[key] > 0.0



def test_direct_ftc_bound_covers_four_way_interaction_without_reusing_triple_face_bound():
    # L(x) = 0.01*x0*x1*x2*x3. On the x3=0 triple face,
    # d012 L is zero; on the complete four-coordinate face its supremum is
    # 0.01. The third-derivative tensor has 24 potentially nonzero entries,
    # each at most 0.01, so its Frobenius norm is <= 0.01*sqrt(24) < 0.05.
    # Hence M3=0.05 is a valid full-cube operator-norm bound.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[0.0] * 4,
        loss_hessian=[[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.05,
        subsets=[(0, 1, 2, 3)],
        coordinatewise_third_derivative_bounds={(0, 1, 2): 0.0},
    )
    key = frozenset({0, 1, 2, 3})
    exact_interaction = -0.01
    lower, upper = result.interval((0, 1, 2, 3))
    assert lower <= exact_interaction <= upper
    assert result.bound_methods[key] == "global_operator_norm_direct_ftc"
    assert result.absolute_error_bounds[key] >= 0.1
    old_taylor_bound = 0.05 * (4 + 6 * 2 ** 1.5 + 4 * 3 ** 1.5 + 4 ** 1.5) / 6
    assert result.absolute_error_bounds[key] < old_taylor_bound



def test_full_face_certificate_covers_higher_order_interaction_on_complete_target_face():
    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(2, 0, 1),
        face_coordinates=(3, 2, 1, 0),
        bound=0.01,
        norm="absolute_coordinate_partial",
        proof_method="analytic polynomial derivative",
        provenance="symbolic derivation: L=0.01*x0*x1*x2*x3",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[0.0] * 4,
        loss_hessian=[[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.5,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_certificates=[certificate],
    )
    key = frozenset({0, 1, 2, 3})
    assert result.bound_methods[key] == "full_face_coordinate_partial_direct_ftc"
    assert result.full_face_certificates[key] == certificate
    assert result.absolute_error_bounds[key] == pytest.approx(0.02)
    lower, upper = result.interval((0, 1, 2, 3))
    assert lower <= -0.01 <= upper


def test_full_face_certificate_is_not_reused_when_its_domain_misses_a_target_coordinate():
    too_small = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2),
        bound=0.0,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="triple-face-only",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.5,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_certificates=[too_small],
    )
    key = frozenset({0, 1, 2, 3})
    assert key not in result.full_face_certificates
    assert result.bound_methods[key] == "global_operator_norm_direct_ftc"


def test_full_face_certificate_may_cover_target_face_with_additional_free_coordinates():
    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2, 3, 4),
        bound=0.02,
        norm="absolute_coordinate_partial",
        proof_method="interval enclosure",
        provenance="certificate artifact #A-17",
        verification_state="independently_reviewed",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 5,
        [[0.0] * 5 for _ in range(5)],
        third_derivative_bound=1.0,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_certificates=[certificate],
    )
    key = frozenset({0, 1, 2, 3})
    assert result.full_face_certificates[key] == certificate
    assert result.absolute_error_bounds[key] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"derivative_multi_index": (0, 0, 1)}, "three distinct"),
        ({"face_coordinates": (0, 1)}, "contained in face_coordinates"),
        ({"norm": "frobenius"}, "norm must"),
        ({"proof_method": ""}, "proof_method"),
        ({"provenance": " "}, "provenance"),
        ({"verification_state": "diagnostic_only"}, "verification_state"),
        ({"bound": -0.1}, "non-negative"),
    ],
)
def test_full_face_certificate_rejects_invalid_metadata(kwargs, message):
    values = {
        "derivative_multi_index": (0, 1, 2),
        "face_coordinates": (0, 1, 2, 3),
        "bound": 0.1,
        "norm": "absolute_coordinate_partial",
        "proof_method": "analytic",
        "provenance": "test",
        "verification_state": "caller_asserted",
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=message):
        FullFaceThirdDerivativeCertificate(**values)


def test_full_face_certificate_rejects_out_of_range_coordinates_for_model_dimension():
    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 3),
        face_coordinates=(0, 1, 2, 3),
        bound=0.1,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="test",
        verification_state="caller_asserted",
    )
    with pytest.raises(ValueError, match="out-of-range"):
        approximate_flis_from_loss_derivatives(
            [0.0] * 3,
            [[0.0] * 3 for _ in range(3)],
            third_derivative_bound=1.0,
            subsets=[(0, 1, 2)],
            full_face_third_derivative_certificates=[certificate],
        )




def test_local_only_mode_uses_complete_local_certificates_without_global_m3():
    from rid import audit_flis_approximation

    full_face = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2, 3),
        bound=0.01,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="full-face local-only test",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=None,
        subsets=[(0,), (0, 1), (0, 1, 2, 3)],
        coordinatewise_third_derivative_bounds={
            (0, 0, 0): 0.006,
            (0, 0, 1): 0.01,
            (0, 1, 1): 0.02,
        },
        full_face_third_derivative_certificates=[full_face],
    )
    assert result.third_derivative_bound is None
    assert result.bound_methods[frozenset({0})] == "face_local_third_partial"
    assert result.bound_methods[frozenset({0, 1})] == "face_local_third_partial"
    assert result.bound_methods[frozenset({0, 1, 2, 3})] == "full_face_coordinate_partial_direct_ftc"
    report = audit_flis_approximation(result)
    assert report["valid_internal_structure"] is True
    assert report["global_certificates_checked"] == 0
    assert report["direct_ftc_certificates_checked"] == 0
    assert report["face_local_certificates_checked"] == 2
    assert report["full_face_certificates_checked"] == 1
    assert report["third_derivative_bound"] is None


def test_local_only_mode_fails_closed_when_one_requested_interaction_lacks_a_certificate():
    with pytest.raises(ValueError, match=r"third_derivative_bound=None.*missing \[1\]"):
        approximate_flis_from_loss_derivatives(
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
            third_derivative_bound=None,
            subsets=[(0,), (1,)],
            coordinatewise_third_derivative_bounds={(0, 0, 0): 0.1},
        )



def test_error_components_remain_separate_and_sampling_interval_is_labeled():
    from rid import audit_flis_approximation

    certificate = FullFaceThirdDerivativeCertificate(
        derivative_multi_index=(0, 1, 2),
        face_coordinates=(0, 1, 2, 3),
        bound=0.01,
        norm="absolute_coordinate_partial",
        proof_method="analytic",
        provenance="error decomposition fixture",
        verification_state="caller_asserted",
    )
    key_tuple = (0, 1, 2, 3)
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=0.5,
        subsets=[key_tuple],
        full_face_third_derivative_certificates=[certificate],
        measurement_error_bounds={key_tuple: 0.002},
        sampling_uncertainty_bounds={key_tuple: 0.004},
        sampling_confidence_level=0.95,
        sampling_method="pre-registered independent-task bootstrap",
        sampling_provenance="sampling protocol hash: 2c7e",
        distribution_shift_allowances={key_tuple: 0.003},
    )
    key = frozenset(key_tuple)
    assert result.truncation_error_bounds[key] == pytest.approx(0.02)
    assert result.derivative_estimation_error_bounds[key] == 0.0
    assert result.measurement_error_bounds[key] == 0.002
    assert result.sampling_uncertainty_bounds[key] == 0.004
    assert result.sampling_confidence_level == 0.95
    assert result.sampling_method.startswith("pre-registered")
    assert result.distribution_shift_allowances[key] == 0.003
    assert result.floating_point_enclosure_bounds[key] >= 0.0
    deterministic_lower, deterministic_upper = result.interval(key_tuple)
    sampling_lower, sampling_upper = result.sampling_interval(key_tuple)
    assert sampling_lower < deterministic_lower
    assert sampling_upper > deterministic_upper
    deterministic_components = (
        result.truncation_error_bounds[key]
        + result.derivative_estimation_error_bounds[key]
        + result.measurement_error_bounds[key]
        + result.distribution_shift_allowances[key]
    )
    assert result.absolute_error_bounds[key] >= deterministic_components
    assert result.absolute_error_bounds[key] < (
        deterministic_components + result.sampling_uncertainty_bounds[key]
    )
    report = audit_flis_approximation(result)
    assert report["sampling_components_checked"] == 1
    assert report["measurement_components_checked"] == 1
    assert report["distribution_shift_components_checked"] == 1
    assert report["floating_point_components_checked"] == 1


def test_sampling_uncertainty_requires_confidence_method_and_provenance():
    with pytest.raises(ValueError, match="sampling_confidence_level"):
        approximate_flis_from_loss_derivatives(
            [0.0],
            [[0.0]],
            third_derivative_bound=0.0,
            subsets=[(0,)],
            sampling_uncertainty_bounds={(0,): 0.1},
        )


def test_sampling_interval_is_unavailable_without_sampling_uncertainty():
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=0.0,
        subsets=[(0,)],
    )
    with pytest.raises(ValueError, match="no sampling uncertainty"):
        result.sampling_interval((0,))


def test_error_component_maps_reject_unrequested_interactions():
    with pytest.raises(ValueError, match="not requested"):
        approximate_flis_from_loss_derivatives(
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
            third_derivative_bound=0.0,
            subsets=[(0,)],
            measurement_error_bounds={(1,): 0.1},
        )


def test_default_computes_only_singletons_and_pairs():
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0, 0.0],
        [[0.0] * 3 for _ in range(3)],
        third_derivative_bound=0.5,
    )
    assert set(result.interactions) == {
        frozenset({0}), frozenset({1}), frozenset({2}),
        frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2}),
    }


def test_rejects_non_symmetric_hessian():
    with pytest.raises(ValueError, match="symmetric"):
        approximate_flis_from_loss_derivatives(
            [0.0, 0.0], [[1.0, 2.0], [3.0, 1.0]],
            third_derivative_bound=1.0,
        )


def test_rejects_invalid_hessian_shape():
    with pytest.raises(ValueError, match="square"):
        approximate_flis_from_loss_derivatives(
            [0.0, 0.0], [[1.0]], third_derivative_bound=1.0
        )


def test_rejects_negative_or_non_finite_third_derivative_bound():
    for value in (-1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="third_derivative_bound"):
            approximate_flis_from_loss_derivatives(
                [0.0], [[0.0]], third_derivative_bound=value
            )


def test_rejects_duplicate_or_out_of_range_intervention_indices():
    args = ([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="duplicate"):
        approximate_flis_from_loss_derivatives(
            *args, third_derivative_bound=1.0, subsets=[(0, 0)]
        )
    with pytest.raises(ValueError, match="out-of-range"):
        approximate_flis_from_loss_derivatives(
            *args, third_derivative_bound=1.0, subsets=[(0, 2)]
        )


def test_interval_requires_a_requested_subset():
    result = approximate_flis_from_loss_derivatives(
        [0.0], [[0.0]], third_derivative_bound=1.0
    )
    with pytest.raises(KeyError):
        result.interval((0, 1))


def test_face_local_pair_certificate_is_tighter_and_contains_exact_interaction():
    # L has third partials d001=0.4 and d011=0.4 on the full two-coordinate face.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[-2.0, -3.0],
        loss_hessian=[[2.0, -4.0], [-4.0, 3.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
        coordinatewise_third_derivative_bounds={
            (0, 0, 1): 0.4,
            (0, 1, 1): 0.4,
        },
    )
    key = frozenset({0, 1})
    exact_pair_improvement = 3.6
    lower, upper = result.interval((0, 1))
    assert lower <= exact_pair_improvement <= upper
    assert result.absolute_error_bounds[key] == pytest.approx(0.4)
    assert result.bound_methods[key] == "face_local_third_partial"
    assert result.absolute_error_bounds[key] < (2.0 + 2.0 ** 1.5) / 6.0


def test_face_local_third_order_certificate_recovers_sparse_cubic_bound():
    # L(x) = 0.002*x0*x1*x2; the exact third-order loss dividend is 0.002.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[0.0, 0.0, 0.0],
        loss_hessian=[[0.0] * 3 for _ in range(3)],
        third_derivative_bound=1.44,
        subsets=[(0, 1, 2)],
        coordinatewise_third_derivative_bounds={(0, 1, 2): 0.002},
    )
    key = frozenset({0, 1, 2})
    assert result.interactions[key] == 0.0
    assert result.absolute_error_bounds[key] == pytest.approx(0.002)
    assert result.bound_methods[key] == "face_local_third_partial"
    assert result.absolute_error_bounds[key] < 1.44 * (
        3 + 3 * 2 ** 1.5 + 3 ** 1.5
    ) / 6.0


def test_face_local_singleton_certificate_uses_third_derivative_remainder():
    # L(x) = x^3/6 has a unit third derivative and exact improvement -1/6.
    result = approximate_flis_from_loss_derivatives(
        loss_gradient=[0.0],
        loss_hessian=[[0.0]],
        third_derivative_bound=1.0,
        subsets=[(0,)],
        coordinatewise_third_derivative_bounds={(0, 0, 0): 1.0},
    )
    assert result.absolute_error_bounds[frozenset({0})] == pytest.approx(1.0 / 6.0)
    lower, upper = result.interval((0,))
    assert lower <= -1.0 / 6.0 <= upper


def test_missing_face_local_partials_fall_back_to_global_certificate():
    global_result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
    )
    fallback_result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
        coordinatewise_third_derivative_bounds={(0, 0, 1): 0.1},
    )
    key = frozenset({0, 1})
    assert fallback_result.absolute_error_bounds[key] == pytest.approx(
        global_result.absolute_error_bounds[key]
    )
    assert fallback_result.bound_methods[key] == "global_operator_norm_taylor"


def test_rejects_invalid_coordinatewise_third_derivative_bounds():
    base = ([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]])
    for bounds, message in [
        ({(0, 1): 0.1}, "three indices"),
        ({(0, 1, 2): 0.1}, "out of range"),
        ({(0, 0, 1): -0.1}, "non-negative"),
        ({(0, 0, 1): 0.1, (1, 0, 0): 0.2}, "duplicates"),
    ]:
        with pytest.raises(ValueError, match=message):
            approximate_flis_from_loss_derivatives(
                *base,
                third_derivative_bound=1.0,
                coordinatewise_third_derivative_bounds=bounds,
            )


def test_face_local_certificate_never_replaces_a_tighter_global_bound():
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
        coordinatewise_third_derivative_bounds={
            (0, 0, 1): 1.0,
            (0, 1, 1): 1.0,
        },
    )
    key = frozenset({0, 1})
    global_bound = (2.0 + 2.0 ** 1.5) / 6.0
    assert result.absolute_error_bounds[key] == pytest.approx(global_bound)
    assert result.bound_methods[key] == "global_operator_norm_taylor"


def test_rejects_non_finite_approximation_estimate_from_finite_derivatives():
    with pytest.raises(ValueError, match="interaction estimate"):
        approximate_flis_from_loss_derivatives(
            [-1.7e308],
            [[-1.7e308]],
            third_derivative_bound=0.0,
        )


def test_interval_rejects_overflowing_endpoints():
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=1.0,
    )
    key = frozenset({0})
    from dataclasses import replace
    forged = replace(
        result,
        interactions={key: 1.7e308},
        absolute_error_bounds={key: 1.7e308},
    )
    with pytest.raises(ValueError, match="interval exceeds"):
        forged.interval((0,))


def test_derivative_estimation_uncertainty_is_propagated_to_singleton_and_pair():
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=0.0,
        subsets=[(0,), (0, 1)],
        gradient_error_bounds=[0.03, 0.04],
        hessian_error_bounds=[[0.02, 0.05], [0.05, 0.06]],
    )
    assert result.absolute_error_bounds[frozenset({0})] >= 0.03 + 0.5 * 0.02
    assert result.absolute_error_bounds[frozenset({0, 1})] >= 0.05
    from rid.core import audit_flis_approximation
    report = audit_flis_approximation(result)
    assert report["interactions_checked"] == 2


def test_interval_rounds_endpoints_outwards():
    result = approximate_flis_from_loss_derivatives(
        [0.0], [[0.0]], third_derivative_bound=0.1
    )
    key = frozenset({0})
    lower, upper = result.interval((0,))
    assert lower < result.interactions[key] - result.absolute_error_bounds[key]
    assert upper > result.interactions[key] + result.absolute_error_bounds[key]


def test_rejects_invalid_derivative_estimation_error_bounds():
    with pytest.raises(ValueError, match="gradient_error_bounds"):
        approximate_flis_from_loss_derivatives(
            [0.0], [[0.0]], third_derivative_bound=1.0,
            gradient_error_bounds=[-0.1],
        )
    with pytest.raises(ValueError, match="hessian_error_bounds"):
        approximate_flis_from_loss_derivatives(
            [0.0], [[0.0]], third_derivative_bound=1.0,
            hessian_error_bounds=[[0.0, 0.1]],
        )


def test_audit_rejects_asymmetric_hessian_estimation_error_bounds():
    from dataclasses import replace
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=0.0,
        subsets=[(0, 1)],
        hessian_error_bounds=[[0.0, 0.0], [0.0, 0.0]],
    )
    malformed = replace(result, hessian_error_bounds=((0.0, 0.1), (0.2, 0.0)))
    from rid.core import audit_flis_approximation
    with pytest.raises(ValueError, match="Hessian error bounds must be symmetric"):
        audit_flis_approximation(malformed)



def test_binary_logistic_affine_certificate_is_uniform_and_outward_rounded():
    from decimal import Decimal
    from math import sqrt

    bound = binary_logistic_affine_third_derivative_bound(
        [[1.0, -2.0], [0.5, 0.25]]
    )
    # The exact L1 certificate is (3^3 + 0.75^3) / (10 * 2).
    assert Decimal.from_float(bound) >= Decimal("1.37109375")

    # The exact coefficient maximum is 1/(6*sqrt(3)); the simpler 1/10
    # constant in the certificate is strictly larger.
    maximum_point = (3.0 - sqrt(3.0)) / 6.0
    coefficient = maximum_point * (1.0 - maximum_point) * (1.0 - 2.0 * maximum_point)
    one_dimensional_bound = binary_logistic_affine_third_derivative_bound([[1.0]])
    assert abs(coefficient) <= one_dimensional_bound
    assert Decimal.from_float(one_dimensional_bound) >= Decimal("0.1")
    # The nearest binary64 value is already above 0.1, so no extra ULP is needed.
    assert one_dimensional_bound == float(Decimal("0.1"))


def test_binary_logistic_affine_certificate_is_zero_for_zero_design():
    assert binary_logistic_affine_third_derivative_bound(
        [[0.0, 0.0], [0.0, 0.0]]
    ) == 0.0


def test_binary_logistic_affine_certificate_rejects_invalid_designs():
    invalid_designs = [
        [],
        [[]],
        [[1.0], [1.0, 2.0]],
        [[True]],
        [["1.0"]],
        [[math.nan]],
        [[math.inf]],
    ]
    for design in invalid_designs:
        with pytest.raises(ValueError):
            binary_logistic_affine_third_derivative_bound(design)


def test_binary_logistic_affine_certificate_is_in_root_public_api():
    import rid

    assert rid.binary_logistic_affine_third_derivative_bound is (
        binary_logistic_affine_third_derivative_bound
    )


def test_binary_logistic_affine_certificate_bounds_third_tensor_contractions():
    from math import exp, sqrt

    design = (
        (1.0, -2.0, 0.5),
        (-0.25, 0.75, 1.5),
        (0.5, 0.5, -1.0),
    )
    offsets = (-1.0, 0.25, 2.0)
    labels = (0.0, 1.0, 0.5)
    bound = binary_logistic_affine_third_derivative_bound(design)

    def sigmoid(value):
        if value >= 0:
            return 1.0 / (1.0 + exp(-value))
        exponential = exp(value)
        return exponential / (1.0 + exponential)

    directions = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0 / sqrt(2.0), 1.0 / sqrt(2.0), 0.0),
        (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)),
        (1.0 / sqrt(3.0), -1.0 / sqrt(3.0), 1.0 / sqrt(3.0)),
    )
    points = (
        (0.0, 0.0, 0.0),
        (0.5, 0.5, 0.5),
        (1.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
    )

    for point in points:
        coefficients = []
        for row, offset, label in zip(design, offsets, labels, strict=True):
            logit = offset + sum(a * x for a, x in zip(row, point, strict=True))
            probability = sigmoid(logit)
            coefficients.append(
                probability * (1.0 - probability) * (1.0 - 2.0 * probability)
            )
        for u in directions:
            for v in directions:
                for w in directions:
                    contraction = sum(
                        coefficient
                        * sum(a * q for a, q in zip(row, u, strict=True))
                        * sum(a * q for a, q in zip(row, v, strict=True))
                        * sum(a * q for a, q in zip(row, w, strict=True))
                        for coefficient, row in zip(coefficients, design, strict=True)
                    ) / len(design)
                    assert abs(contraction) <= bound


def test_binary_logistic_affine_certificate_rejects_integer_float_overflow():
    with pytest.raises(ValueError, match="must be finite"):
        binary_logistic_affine_third_derivative_bound([[10**400]])


def test_singleton_hessian_error_bound_does_not_underflow_to_zero():
    smallest_positive = float.fromhex("0x0.0000000000001p-1022")
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=0.0,
        subsets=[(0,)],
        gradient_error_bounds=[0.0],
        hessian_error_bounds=[[smallest_positive]],
    )
    bound = result.absolute_error_bounds[frozenset({0})]
    assert bound > 0.0
    assert bound >= smallest_positive


def test_positive_subnormal_is_preserved_by_global_taylor_certificates():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    for subset in ((0,), (0, 1)):
        dimension = len(subset)
        result = approximate_flis_from_loss_derivatives(
            [0.0] * dimension,
            [[0.0] * dimension for _ in range(dimension)],
            third_derivative_bound=smallest,
            subsets=[subset],
        )
        assert result.absolute_error_bounds[frozenset(subset)] > 0.0


def test_positive_subnormal_is_preserved_by_face_local_singleton_division():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=1.0,
        subsets=[(0,)],
        coordinatewise_third_derivative_bounds={(0, 0, 0): smallest},
    )
    key = frozenset({0})
    assert result.bound_methods[key] == "face_local_third_partial"
    assert result.face_local_error_bounds[key] > 0.0
    assert result.absolute_error_bounds[key] > 0.0


def test_positive_subnormal_is_preserved_by_face_local_pair_division():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=1.0,
        subsets=[(0, 1)],
        coordinatewise_third_derivative_bounds={
            (0, 0, 1): smallest,
            (0, 1, 1): 0.0,
        },
    )
    key = frozenset({0, 1})
    assert result.bound_methods[key] == "face_local_third_partial"
    assert result.face_local_error_bounds[key] > 0.0
    assert result.absolute_error_bounds[key] > 0.0


def test_outward_division_preserves_positive_subnormal_contributions():
    from rid.core.flis_approx import _div_up

    smallest = float.fromhex("0x0.0000000000001p-1022")
    assert _div_up(smallest, 6.0) >= smallest
    assert _div_up(smallest, 2.0) >= smallest
    assert _div_up(0.0, 6.0) == 0.0


def test_certified_smoothing_adds_the_boolean_corner_mismatch_bound():
    certificate = FLISRegularityCertificate(
        route="certified_smoothing",
        face_coordinates=(0, 1),
        objective_sup_error_bound=0.01,
        proof_method="uniform approximation proof",
        provenance="smoothing certificate: smooth-model-17",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=0.0,
        subsets=[(0, 1)],
        regularity_certificate=certificate,
    )
    key = frozenset({0, 1})
    assert result.truncation_error_bounds[key] == 0.0
    assert result.regularity_approximation_error_bounds[key] == pytest.approx(0.04)
    assert result.absolute_error_bounds[key] >= 0.04
    report = audit_flis_approximation(result)
    assert report["regularity_components_checked"] == 1
    assert report["nonsmooth_certificates_checked"] == 0


def test_nonsmooth_theorem_route_certifies_relu_kink_without_a_c3_m3_claim():
    # L(x)=max(0, x-1/2)^2 has baseline derivatives g=h=0, but
    # L(1)-L(0)=1/4. Its third derivative is undefined at the kink.
    # A direct theorem bound of 1/4 covers the singleton interaction.
    certificate = FLISRegularityCertificate(
        route="nonsmooth_theorem",
        face_coordinates=(0,),
        interaction_error_bounds={frozenset({0}): 0.25},
        proof_method="direct finite-difference theorem",
        provenance="closed-form ReLU-square kink example",
        verification_state="caller_asserted",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0],
        [[0.0]],
        third_derivative_bound=None,
        subsets=[(0,)],
        regularity_certificate=certificate,
    )
    key = frozenset({0})
    assert result.third_derivative_bound is None
    assert result.bound_methods[key] == "regularity_nonsmooth_theorem"
    assert result.truncation_error_bounds[key] == 0.0
    assert result.regularity_approximation_error_bounds[key] == 0.25
    lower, upper = result.interval((0,))
    assert lower <= -0.25 <= upper
    report = audit_flis_approximation(result)
    assert report["nonsmooth_certificates_checked"] == 1
    assert report["global_certificates_checked"] == 0


def test_activation_region_partition_requires_explicit_boundary_handling():
    certificate = FLISRegularityCertificate(
        route="activation_region_partition",
        face_coordinates=(0, 1),
        interaction_error_bounds={frozenset({0, 1}): 0.12},
        proof_method="piecewise-polynomial region aggregation",
        provenance="partition proof artifact: relu-grid-2",
        verification_state="caller_asserted",
        boundary_handling="all shared faces and kink intersections included",
    )
    result = approximate_flis_from_loss_derivatives(
        [0.0, 0.0],
        [[0.0, 0.0], [0.0, 0.0]],
        third_derivative_bound=None,
        subsets=[(0, 1)],
        regularity_certificate=certificate,
    )
    key = frozenset({0, 1})
    assert result.bound_methods[key] == "regularity_activation_region_partition"
    assert result.regularity_approximation_error_bounds[key] == 0.12
    assert audit_flis_approximation(result)["nonsmooth_certificates_checked"] == 1


def test_direct_nonsmooth_route_rejects_mixed_c3_certificates():
    certificate = FLISRegularityCertificate(
        route="nonsmooth_theorem",
        face_coordinates=(0,),
        interaction_error_bounds={frozenset({0}): 0.1},
        proof_method="direct theorem",
        provenance="test artifact",
        verification_state="caller_asserted",
    )
    with pytest.raises(ValueError, match="cannot be mixed with C3"):
        approximate_flis_from_loss_derivatives(
            [0.0],
            [[0.0]],
            third_derivative_bound=0.0,
            subsets=[(0,)],
            regularity_certificate=certificate,
        )


def test_smoothing_certificate_requires_uniform_objective_gap():
    with pytest.raises(ValueError, match="requires objective_sup_error_bound"):
        FLISRegularityCertificate(
            route="certified_smoothing",
            face_coordinates=(0,),
            proof_method="uniform proof",
            provenance="test",
            verification_state="caller_asserted",
        )


def test_activation_partition_requires_boundary_contract():
    with pytest.raises(ValueError, match="explicit boundary_handling"):
        FLISRegularityCertificate(
            route="activation_region_partition",
            face_coordinates=(0,),
            interaction_error_bounds={frozenset({0}): 0.1},
            proof_method="region partition",
            provenance="test",
            verification_state="caller_asserted",
        )


def test_nonsmooth_regularization_certificate_must_cover_every_requested_subset():
    certificate = FLISRegularityCertificate(
        route="nonsmooth_theorem",
        face_coordinates=(0, 1),
        interaction_error_bounds={frozenset({0}): 0.1},
        proof_method="direct theorem",
        provenance="partial coverage test",
        verification_state="caller_asserted",
    )
    with pytest.raises(ValueError, match="coverage mismatch"):
        approximate_flis_from_loss_derivatives(
            [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]],
            third_derivative_bound=None,
            subsets=[(0,), (1,)],
            regularity_certificate=certificate,
        )



def test_regularity_certificate_rejects_invalid_types_and_duplicate_normalized_keys():
    with pytest.raises(ValueError, match="unsupported FLIS regularity route"):
        FLISRegularityCertificate(
            route=[],
            face_coordinates=(0,),
            proof_method="analytic",
            provenance="test",
            verification_state="caller_asserted",
        )
    with pytest.raises(ValueError, match="interaction_error_bounds must be a mapping"):
        FLISRegularityCertificate(
            route="nonsmooth_theorem",
            face_coordinates=(0, 1),
            interaction_error_bounds=None,
            proof_method="analytic",
            provenance="test",
            verification_state="caller_asserted",
        )
    with pytest.raises(ValueError, match="duplicate normalized subsets"):
        FLISRegularityCertificate(
            route="nonsmooth_theorem",
            face_coordinates=(0, 1),
            interaction_error_bounds={(0, 1): 0.1, (1, 0): 0.1},
            proof_method="analytic",
            provenance="test",
            verification_state="caller_asserted",
        )


