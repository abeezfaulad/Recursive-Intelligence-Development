import math

import pytest

from rid.core import (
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


@pytest.mark.parametrize("subset", [
    (0, 1, 2),
    (0, 1, 2, 3),
    (0, 1, 2, 3, 4),
    (0, 1, 2, 3, 4, 5, 6, 7),
])
def test_direct_ftc_global_bound_is_used_for_orders_three_and_higher(subset):
    order = len(subset)
    m3 = 0.125
    result = approximate_flis_from_loss_derivatives(
        [0.0] * order,
        [[0.0] * order for _ in range(order)],
        third_derivative_bound=m3,
        subsets=[subset],
    )
    key = frozenset(subset)
    expected = math.ldexp(m3, order - 3)
    legacy_taylor_sum = (m3 / 6.0) * sum(
        math.comb(order, size) * size ** 1.5
        for size in range(1, order + 1)
    )

    assert result.interactions[key] == 0.0
    assert result.absolute_error_bounds[key] >= expected
    assert result.absolute_error_bounds[key] <= math.nextafter(expected, math.inf)
    assert result.absolute_error_bounds[key] < legacy_taylor_sum
    assert result.bound_methods[key] == "global_operator_norm_direct_ftc"


def test_three_coordinate_certificate_is_not_reused_on_a_four_way_face():
    # L(x) = x0*x1*x2*x3. On the old x3=0 triple face, partial_012 L is
    # zero; on the complete four-face its supremum is one and the four-way
    # dividend has magnitude one. The triple-face value cannot certify B.
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=24.0,
        subsets=[(0, 1, 2, 3)],
        coordinatewise_third_derivative_bounds={(0, 1, 2): 0.0},
    )
    key = frozenset({0, 1, 2, 3})
    assert result.absolute_error_bounds[key] >= 1.0
    assert result.bound_methods[key] == "global_operator_norm_direct_ftc"


def test_full_target_face_certificate_tightens_four_way_direct_ftc_bound():
    # For L(x) = x0*x1*x2*x3, partial_012 L = x3: its supremum on
    # the complete four-face is one, while it is zero on the smaller face x3=0.
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=24.0,
        subsets=[(0, 1, 2, 3)],
        coordinatewise_third_derivative_bounds={(0, 1, 2): 0.0},
        full_face_third_derivative_bounds={
            ((0, 1, 2, 3), (0, 1, 2)): 1.0,
        },
    )
    key = frozenset({0, 1, 2, 3})
    expected = 2.0 * 1.0
    assert result.absolute_error_bounds[key] >= expected
    assert result.absolute_error_bounds[key] <= math.nextafter(expected, math.inf)
    assert result.absolute_error_bounds[key] < 1.0 * math.ldexp(24.0, 1)
    assert result.bound_methods[key] == "full_target_face_direct_ftc"
    # The exact four-way improvement interaction has absolute value one.
    assert result.absolute_error_bounds[key] >= 1.0


def test_looser_full_target_face_certificate_does_not_replace_global_direct_bound():
    result = approximate_flis_from_loss_derivatives(
        [0.0] * 4,
        [[0.0] * 4 for _ in range(4)],
        third_derivative_bound=1.0,
        subsets=[(0, 1, 2, 3)],
        full_face_third_derivative_bounds={
            ((0, 1, 2, 3), (0, 1, 2)): 2.0,
        },
    )
    key = frozenset({0, 1, 2, 3})
    expected = math.ldexp(1.0, 1)
    assert result.absolute_error_bounds[key] <= math.nextafter(expected, math.inf)
    assert result.bound_methods[key] == "global_operator_norm_direct_ftc"


def test_rejects_invalid_full_target_face_third_derivative_certificates():
    base = ([0.0] * 4, [[0.0] * 4 for _ in range(4)])
    invalid = [
        ({((0, 1, 2), (0, 1, 2)): 0.1}, "at least four"),
        ({((0, 1, 2, 4), (0, 1, 2)): 0.1}, "out of range"),
        ({((0, 1, 2, 3), (0, 1, 1)): 0.1}, "three distinct"),
        ({((0, 1, 2, 3), (0, 1, 4)): 0.1}, "out of range"),
        ({((0, 1, 2, 3), (0, 1, 4)): 0.1}, "out of range"),
        ({((0, 1, 2, 3), (0, 1, 2)): -0.1}, "non-negative"),
        ({
            ((0, 1, 2, 3), (0, 1, 2)): 0.1,
            ((3, 2, 1, 0), (2, 1, 0)): 0.2,
        }, "duplicate normalized"),
    ]
    for certificates, message in invalid:
        with pytest.raises(ValueError, match=message):
            approximate_flis_from_loss_derivatives(
                *base,
                third_derivative_bound=1.0,
                subsets=[(0, 1, 2, 3)],
                full_face_third_derivative_bounds=certificates,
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
