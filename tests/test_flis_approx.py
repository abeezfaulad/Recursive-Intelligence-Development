import math

import pytest

from rid.core import approximate_flis_from_loss_derivatives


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
        (2.0 + 2.0 * (2.0 ** 1.5)) / 6.0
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
