"""Numerical boundary checks for division and reduction VJPs."""

import math

import pytest

from prototypes.rid_v3.ops import divide, mean, sum
from prototypes.rid_v3.tensor import Tensor


def test_division_denominator_vjp_avoids_intermediate_overflow_and_underflow():
    # In both coordinates the exact derivative is finite. The naive
    # -(upstream * numerator) / (denominator * denominator) loses it:
    # the first product overflows and the second underflows to zero.
    numerator_values = [1e308, 1e-308]
    denominator_values = [1e154, 1e-154]
    upstream_values = [1e308, 1e-308]

    numerator = Tensor.from_flat(
        numerator_values, (2,), requires_grad=True
    )
    denominator = Tensor.from_flat(
        denominator_values, (2,), requires_grad=True
    )
    output = divide(numerator, denominator)
    output.backward(Tensor.from_flat(upstream_values, (2,)))

    assert numerator.grad.to_flat_list() == pytest.approx(
        [1e154, 1e-154], rel=2e-15
    )
    actual = denominator.grad.to_flat_list()
    assert math.isfinite(actual[0])
    assert math.isfinite(actual[1])
    assert actual == pytest.approx([-1e308, -1e-308], rel=2e-14)


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_division_rejects_both_signed_zero_denominators(zero):
    numerator = Tensor.from_flat([1.0], (1,), requires_grad=True)
    denominator = Tensor.from_flat([zero], (1,), requires_grad=True)
    with pytest.raises(ZeroDivisionError, match="zero"):
        divide(numerator, denominator)
    assert numerator.grad is None
    assert denominator.grad is None


@pytest.mark.parametrize(
    ("reduction", "expected"),
    [
        (sum, [1e-308, 1e-308, -1e308, -1e308]),
        (mean, [5e-309, 5e-309, -5e307, -5e307]),
    ],
)
def test_reduction_vjp_preserves_extreme_upstream_cotangents(reduction, expected):
    variable = Tensor.from_flat(
        [1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True
    )
    output = reduction(variable, axis=1, keepdims=True)
    seed = Tensor.from_flat([1e-308, -1e308], output.shape)

    output.backward(seed)

    actual = variable.grad.to_flat_list()
    assert all(math.isfinite(value) for value in actual)
    assert actual == pytest.approx(expected, rel=3e-15, abs=0.0)


def test_global_mean_vjp_distributes_subnormal_cotangent_with_keepdims():
    variable = Tensor.from_flat(
        [1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True
    )
    output = mean(variable, keepdims=True)
    assert output.shape == (1, 1)

    output.backward(Tensor.from_flat([1e-308], (1, 1)))

    expected = [2.5e-309] * 4
    assert variable.grad.to_flat_list() == pytest.approx(
        expected, rel=3e-15, abs=0.0
    )


def test_sum_vjp_is_identity_on_cotangent_for_global_and_axis_reductions():
    values = [1.0, -2.0, 3.0, -4.0]
    global_input = Tensor.from_flat(values, (2, 2), requires_grad=True)
    global_sum = sum(global_input, keepdims=True)
    global_sum.backward(Tensor.from_flat([0.125], (1, 1)))
    assert global_input.grad.to_flat_list() == [0.125] * 4

    axis_input = Tensor.from_flat(values, (2, 2), requires_grad=True)
    axis_sum = sum(axis_input, axis=-1, keepdims=False)
    axis_sum.backward(Tensor.from_flat([0.25, -0.5], (2,)))
    assert axis_input.grad.to_flat_list() == [0.25, 0.25, -0.5, -0.5]


def test_forward_mean_documents_intermediate_float64_overflow():
    # The current reduction kernel accumulates the sum before dividing.
    # Therefore this mathematically finite mean overflows in the intermediate
    # sum. This is a known float64 stability limitation, not a VJP defect.
    values = Tensor.from_flat([1e308, 1e308], (2,))
    result = mean(values)
    assert math.isinf(result.to_flat_list()[0])
