"""Independent fixtures and edge tests for RID v3 reference operations."""
from builtins import sum as py_sum
from fractions import Fraction
import math
import random

import pytest

from prototypes.rid_v3.ops import add, divide, dot, exp, log, matmul, mean, multiply, negate, sqrt, subtract, sum
from prototypes.rid_v3.tensor import MAX_TENSOR_BYTES, Tensor


def test_elementwise_arithmetic_and_input_immutability():
    a = Tensor.from_flat([1.0, -2.0, 3.5], (3,))
    b = Tensor.from_flat([4.0, 5.0, -0.5], (3,))
    assert add(a, b).to_flat_list() == [5.0, 3.0, 3.0]
    assert subtract(a, b).to_flat_list() == [-3.0, -7.0, 4.0]
    assert multiply(a, b).to_flat_list() == [4.0, -10.0, -1.75]
    assert divide(a, b).to_flat_list() == [0.25, -0.4, -7.0]
    assert negate(a).to_flat_list() == [-1.0, 2.0, -3.5]
    assert a.to_flat_list() == [1.0, -2.0, 3.5]
    assert b.to_flat_list() == [4.0, 5.0, -0.5]


@pytest.mark.parametrize("operation", [add, subtract, multiply, divide])
def test_elementwise_shape_and_type_validation(operation):
    a = Tensor.from_flat([1.0, 2.0], (2,))
    b = Tensor.from_flat([1.0, 2.0], (1, 2))
    result = operation(a, b)
    assert result.shape == (1, 2)
    with pytest.raises(ValueError, match="not broadcast-compatible"):
        operation(a, Tensor.from_flat([1.0, 2.0, 3.0], (3,)))
    with pytest.raises(TypeError):
        operation(a, [1.0, 2.0])


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_division_rejects_both_signed_zeros(zero):
    with pytest.raises(ZeroDivisionError):
        divide(Tensor.from_flat([1.0], (1,)), Tensor.from_flat([zero], (1,)))


def test_reductions_scalar_empty_and_axis_contract():
    scalar = Tensor.from_flat([4.0], ())
    assert sum(scalar).item() == 4.0
    assert mean(scalar).item() == 4.0
    empty = Tensor.from_flat([], (0,))
    assert sum(empty).item() == 0.0
    with pytest.raises(ValueError, match="empty"):
        mean(empty)
    matrix = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    assert sum(matrix).item() == 21.0
    assert mean(matrix).item() == 3.5
    assert sum(matrix, axis=0).to_flat_list() == [5.0, 7.0, 9.0]
    assert sum(matrix, axis=1).to_flat_list() == [6.0, 15.0]
    assert mean(matrix, axis=-1).to_flat_list() == [2.0, 5.0]
    assert sum(matrix, axis=1, keepdims=True).shape == (2, 1)
    assert sum(matrix, axis=0, keepdims=True).shape == (1, 3)


def test_empty_axis_reductions_and_invalid_axes():
    empty_rows = Tensor.from_flat([], (0, 3))
    assert sum(empty_rows, axis=0).to_flat_list() == [0.0, 0.0, 0.0]
    assert sum(empty_rows, axis=1).to_flat_list() == []
    with pytest.raises(ValueError, match="empty reduction"):
        mean(empty_rows, axis=0)
    assert mean(empty_rows, axis=1).shape == (0,)
    matrix = Tensor.from_flat([1.0, 2.0], (1, 2))
    with pytest.raises(ValueError, match="out of range"):
        sum(matrix, axis=2)
    with pytest.raises(TypeError, match="axis"):
        sum(matrix, axis=True)


def test_dot_vector_semantics_and_empty_identity():
    a = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    b = Tensor.from_flat([4.0, 5.0, 6.0], (3,))
    assert dot(a, b).item() == 32.0
    assert dot(Tensor.from_flat([], (0,)), Tensor.from_flat([], (0,))).item() == 0.0
    with pytest.raises(ValueError, match="rank-one"):
        dot(Tensor.from_flat([1.0], (1, 1)), Tensor.from_flat([1.0], (1,)))
    with pytest.raises(ValueError, match="equal lengths"):
        dot(Tensor.from_flat([1.0], (1,)), Tensor.from_flat([1.0, 2.0], (2,)))


def test_matmul_hand_derived_fixtures_and_empty_inner_dimension():
    a = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    b = Tensor.from_flat([5, 6, 7, 8], (2, 2))
    assert matmul(a, b).to_flat_list() == [19.0, 22.0, 43.0, 50.0]
    assert matmul(Tensor.from_flat([], (2, 0)), Tensor.from_flat([], (0, 3))).to_flat_list() == [0.0] * 6


def test_deterministic_randomized_dot_matches_exact_fraction_reference():
    rng = random.Random(20261213)
    for length in range(1, 20):
        left = [rng.uniform(-2.0, 2.0) for _ in range(length)]
        right = [rng.uniform(-2.0, 2.0) for _ in range(length)]
        exact = py_sum((Fraction.from_float(x) * Fraction.from_float(y)
                        for x, y in zip(left, right, strict=True)), Fraction(0))
        actual = dot(Tensor.from_flat(left, (length,)), Tensor.from_flat(right, (length,))).item()
        assert math.isclose(actual, float(exact), rel_tol=2e-14, abs_tol=2e-14)


def test_deterministic_randomized_sum_matches_exact_fraction_reference():
    rng = random.Random(8675309)
    values = [rng.uniform(-10.0, 10.0) for _ in range(100)]
    exact = py_sum((Fraction.from_float(x) for x in values), Fraction(0))
    actual = sum(Tensor.from_flat(values, (len(values),))).item()
    assert math.isclose(actual, float(exact), rel_tol=2e-14, abs_tol=2e-14)


def test_accumulation_order_is_explicit_and_deterministic():
    assert sum(Tensor.from_flat([1e16, 1.0, -1e16], (3,))).item() == 0.0


def test_tensor_allocation_limit_is_checked_before_consuming_input():
    consumed = 0
    def source():
        nonlocal consumed
        while True:
            consumed += 1
            yield 1.0
    with pytest.raises(MemoryError, match="prototype limit"):
        Tensor.from_flat(source(), (MAX_TENSOR_BYTES // 8 + 1,))
    assert consumed == 0


def test_float64_non_finite_and_underflow_behavior():
    overflow = multiply(
        Tensor.from_flat([1e308], (1,)),
        Tensor.from_flat([1e308], (1,)),
    )
    assert math.isinf(overflow.at(0))
    underflow = multiply(
        Tensor.from_flat([5e-324], (1,)),
        Tensor.from_flat([0.5], (1,)),
    )
    assert underflow.at(0) == 0.0
    nan_result = add(
        Tensor.from_flat([math.nan], (1,)),
        Tensor.from_flat([1.0], (1,)),
    )
    assert math.isnan(nan_result.at(0))


def test_division_gradient_does_not_fail_on_squared_divisor_underflow():
    numerator = Tensor.from_flat([1.0], (1,), requires_grad=True)
    denominator = Tensor.from_flat([1e-200], (1,), requires_grad=True)
    divide(numerator, denominator).backward(Tensor.from_flat([1.0], (1,)))
    assert math.isinf(denominator.grad.at(0))



@pytest.mark.parametrize(
    ("shape", "axis", "expected_shape", "expected_sum", "expected_mean"),
    [
        ((0, 3), 0, (3,), [0.0, 0.0, 0.0], None),
        ((0, 3), 1, (0,), [], []),
        ((2, 0, 3), 1, (2, 3), [0.0] * 6, None),
        ((2, 0, 3), 0, (0, 3), [], []),
        ((2, 0, 3), 2, (2, 0), [], []),
    ],
)
def test_reductions_over_zero_sized_dimensions(
    shape, axis, expected_shape, expected_sum, expected_mean
):
    tensor = Tensor.from_flat([], shape)
    summed = sum(tensor, axis=axis)
    assert summed.shape == expected_shape
    assert summed.to_flat_list() == expected_sum
    if expected_mean is None:
        with pytest.raises(ValueError, match="empty reduction"):
            mean(tensor, axis=axis)
    else:
        averaged = mean(tensor, axis=axis)
        assert averaged.shape == expected_shape
        assert averaged.to_flat_list() == expected_mean


@pytest.mark.parametrize(
    ("shape", "axis", "expected_shape"),
    [
        ((0, 3), 0, (1, 3)),
        ((0, 3), 1, (0, 1)),
        ((2, 0, 3), 1, (2, 1, 3)),
        ((2, 0, 3), 0, (1, 0, 3)),
        ((2, 0, 3), 2, (2, 0, 1)),
    ],
)
def test_keepdims_shapes_for_empty_axis_reductions(shape, axis, expected_shape):
    tensor = Tensor.from_flat([], shape)
    assert sum(tensor, axis=axis, keepdims=True).shape == expected_shape
    if axis == 0 and shape == (0, 3) or axis == 1 and shape == (2, 0, 3):
        with pytest.raises(ValueError, match="empty reduction"):
            mean(tensor, axis=axis, keepdims=True)
    else:
        assert mean(tensor, axis=axis, keepdims=True).shape == expected_shape


def test_global_empty_reduction_contract():
    empty = Tensor.from_flat([], (2, 0, 3))
    assert sum(empty).shape == ()
    assert sum(empty).item() == 0.0
    assert sum(empty, keepdims=True).shape == (1, 1, 1)
    with pytest.raises(ValueError, match="empty"):
        mean(empty)
    with pytest.raises(ValueError, match="empty"):
        mean(empty, keepdims=True)


@pytest.mark.parametrize(
    ("left_shape", "right_shape", "expected_shape", "expected_values"),
    [
        ((0, 2), (2, 3), (0, 3), []),
        ((2, 0), (0, 3), (2, 3), [0.0] * 6),
        ((2, 3), (3, 0), (2, 0), []),
        ((0, 0), (0, 4), (0, 4), []),
    ],
)
def test_matmul_zero_dimension_boundaries(
    left_shape, right_shape, expected_shape, expected_values
):
    left = Tensor.from_flat([0.0] * math.prod(left_shape), left_shape)
    right = Tensor.from_flat([0.0] * math.prod(right_shape), right_shape)
    result = matmul(left, right)
    assert result.shape == expected_shape
    assert result.to_flat_list() == expected_values


@pytest.mark.parametrize(
    ("numerator_value", "denominator_value", "upstream_value"),
    [
        (1e-308, 1e-308, 1e-308),
        (1e308, 1e308, 1e308),
    ],
)
def test_division_denominator_gradient_avoids_intermediate_underflow_and_overflow(
    numerator_value, denominator_value, upstream_value
):
    numerator = Tensor.from_flat([numerator_value], (1,), requires_grad=True)
    denominator = Tensor.from_flat([denominator_value], (1,), requires_grad=True)
    upstream = Tensor.from_flat([upstream_value], (1,))

    output = divide(numerator, denominator)
    output.backward(upstream)

    assert output.at(0) == 1.0
    assert numerator.grad.at(0) == 1.0
    assert denominator.grad.at(0) == -1.0


@pytest.mark.parametrize(
    ("numerator_value", "denominator_value", "seed_value", "expected_num_grad", "den_grad_kind"),
    [
        (math.inf, 2.0, 1.0, 0.5, "negative_infinity"),
        (1.0, math.inf, 1.0, 0.0, "negative_zero"),
        (math.nan, 2.0, 1.0, 0.5, "nan"),
    ],
)
def test_division_vjp_preserves_non_finite_ieee_propagation(
    numerator_value,
    denominator_value,
    seed_value,
    expected_num_grad,
    den_grad_kind,
):
    numerator = Tensor.from_flat([numerator_value], (1,), requires_grad=True)
    denominator = Tensor.from_flat([denominator_value], (1,), requires_grad=True)
    output = divide(
        numerator, denominator
    )
    output.backward(Tensor.from_flat([seed_value], (1,)))

    assert numerator.grad.at(0) == expected_num_grad
    denominator_gradient = denominator.grad.at(0)
    if den_grad_kind == "negative_infinity":
        assert denominator_gradient == -math.inf
    elif den_grad_kind == "negative_zero":
        assert denominator_gradient == 0.0
        assert math.copysign(1.0, denominator_gradient) == -1.0
    else:
        assert math.isnan(denominator_gradient)

@pytest.mark.parametrize(
    ("upstream_value", "numerator_value", "denominator_value"),
    [
        (math.ulp(0.0), math.ulp(0.0), math.ulp(0.0)),
        (math.ulp(0.0), 2.0 * math.ulp(0.0), math.ulp(0.0)),
        (math.ulp(0.0), 1.0, 1.0),
        (1.0, 1.0, math.ulp(0.0)),
        (1e-308, 1e308, 1e308),
        (1e308, 1e-308, 1e-308),
        (1e308, 1e308, 1e308),
        (1e-308, 1e-308, 1e-308),
        (math.ulp(0.0), 1e308, 1e308),
    ],
)
def test_division_denominator_vjp_matches_exact_fraction_across_binary64_range(
    upstream_value, numerator_value, denominator_value
):
    exact = -(
        Fraction.from_float(upstream_value)
        * Fraction.from_float(numerator_value)
        / (Fraction.from_float(denominator_value) ** 2)
    )
    try:
        expected = float(exact)
    except OverflowError:
        expected = -math.inf if exact < 0 else math.inf

    numerator = Tensor.from_flat([numerator_value], (1,), requires_grad=True)
    denominator = Tensor.from_flat([denominator_value], (1,), requires_grad=True)
    upstream = Tensor.from_flat([upstream_value], (1,))
    divide(numerator, denominator).backward(upstream)
    actual = denominator.grad.at(0)

    if math.isinf(expected):
        assert actual == expected
    elif expected == 0.0:
        assert actual == 0.0
        assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
    else:
        assert math.isfinite(actual)
        tolerance = 2.0 * max(math.ulp(expected), math.ulp(actual))
        assert abs(actual - expected) <= tolerance


def test_division_denominator_vjp_matches_exact_reference_on_exponent_grid():
    from fractions import Fraction
    from prototypes.rid_v3.ops import _division_denominator_gradient

    exponents = (-1074, -1022, -500, -1, 0, 500, 1023)
    mantissas = (0.5, -0.75)
    values = []
    for exponent in exponents:
        for mantissa in mantissas:
            try:
                value = math.ldexp(mantissa, exponent)
            except OverflowError:
                continue
            if math.isfinite(value) and value != 0.0:
                values.append(value)

    assert any(abs(value) == math.ulp(0.0) for value in values)
    for upstream in values:
        for numerator in values:
            for denominator in values:
                exact = -(
                    Fraction.from_float(upstream)
                    * Fraction.from_float(numerator)
                    / (Fraction.from_float(denominator) ** 2)
                )
                try:
                    expected = float(exact)
                except OverflowError:
                    expected = -math.inf if exact < 0 else math.inf
                actual = _division_denominator_gradient(
                    upstream, numerator, denominator
                )
                if math.isinf(expected):
                    assert math.isinf(actual)
                    assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
                elif expected == 0.0:
                    assert abs(actual) <= math.ulp(0.0)
                else:
                    assert math.isfinite(actual)
                    assert abs(actual - expected) <= math.ulp(expected)



def test_exp_ieee754_overflow_underflow_and_subnormal_boundaries():
    overflow = exp(Tensor.from_flat([710.0], (1,)))
    underflow = exp(Tensor.from_flat([-746.0], (1,)))
    subnormal = exp(Tensor.from_flat([-744.0], (1,)))
    assert overflow.at(0) == math.inf
    assert underflow.at(0) == 0.0
    assert 0.0 < subnormal.at(0) < math.ldexp(1.0, -1022)


@pytest.mark.parametrize("value", [0.0, -0.0, -1.0, -math.inf])
def test_log_rejects_non_positive_and_negative_infinite_values(value):
    with pytest.raises(ValueError, match="zero or negative"):
        log(Tensor.from_flat([value], (1,)))


def test_log_accepts_smallest_positive_subnormal_and_positive_infinity():
    smallest = math.ulp(0.0)
    result = log(Tensor.from_flat([smallest, math.inf], (2,)))
    assert result.at(0) == pytest.approx(math.log(smallest))
    assert result.at(1) == math.inf


@pytest.mark.parametrize("value", [-math.ulp(0.0), -1.0, -math.inf])
def test_sqrt_rejects_negative_values(value):
    with pytest.raises(ValueError, match="negative"):
        sqrt(Tensor.from_flat([value], (1,)))


def test_sqrt_zero_and_positive_infinity_forward_contract():
    result = sqrt(Tensor.from_flat([0.0, math.inf], (2,)))
    assert result.at(0) == 0.0
    assert result.at(1) == math.inf


def test_exp_log_sqrt_reverse_derivatives_at_representable_boundaries():
    from prototypes.rid_v3.ops import exp, log, sqrt

    x = Tensor.from_flat([1.0], (1,), requires_grad=True)
    exp(x).backward(Tensor.from_flat([1.0], (1,)))
    assert x.grad.at(0) == math.e

    y = Tensor.from_flat([math.ulp(0.0)], (1,), requires_grad=True)
    log(y).backward(Tensor.from_flat([1.0], (1,)))
    assert y.grad.at(0) == math.inf

    z = Tensor.from_flat([math.ulp(0.0)], (1,), requires_grad=True)
    sqrt(z).backward(Tensor.from_flat([1.0], (1,)))
    assert z.grad.at(0) == 0.5 / math.sqrt(math.ulp(0.0))
