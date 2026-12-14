"""Exact-reference checks for rectangular matrix multiplication and VJPs."""

from builtins import sum as py_sum
from fractions import Fraction
import random

import pytest

from prototypes.rid_v3.ops import matmul
from prototypes.rid_v3.tensor import Tensor


@pytest.mark.parametrize(
    ("rows", "inner", "columns"),
    [
        (2, 3, 4),
        (1, 4, 2),
        (3, 1, 5),
    ],
)
def test_rectangular_matmul_forward_and_vjp_match_exact_fraction_reference(
    rows, inner, columns
):
    rng = random.Random(20261214 + rows * 100 + inner * 10 + columns)
    left_values = [
        rng.randrange(-16, 17) / 8.0 for _ in range(rows * inner)
    ]
    right_values = [
        rng.randrange(-16, 17) / 8.0 for _ in range(inner * columns)
    ]
    upstream_values = [
        rng.randrange(-16, 17) / 4.0 for _ in range(rows * columns)
    ]

    left = Tensor.from_flat(
        left_values, (rows, inner), requires_grad=True
    )
    right = Tensor.from_flat(
        right_values, (inner, columns), requires_grad=True
    )
    output = matmul(left, right)

    expected_output = []
    for row in range(rows):
        for column in range(columns):
            exact = py_sum(
                (
                    Fraction.from_float(left_values[row * inner + index])
                    * Fraction.from_float(right_values[index * columns + column])
                    for index in range(inner)
                ),
                Fraction(0),
            )
            expected_output.append(float(exact))

    assert output.shape == (rows, columns)
    assert output.to_flat_list() == expected_output

    upstream = Tensor.from_flat(upstream_values, (rows, columns))
    output.backward(upstream)

    expected_left_gradient = []
    for row in range(rows):
        for index in range(inner):
            exact = py_sum(
                (
                    Fraction.from_float(upstream_values[row * columns + column])
                    * Fraction.from_float(right_values[index * columns + column])
                    for column in range(columns)
                ),
                Fraction(0),
            )
            expected_left_gradient.append(float(exact))

    expected_right_gradient = []
    for index in range(inner):
        for column in range(columns):
            exact = py_sum(
                (
                    Fraction.from_float(left_values[row * inner + index])
                    * Fraction.from_float(upstream_values[row * columns + column])
                    for row in range(rows)
                ),
                Fraction(0),
            )
            expected_right_gradient.append(float(exact))

    assert left.grad.to_flat_list() == expected_left_gradient
    assert right.grad.to_flat_list() == expected_right_gradient
