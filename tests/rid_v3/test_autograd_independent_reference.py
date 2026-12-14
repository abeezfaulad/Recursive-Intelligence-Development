"""Independent scalar-loop references for RID v3 matrix multiplication VJPs."""

import random

import pytest

from prototypes.rid_v3.ops import matmul
from prototypes.rid_v3.tensor import Tensor


@pytest.mark.parametrize(
    ("rows", "inner", "columns", "seed"),
    [
        (1, 3, 2, [0.25, -0.75]),
        (3, 1, 4, [0.5, -1.0, 0.25, 2.0, -0.5, 0.75, 1.5, -2.0, 0.125, 0.25, -0.25, 0.5]),
        (2, 3, 4, [0.2, -0.4, 0.6, -0.8, 1.0, -1.2, 1.4, -1.6]),
        (4, 2, 1, [0.3, -0.7, 1.1, -1.5]),
    ],
)
def test_rectangular_matmul_forward_and_vjp_match_scalar_loop_reference(
    rows, inner, columns, seed
):
    generator = random.Random(20261213 + rows * 100 + inner * 10 + columns)
    left_values = [generator.uniform(-2.0, 2.0) for _ in range(rows * inner)]
    right_values = [generator.uniform(-2.0, 2.0) for _ in range(inner * columns)]

    left = Tensor.from_flat(left_values, (rows, inner), requires_grad=True)
    right = Tensor.from_flat(right_values, (inner, columns), requires_grad=True)
    output = matmul(left, right)
    output.backward(Tensor.from_flat(seed, (rows, columns)))

    # Deliberately independent triple-loop reference; it does not call RID ops.
    expected_output = []
    for row in range(rows):
        for column in range(columns):
            value = 0.0
            for k in range(inner):
                value += left_values[row * inner + k] * right_values[k * columns + column]
            expected_output.append(value)

    expected_left_grad = [0.0] * (rows * inner)
    for row in range(rows):
        for k in range(inner):
            value = 0.0
            for column in range(columns):
                value += seed[row * columns + column] * right_values[k * columns + column]
            expected_left_grad[row * inner + k] = value

    expected_right_grad = [0.0] * (inner * columns)
    for k in range(inner):
        for column in range(columns):
            value = 0.0
            for row in range(rows):
                value += left_values[row * inner + k] * seed[row * columns + column]
            expected_right_grad[k * columns + column] = value

    assert output.to_flat_list() == pytest.approx(expected_output, rel=1e-13, abs=1e-13)
    assert left.grad.to_flat_list() == pytest.approx(
        expected_left_grad, rel=1e-13, abs=1e-13
    )
    assert right.grad.to_flat_list() == pytest.approx(
        expected_right_grad, rel=1e-13, abs=1e-13
    )
