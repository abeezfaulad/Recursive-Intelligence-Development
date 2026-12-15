"""Independent mixed-dtype, accumulation, and gradient qualification.

These tests exercise the public tensor operations and compare derivative paths
against closed-form expectations. They intentionally modify no production code.
"""
import struct

import pytest

from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.ops import add, multiply, sum
from prototypes.rid_v3.tensor import Tensor


@pytest.mark.parametrize(
    ("left_dtype", "right_dtype", "expected_dtype"),
    [
        (DType.FLOAT32, DType.BOOL, DType.FLOAT32),
        (DType.FLOAT32, DType.INT32, DType.FLOAT64),
        (DType.FLOAT32, DType.INT64, DType.FLOAT64),
        (DType.INT32, DType.INT64, DType.INT64),
        (DType.BOOL, DType.BOOL, DType.INT64),
        (DType.FLOAT64, DType.FLOAT32, DType.FLOAT64),
    ],
)
def test_binary_addition_uses_documented_dtype_promotion(
    left_dtype, right_dtype, expected_dtype
):
    left_value = True if left_dtype is DType.BOOL else 2
    right_value = False if right_dtype is DType.BOOL else 3
    left = Tensor.from_flat([left_value], (1,), dtype=left_dtype)
    right = Tensor.from_flat([right_value], (1,), dtype=right_dtype)

    result = add(left, right)

    assert result.dtype is expected_dtype


def test_float32_binary_result_is_rounded_to_binary32():
    left = Tensor.from_flat([0.1], (1,), dtype=DType.FLOAT32)
    right = Tensor.from_flat([0.2], (1,), dtype=DType.FLOAT32)

    result = add(left, right)

    expected = struct.unpack("=f", struct.pack("=f", left.to_flat_list()[0] + right.to_flat_list()[0]))[0]
    assert result.dtype is DType.FLOAT32
    assert result.to_flat_list()[0] == expected


def test_float32_reduction_accumulates_in_float64():
    values = Tensor.from_flat(
        [100_000_000.0, 1.0, -100_000_000.0],
        (3,),
        dtype=DType.FLOAT32,
    )

    result = sum(values)

    assert result.dtype is DType.FLOAT64
    assert result.item() == 1.0


def test_mixed_dtype_reverse_gradient_is_float64_and_matches_closed_form():
    variable = Tensor.from_flat(
        [1.25, -2.5], (2,), requires_grad=True, dtype=DType.FLOAT32
    )
    integer_bias = Tensor.from_flat([3, 7], (2,), dtype=DType.INT32)

    loss = sum(add(variable, integer_bias))
    loss.backward()

    assert loss.dtype is DType.FLOAT64
    assert variable.grad.dtype is DType.FLOAT64
    assert variable.grad.to_flat_list() == [1.0, 1.0]


def test_float32_forward_and_reverse_gradients_match_closed_form():
    variable = Tensor.from_flat(
        [1.5, -2.0], (2,), requires_grad=True, dtype=DType.FLOAT32
    )
    constant = Tensor.from_flat([3.0, 4.0], (2,), dtype=DType.FLOAT32)
    tangent = Tensor.from_flat([2.0, -1.0], (2,))

    output = sum(multiply(variable, constant))
    forward = jvp(output, (variable,), (tangent,))

    assert forward.dtype is DType.FLOAT64
    assert forward.item() == 2.0

    output.backward()
    assert variable.grad.dtype is DType.FLOAT64
    assert variable.grad.to_flat_list() == [3.0, 4.0]


def test_reverse_gradient_through_negative_stride_float32_view():
    base = Tensor.from_flat(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        (2, 3),
        requires_grad=True,
        dtype=DType.FLOAT32,
    )
    reversed_columns = base[:, ::-1]

    assert reversed_columns.strides == (3, -1)
    assert reversed_columns.to_flat_list() == [3.0, 2.0, 1.0, 6.0, 5.0, 4.0]

    sum(multiply(reversed_columns, reversed_columns)).backward()

    assert base.grad.dtype is DType.FLOAT64
    assert base.grad.to_flat_list() == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
