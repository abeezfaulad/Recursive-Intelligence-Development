"""Independent IEEE-754 and integer-boundary audit for the RID v3 tensor API.

These checks use public tensor operations and Python's scalar arithmetic as the
oracle. They qualify observable semantics, not correctly-rounded reductions.
"""
import math

import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.ops import add, divide, exp, matmul, multiply, sum
from prototypes.rid_v3.tensor import Tensor


def tensor(values, shape, dtype=DType.FLOAT64):
    return Tensor.from_flat(values, shape, dtype=dtype)


def test_nan_and_infinity_propagation_matches_python_scalar_semantics():
    left = tensor([math.nan, math.inf, -math.inf], (3,))
    right = tensor([1.0, -math.inf, math.inf], (3,))

    result = add(left, right).to_flat_list()

    assert math.isnan(result[0])
    assert math.isnan(result[1])
    assert math.isnan(result[2])


def test_multiplication_preserves_ieee_signed_zero():
    left = tensor([-0.0, 0.0], (2,))
    right = tensor([2.0, -2.0], (2,))

    result = multiply(left, right).to_flat_list()

    assert result == [0.0, -0.0]
    assert math.copysign(1.0, result[0]) == -1.0
    assert math.copysign(1.0, result[1]) == -1.0


def test_division_by_infinity_preserves_signed_zero():
    numerator = tensor([1.0, -1.0], (2,))
    denominator = tensor([math.inf, math.inf], (2,))

    result = divide(numerator, denominator).to_flat_list()

    assert result == [0.0, -0.0]
    assert math.copysign(1.0, result[0]) == 1.0
    assert math.copysign(1.0, result[1]) == -1.0


def test_exponential_of_negative_infinity_and_nan():
    result = exp(tensor([-math.inf, math.nan], (2,))).to_flat_list()

    assert result[0] == 0.0
    assert math.isnan(result[1])


def test_int64_elementwise_overflow_is_rejected_at_materialization():
    maximum = tensor([(1 << 63) - 1], (1,), DType.INT64)
    one = tensor([1], (1,), DType.INT64)

    with pytest.raises(OverflowError):
        add(maximum, one)


def test_int64_reduction_overflow_is_rejected_at_materialization():
    values = tensor([(1 << 63) - 1, 1], (2,), DType.INT64)

    with pytest.raises(OverflowError):
        sum(values)


def test_int64_matrix_contraction_overflow_is_rejected_at_materialization():
    maximum = (1 << 63) - 1
    left = tensor([maximum, 1], (1, 2), DType.INT64)
    right = tensor([1, 1], (2, 1), DType.INT64)

    with pytest.raises(OverflowError):
        matmul(left, right)


@pytest.mark.parametrize("dtype", [DType.FLOAT32, DType.FLOAT64])
def test_nan_and_infinity_survive_dtype_storage_round_trip(dtype):
    values = [math.nan, math.inf, -math.inf, -0.0]
    restored = Tensor.from_flat(values, (4,), dtype=dtype).to_flat_list()

    assert math.isnan(restored[0])
    assert restored[1] == math.inf
    assert restored[2] == -math.inf
    assert restored[3] == 0.0
    assert math.copysign(1.0, restored[3]) == -1.0

def test_independent_audit_uses_the_same_objects_as_public_tensor_facade():
    from prototypes.rid_v3 import (
        DType as PublicDType,
        Tensor as PublicTensor,
        add as public_add,
        batched_matmul as public_batched_matmul,
    )

    from prototypes.rid_v3.linalg import matmul as module_batched_matmul
    from prototypes.rid_v3.ops import add as module_add
    from prototypes.rid_v3.tensor import Tensor as ModuleTensor

    assert PublicDType is DType
    assert PublicTensor is Tensor is ModuleTensor
    assert public_add is add is module_add
    assert public_batched_matmul is module_batched_matmul
