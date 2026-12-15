"""End-to-end dtype behavior for RID v3 tensor operations."""
import math

import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.linalg import matmul as batched_matmul
from prototypes.rid_v3.ops import (
    add, divide, dot, exp, gather, matmul, mean, multiply, negate,
    permute, reshape, slice_tensor, sum,
)
from prototypes.rid_v3.serialization import deserialize_tensor, serialize_tensor
from prototypes.rid_v3.tensor import Tensor


def tensor(values, shape, dtype, **kwargs):
    return Tensor.from_flat(values, shape, dtype=dtype, **kwargs)


def test_binary_promotion_and_checked_integer_overflow():
    a = tensor([2, 3], (2,), DType.INT32)
    b = tensor([4, 5], (2,), DType.INT32)
    result = add(a, b)
    assert result.dtype is DType.INT32
    assert result.to_flat_list() == [6, 8]

    wide = tensor([1, 2], (2,), DType.INT64)
    assert add(a, wide).dtype is DType.INT64
    assert add(tensor([True, False], (2,), DType.BOOL),
               tensor([False, True], (2,), DType.BOOL)).dtype is DType.INT64
    assert divide(a, b).dtype is DType.FLOAT64

    maximum = tensor([(1 << 31) - 1], (1,), DType.INT32)
    one = tensor([1], (1,), DType.INT32)
    with pytest.raises(OverflowError):
        add(maximum, one)
    with pytest.raises(OverflowError):
        negate(tensor([-(1 << 31)], (1,), DType.INT32))


def test_float32_rounding_and_mixed_precision_promotion():
    a = tensor([1 / 3, 2.0], (2,), DType.FLOAT32)
    b = tensor([1 / 3, 2.0], (2,), DType.FLOAT32)
    result = add(a, b)
    assert result.dtype is DType.FLOAT32
    assert result.at(0) == tensor([2 / 3], (), DType.FLOAT32).item()
    integer = tensor([1, 2], (2,), DType.INT32)
    assert add(a, integer).dtype is DType.FLOAT64


def test_reductions_use_declared_accumulation_types_and_exact_integers():
    values = tensor([(1 << 53), 1, 1], (3,), DType.INT64)
    result = sum(values)
    assert result.dtype is DType.INT64
    assert result.item() == (1 << 53) + 2
    floats = tensor([0.1, 0.2], (2,), DType.FLOAT32)
    assert sum(floats).dtype is DType.FLOAT64
    assert mean(floats).dtype is DType.FLOAT64


def test_dot_and_matrix_products_use_accumulation_dtype():
    left = tensor([2, 3], (2,), DType.INT32)
    right = tensor([4, 5], (2,), DType.INT32)
    assert dot(left, right).dtype is DType.INT64
    assert dot(left, right).item() == 23
    a = tensor([1, 2, 3, 4], (2, 2), DType.INT32)
    b = tensor([5, 6, 7, 8], (2, 2), DType.INT32)
    for operation in (matmul, batched_matmul):
        result = operation(a, b)
        assert result.dtype is DType.INT64
        assert result.to_flat_list() == [19, 22, 43, 50]


def test_shape_and_index_transformations_preserve_dtype():
    source = tensor([1, 2, 3, 4, 5, 6], (2, 3), DType.INT32)
    outputs = [
        reshape(source, (3, 2)),
        permute(source, (1, 0)),
        slice_tensor(source, (slice(None), slice(1, None))),
        gather(source, [2, 0], axis=1),
    ]
    assert all(value.dtype is DType.INT32 for value in outputs)
    assert outputs[0].to_flat_list() == [1, 2, 3, 4, 5, 6]


def test_elementary_functions_preserve_float32_but_promote_discrete():
    floats = tensor([1.0, 2.0], (2,), DType.FLOAT32)
    assert exp(floats).dtype is DType.FLOAT32
    integers = tensor([1, 2], (2,), DType.INT32)
    assert exp(integers).dtype is DType.FLOAT64


def test_float32_autograd_uses_float64_gradient_storage():
    x = tensor([1.0, 2.0], (2,), DType.FLOAT32, requires_grad=True)
    y = add(x, x)
    assert y.dtype is DType.FLOAT32
    y.backward(tensor([1.0, 1.0], (2,), DType.FLOAT64))
    assert x.grad.dtype is DType.FLOAT64
    assert x.grad.to_flat_list() == [2.0, 2.0]


@pytest.mark.parametrize(
    "dtype,values",
    [
        (DType.BOOL, [True, False, True]),
        (DType.INT32, [-(1 << 31), 0, (1 << 31) - 1]),
        (DType.INT64, [-(1 << 63), 0, (1 << 63) - 1]),
        (DType.FLOAT32, [0.1, -0.0, math.inf]),
        (DType.FLOAT64, [0.1, -0.0, math.inf]),
    ],
)
def test_typed_serialization_round_trip(dtype, values):
    original = tensor(values, (3,), dtype)
    restored = deserialize_tensor(serialize_tensor(original))
    assert restored.dtype is dtype
    if dtype in (DType.FLOAT32, DType.FLOAT64):
        for expected, actual in zip(original.to_flat_list(), restored.to_flat_list(), strict=True):
            if math.isnan(expected):
                assert math.isnan(actual)
            else:
                assert actual == expected
                if expected == 0.0:
                    assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
    else:
        assert restored.to_flat_list() == values


def test_legacy_ridt_v1_float64_stream_remains_readable():
    import struct

    from prototypes.rid_v3.serialization import deserialize_tensor

    legacy = (
        struct.pack(">4sHHHHQ", b"RIDT", 1, 1, 1, 0, 8)
        + struct.pack(">Q", 1)
        + struct.pack("<d", 4.25)
    )
    restored = deserialize_tensor(legacy)
    assert restored.dtype is DType.FLOAT64
    assert restored.shape == (1,)
    assert restored.to_flat_list() == [4.25]
