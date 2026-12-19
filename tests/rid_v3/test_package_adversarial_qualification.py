"""Adversarial numerical, autodiff, lifetime, concurrency and RIDT tests.

This module is also namespace-rewritten and executed against the installed
rid_v3 wheel by the isolated package qualification workflow.
"""
from __future__ import annotations

import gc
import math
import struct
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from prototypes.rid_v3 import (
    DType, Tensor, TensorEngine, add, subtract, multiply, divide, negate,
    exp, log, sqrt, sum as tensor_sum, mean, dot, matmul, batched_matmul,
    jvp, serialize_tensor, deserialize_tensor, SerializationError,
    UnsupportedFormatError,
)
from prototypes.rid_v3.ops import permute_view, slice_view


def _inner(left, right):
    return math.fsum(a * b for a, b in zip(left.to_flat_list(), right.to_flat_list(), strict=True))


@pytest.mark.parametrize("operation", [
    "add", "subtract", "multiply", "divide", "negate", "exp", "log", "sqrt",
    "sum", "mean", "dot", "matmul", "batched_matmul",
])
def test_jvp_vjp_adjoint_identity_for_supported_differentiable_operations(operation):
    engine = TensorEngine(1 << 20)
    if operation in {"negate", "exp", "log", "sqrt", "sum", "mean"}:
        x = engine.tensor([0.8, 1.2, 1.7, 2.1], (2, 2), requires_grad=True)
        dx = engine.tensor([0.2, -0.1, 0.3, -0.25], (2, 2))
        if operation == "negate":
            output = negate(x)
        elif operation == "exp":
            output = exp(x)
        elif operation == "log":
            output = log(x)
        elif operation == "sqrt":
            output = sqrt(x)
        elif operation == "sum":
            output = tensor_sum(x)
        else:
            output = mean(x)
        primals, tangents = (x,), (dx,)
    elif operation == "dot":
        x = engine.tensor([0.8, -1.2, 1.7], (3,), requires_grad=True)
        y = engine.tensor([1.1, 0.4, -0.6], (3,), requires_grad=True)
        dx = engine.tensor([0.2, 0.3, -0.1], (3,))
        dy = engine.tensor([-0.2, 0.1, 0.4], (3,))
        output = dot(x, y)
        primals, tangents = (x, y), (dx, dy)
    else:
        x = engine.tensor([0.8, -1.2, 1.7, 0.4], (2, 2), requires_grad=True)
        y = engine.tensor([1.1, 0.4, -0.6, 1.3], (2, 2), requires_grad=True)
        dx = engine.tensor([0.2, 0.3, -0.1, 0.15], (2, 2))
        dy = engine.tensor([-0.2, 0.1, 0.4, -0.3], (2, 2))
        fn = {"add": add, "subtract": subtract, "multiply": multiply,
              "divide": divide, "matmul": matmul,
              "batched_matmul": batched_matmul}[operation]
        output = fn(x, y)
        primals, tangents = (x, y), (dx, dy)

    tangent_output = jvp(output, primals, tangents)
    cotangent = engine.tensor(
        [0.37] * output.numel, output.shape, dtype=DType.FLOAT64
    )
    lhs = _inner(tangent_output, cotangent)
    output.backward(cotangent)
    rhs = math.fsum(_inner(parent.grad, tangent)
                    for parent, tangent in zip(primals, tangents, strict=True))
    assert lhs == pytest.approx(rhs, rel=5e-12, abs=5e-12)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (DType.BOOL, DType.BOOL, DType.INT64),
        (DType.INT32, DType.INT32, DType.INT32),
        (DType.INT32, DType.INT64, DType.INT64),
        (DType.INT32, DType.FLOAT32, DType.FLOAT64),
        (DType.BOOL, DType.FLOAT32, DType.FLOAT32),
        (DType.FLOAT32, DType.FLOAT64, DType.FLOAT64),
    ],
)
def test_dtype_promotion_matrix(left, right, expected):
    a = Tensor.from_flat([True if left is DType.BOOL else 2], (1,), dtype=left)
    b = Tensor.from_flat([False if right is DType.BOOL else 3], (1,), dtype=right)
    assert add(a, b).dtype is expected


@pytest.mark.parametrize("dtype,value", [
    (DType.INT32, 1 << 31),
    (DType.INT32, -(1 << 31) - 1),
    (DType.INT64, 1 << 63),
    (DType.INT64, -(1 << 63) - 1),
])
def test_integer_storage_rejects_values_outside_exact_dtype_range(dtype, value):
    with pytest.raises(OverflowError):
        Tensor.from_flat([value], (1,), dtype=dtype)


def test_float32_rounding_and_float64_subnormal_and_signed_zero():
    f32 = Tensor.from_flat([1.0 + 2.0**-24], (1,), dtype=DType.FLOAT32)
    f64 = Tensor.from_flat([5e-324, -0.0], (2,), dtype=DType.FLOAT64)
    assert f32.to_flat_list() == [1.0]
    assert f64.to_flat_list()[0] > 0.0
    assert math.copysign(1.0, f64.to_flat_list()[1]) == -1.0


def test_float32_overflow_is_ieee_infinity_not_integer_wraparound():
    value = Tensor.from_flat([3.4e38], (1,), dtype=DType.FLOAT32)
    result = multiply(value, Tensor.from_flat([2.0], (1,), dtype=DType.FLOAT32))
    assert math.isinf(result.to_flat_list()[0])


def test_division_zero_and_domain_errors_are_explicit():
    one = Tensor.from_flat([1.0], (1,))
    zero = Tensor.from_flat([0.0], (1,))
    with pytest.raises(ZeroDivisionError):
        divide(one, zero)
    with pytest.raises(ValueError):
        log(zero)
    with pytest.raises(ValueError):
        sqrt(Tensor.from_flat([-1.0], (1,)))


def test_concurrent_retained_backward_is_serialized_and_accumulates():
    engine = TensorEngine(1 << 20)
    x = engine.tensor([1.5, -2.0, 0.25], (3,), requires_grad=True)
    loss = tensor_sum(multiply(x, x))
    workers = 8
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda _: loss.backward(retain_graph=True), range(workers)))
    assert x.grad.to_flat_list() == pytest.approx(
        [workers * 3.0, workers * -4.0, workers * 0.5]
    )
    loss.backward(retain_graph=False)
    assert x.grad.to_flat_list() == pytest.approx(
        [(workers + 1) * 3.0, (workers + 1) * -4.0, (workers + 1) * 0.5]
    )
    snapshot = engine.memory_snapshot()
    assert snapshot["pending"] == snapshot["temporary"] == 0


def test_view_chain_retains_owner_until_last_view_is_released():
    engine = TensorEngine(4096)
    owner = engine.tensor(range(12), (3, 4), dtype=DType.INT32)
    owner_ref = weakref.ref(owner)
    view = slice_view(permute_view(owner, (1, 0)), (slice(None, None, -1), slice(1, 3)))
    assert view.to_flat_list() == [7, 11, 6, 10, 5, 9, 4, 8]
    assert engine.memory_snapshot()["persistent"] == 48
    del owner
    gc.collect()
    assert owner_ref() is None
    assert engine.memory_snapshot()["persistent"] == 48
    del view
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_repeated_graph_release_returns_temporary_and_pending_bytes_to_zero():
    engine = TensorEngine(1 << 20)
    x = engine.tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)
    for _ in range(40):
        loss = tensor_sum(multiply(x, x))
        loss.backward()
        del loss
        x.zero_grad()
        snapshot = engine.memory_snapshot()
        assert snapshot["pending"] == 0
        assert snapshot["temporary"] == 0


def test_ridt_rejects_truncated_header_dimensions_and_payload():
    encoded = serialize_tensor(Tensor.from_flat([1.0, 2.0], (2,)))
    for malformed in (encoded[:5], encoded[:24], encoded[:-1]):
        with pytest.raises(SerializationError):
            deserialize_tensor(malformed)


def test_ridt_rejects_reserved_flags_and_unknown_version():
    valid = serialize_tensor(Tensor.from_flat([1.0], (1,)))
    bad_flags = bytearray(valid)
    struct.pack_into(">H", bad_flags, 10, 1)
    with pytest.raises(SerializationError, match="flags"):
        deserialize_tensor(bad_flags)
    bad_version = bytearray(valid)
    struct.pack_into(">H", bad_version, 4, 99)
    with pytest.raises(UnsupportedFormatError):
        deserialize_tensor(bad_version)


def test_ridt_rejects_payload_length_mismatch_without_allocating_tensor():
    valid = serialize_tensor(Tensor.from_flat([1.0], (1,)))
    bad = bytearray(valid)
    struct.pack_into(">Q", bad, 12, 0)
    with pytest.raises(SerializationError, match="payload length"):
        deserialize_tensor(bad)


def test_ridt_legacy_v1_and_current_v2_round_trip_compatibility():
    legacy_header = struct.Struct(">4sHHHHQ")
    payload = struct.pack("<dd", 1.25, -3.5)
    legacy = legacy_header.pack(b"RIDT", 1, 1, 1, 0, len(payload))
    legacy += struct.pack(">Q", 2) + payload
    restored_legacy = deserialize_tensor(legacy)
    assert restored_legacy.dtype is DType.FLOAT64
    assert restored_legacy.to_flat_list() == [1.25, -3.5]

    current = serialize_tensor(Tensor.from_flat([True, False], (2,), dtype=DType.BOOL))
    assert deserialize_tensor(current).to_flat_list() == [True, False]
