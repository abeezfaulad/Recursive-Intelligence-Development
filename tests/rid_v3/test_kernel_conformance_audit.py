"""Independent conformance checks for the RID v3 CPU kernel boundary.

These tests exercise the backend contract directly rather than relying only on
public operation results. They intentionally add no production implementation.
"""
import math
import random

import pytest

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import ReferenceCPUBackend
from prototypes.rid_v3.tensor import Tensor, TensorEngine


@pytest.fixture
def backend():
    return ReferenceCPUBackend()


def tensor(values, shape, dtype=DType.FLOAT64, engine=None):
    return Tensor.from_flat(values, shape, dtype=dtype, engine=engine)


@pytest.mark.parametrize(
    "dtype,values",
    [
        (DType.BOOL, [True, False, True]),
        (DType.INT32, [-3, 0, 7]),
        (DType.INT64, [-(1 << 40), 0, (1 << 40)]),
        (DType.FLOAT32, [-0.25, 0.0, 1.5]),
        (DType.FLOAT64, [-0.25, 0.0, 1.5]),
    ],
)
def test_unary_and_binary_preserve_logical_order_for_every_dtype(
    backend, dtype, values
):
    left = tensor(values, (3,), dtype)
    right = tensor(values, (3,), dtype)
    actual_add = list(backend.binary(left, right, lambda a, b: a + b))
    actual_negate = list(backend.unary(left, lambda value: -int(value) if isinstance(value, bool) else -value))
    expected = [a + b for a, b in zip(values, values)]
    assert actual_add == expected
    assert actual_negate == [-int(value) if isinstance(value, bool) else -value for value in values]


def test_contiguous_nonzero_storage_offsets_are_respected(backend):
    base = tensor([90.0, 1.0, 2.0, 3.0, 80.0], (5,))
    view = Tensor._from_view(base, (3,), (1,), 1)
    assert list(backend.unary(view, lambda x: x * 2)) == [2.0, 4.0, 6.0]


@pytest.mark.parametrize(
    "shape,strides,offset,expected",
    [
        ((3,), (-1,), 2, [3.0, 2.0, 1.0]),
        ((2, 2), (1, 2), 0, [1.0, 3.0, 2.0, 4.0]),
        ((2, 2), (0, 1), 0, [1.0, 2.0, 1.0, 2.0]),
    ],
)
def test_strided_unary_and_binary_reads_are_logical(
    backend, shape, strides, offset, expected
):
    base = tensor([1.0, 2.0, 3.0, 4.0], (4,))
    view = Tensor._from_view(base, shape, strides, offset)
    assert list(backend.unary(view, lambda x: x + 10.0)) == [
        value + 10.0 for value in expected
    ]
    assert list(backend.binary(view, view, lambda a, b: a - b)) == [0.0] * len(expected)


def test_kernel_rejects_shape_and_engine_mismatches(backend):
    a = tensor([1.0, 2.0], (2,))
    b = tensor([1.0], (1,))
    with pytest.raises(ValueError, match="equal logical shapes"):
        list(backend.binary(a, b, lambda x, y: x + y))

    first_engine, second_engine = TensorEngine(128), TensorEngine(128)
    first = first_engine.tensor([1.0], (1,))
    second = second_engine.tensor([2.0], (1,))
    with pytest.raises(ValueError, match="share a TensorEngine"):
        list(backend.binary(first, second, lambda x, y: x + y))

    # Tensor currently exposes only CPU storage, so a non-CPU Tensor cannot be
    # constructed through the supported API. Exercise the backend's operand
    # type guard instead of asserting an unreachable device-mismatch case.
    with pytest.raises(TypeError, match="must be a Tensor"):
        backend.unary(object(), lambda x: x)


def test_reduction_respects_group_order_empty_groups_and_integer_values(backend):
    values = tensor([1, 2, 3, 4, 5], (5,), DType.INT32)
    groups = (range(0, 3), range(3, 3), range(3, 5))
    assert list(backend.reduce_sum(values, groups)) == [6, 0, 9]

    flags = tensor([True, False, True], (3,), DType.BOOL)
    assert list(backend.reduce_sum(flags, (range(0, 3),))) == [2]


def test_reduction_validates_noncontiguous_indices(backend):
    values = tensor([2.0, 4.0, 8.0], (3,))
    assert list(backend.reduce_sum(values, ([2, 0], []))) == [10.0, 0.0]
    with pytest.raises(IndexError):
        list(backend.reduce_sum(values, ([3],)))
    # The current reduction contract rejects bool indices through its
    # out-of-range guard (bool is deliberately not accepted as an integer).
    with pytest.raises(IndexError):
        list(backend.reduce_sum(values, ([True],)))


@pytest.mark.parametrize(
    "dtype,left,right,expected",
    [
        (DType.BOOL, [True, False, True], [True, True, False], 1),
        (DType.INT32, [2, -3, 4], [5, 6, -2], -16),
        (DType.INT64, [2**40, 2, -3], [2, 7, 4], 2**41 + 2),
        (DType.FLOAT32, [0.5, -1.25, 2.0], [2.0, 4.0, -0.5], -5.0),
        (DType.FLOAT64, [0.5, -1.25, 2.0], [2.0, 4.0, -0.5], -5.0),
    ],
)
def test_dot_matches_left_to_right_scalar_reference(
    backend, dtype, left, right, expected
):
    a, b = tensor(left, (3,), dtype), tensor(right, (3,), dtype)
    assert backend.dot(a, b) == pytest.approx(expected)


def test_dot_empty_vectors_and_shape_validation(backend):
    empty = tensor([], (0,))
    assert backend.dot(empty, empty) == 0.0
    with pytest.raises(ValueError, match="equal-length rank-one"):
        backend.dot(tensor([1.0], (1,)), tensor([1.0, 2.0], (2,)))


def test_dot_rejects_contiguous_operands_from_different_engines(backend):
    first_engine, second_engine = TensorEngine(128), TensorEngine(128)
    first = first_engine.tensor([1.0, 2.0], (2,))
    second = second_engine.tensor([3.0, 4.0], (2,))
    with pytest.raises(ValueError, match="share a TensorEngine"):
        backend.dot(first, second)


@pytest.mark.parametrize(
    "dtype",
    [DType.BOOL, DType.INT32, DType.INT64, DType.FLOAT32, DType.FLOAT64],
)
def test_matmul_all_dtypes_matches_independent_reference(backend, dtype):
    left_values = [True, False, True, False] if dtype is DType.BOOL else [1, -2, 3, 4]
    right_values = [False, True, True, True] if dtype is DType.BOOL else [2, 1, -1, 3]
    left = tensor(left_values, (2, 2), dtype)
    right = tensor(right_values, (2, 2), dtype)
    actual = list(backend.matmul(left, right, 2, 2, 2))
    expected = [
        sum(left_values[row * 2 + k] * right_values[k * 2 + col] for k in range(2))
        for row in range(2) for col in range(2)
    ]
    assert actual == expected


def test_matmul_honors_transposed_and_negative_stride_views(backend):
    base_left = tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    base_right = tensor([5.0, 6.0, 7.0, 8.0], (2, 2))
    transposed = Tensor._from_view(base_left, (2, 2), (1, 2), 0)
    reversed_rows = Tensor._from_view(base_right, (2, 2), (-2, 1), 2)
    assert list(backend.matmul(transposed, base_right, 2, 2, 2)) == [26.0, 30.0, 38.0, 44.0]
    expected = [
        sum(reversed_rows._read_flat(row * 2 + k) * base_left._read_flat(k * 2 + col)
            for k in range(2))
        for row in range(2) for col in range(2)
    ]
    assert list(backend.matmul(reversed_rows, base_left, 2, 2, 2)) == expected


def test_matmul_zero_inner_dimension_emits_exact_zero_count(backend):
    left = tensor([], (3, 0))
    right = tensor([], (0, 2))
    assert list(backend.matmul(left, right, 3, 0, 2)) == [0.0] * 6


def test_seeded_randomized_dot_and_matmul_reference(backend):
    rng = random.Random(20261215)
    for _ in range(60):
        rows, inner, columns = (rng.randint(1, 4) for _ in range(3))
        left = [rng.uniform(-3.0, 3.0) for _ in range(rows * inner)]
        right = [rng.uniform(-3.0, 3.0) for _ in range(inner * columns)]
        actual = list(backend.matmul(
            tensor(left, (rows, inner)), tensor(right, (inner, columns)),
            rows, inner, columns,
        ))
        expected = [
            math.fsum(left[row * inner + k] * right[k * columns + col]
                      for k in range(inner))
            for row in range(rows) for col in range(columns)
        ]
        assert actual == pytest.approx(expected, rel=2e-13, abs=2e-13)
