"""Independent edge-case conformance tests for the RID v3 batched matmul fast path.

These tests intentionally use only RID-owned tensor/autograd APIs and Python
scalar arithmetic as the reference. They do not modify production code.
"""
import itertools
import math

import pytest

from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.linalg import matmul
from prototypes.rid_v3.tensor import Tensor, TensorEngine


def tensor(values, shape, *, grad=False, engine=None):
    return Tensor.from_flat(values, shape, requires_grad=grad, engine=engine)


def scalar_reference(a_values, a_shape, b_values, b_shape):
    """Small independent rank-promoted, right-aligned matmul oracle."""
    left_vector = len(a_shape) == 1
    right_vector = len(b_shape) == 1
    ls = (1, a_shape[0]) if left_vector else a_shape
    rs = (b_shape[0], 1) if right_vector else b_shape
    rank = max(len(ls[:-2]), len(rs[:-2]))
    lb = (1,) * (rank - len(ls[:-2])) + ls[:-2]
    rb = (1,) * (rank - len(rs[:-2])) + rs[:-2]
    batch = tuple(max(x, y) for x, y in zip(lb, rb))
    m, k, n = ls[-2], ls[-1], rs[-1]
    out_shape = batch + (() if left_vector else (m,)) + (() if right_vector else (n,))

    def flat(coords, shape):
        value = 0
        for c, size in zip(coords, shape):
            value = value * size + c
        return value

    values = []
    for bc in itertools.product(*(range(s) for s in batch)):
        lbc = tuple(0 if s == 1 else c for c, s in zip(bc, lb))
        rbc = tuple(0 if s == 1 else c for c, s in zip(bc, rb))
        lbc = lbc[rank - len(ls[:-2]):]
        rbc = rbc[rank - len(rs[:-2]):]
        for row in range(1 if left_vector else m):
            for col in range(1 if right_vector else n):
                total = 0.0
                for q in range(k):
                    lc = (q,) if left_vector else lbc + (row, q)
                    rc = (q,) if right_vector else rbc + (q, col)
                    total += a_values[flat(lc, a_shape)] * b_values[flat(rc, b_shape)]
                values.append(total)
    return out_shape, values


def test_contiguous_fast_path_matches_independent_oracle_for_multi_axis_broadcast():
    a_shape = (2, 1, 2, 2, 3)
    b_shape = (1, 3, 1, 3, 2)
    av = [((i * 7) % 13 - 6) / 5 for i in range(math.prod(a_shape))]
    bv = [((i * 5) % 11 - 5) / 4 for i in range(math.prod(b_shape))]
    expected_shape, expected = scalar_reference(av, a_shape, bv, b_shape)
    actual = matmul(tensor(av, a_shape), tensor(bv, b_shape))
    assert actual.shape == expected_shape == (2, 3, 2, 2, 2)
    assert actual.to_flat_list() == pytest.approx(expected, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize(
    ("a_shape", "b_shape", "expected_shape", "expected_values"),
    [
        ((2, 0, 3), (1, 3, 4), (2, 0, 4), []),
        ((2, 3, 0), (1, 0, 4), (2, 3, 4), [0.0] * 24),
        ((0, 3), (3, 4), (0, 4), []),
        ((3, 4), (4, 0), (3, 0), []),
        ((0,), (0,), (), [0.0]),
    ],
)
def test_zero_sized_core_and_batch_dimensions(a_shape, b_shape, expected_shape, expected_values):
    a_values = [float(i + 1) for i in range(math.prod(a_shape))]
    b_values = [float(i + 1) for i in range(math.prod(b_shape))]
    a = tensor(a_values, a_shape)
    b = tensor(b_values, b_shape)
    result = matmul(a, b)
    assert result.shape == expected_shape
    assert result.to_flat_list() == expected_values


def test_vector_batched_matrix_and_batched_matrix_vector_against_oracle():
    cases = [
        ([1.0, -2.0, 3.0], (3,), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], (2, 3, 2)),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], (2, 2, 3), [2.0, -1.0, 0.5], (3,)),
    ]
    for av, ashape, bv, bshape in cases:
        expected_shape, expected = scalar_reference(av, ashape, bv, bshape)
        actual = matmul(tensor(av, ashape), tensor(bv, bshape))
        assert actual.shape == expected_shape
        assert actual.to_flat_list() == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_multiaxis_broadcast_jvp_vjp_adjoint_identity():
    engine = TensorEngine(1 << 18)
    a_shape, b_shape = (2, 1, 1, 2, 2), (1, 3, 2, 2, 2)
    av = [((i * 3) % 9 - 4) / 7 for i in range(math.prod(a_shape))]
    bv = [((i * 5) % 11 - 5) / 8 for i in range(math.prod(b_shape))]
    dav = [((i * 2) % 7 - 3) / 9 for i in range(math.prod(a_shape))]
    dbv = [((i * 4) % 13 - 6) / 10 for i in range(math.prod(b_shape))]
    a = tensor(av, a_shape, grad=True, engine=engine)
    b = tensor(bv, b_shape, grad=True, engine=engine)
    da, db = tensor(dav, a_shape, engine=engine), tensor(dbv, b_shape, engine=engine)
    out = matmul(a, b)
    tangent = jvp(out, (a, b), (da, db))
    cotangent_values = [((i * 7) % 17 - 8) / 6 for i in range(out.numel)]
    cotangent = tensor(cotangent_values, out.shape, engine=engine)
    lhs = math.fsum(x * y for x, y in zip(tangent.to_flat_list(), cotangent_values))
    out.backward(cotangent)
    rhs = (
        math.fsum(x * y for x, y in zip(a.grad.to_flat_list(), dav))
        + math.fsum(x * y for x, y in zip(b.grad.to_flat_list(), dbv))
    )
    assert lhs == pytest.approx(rhs, rel=3e-13, abs=3e-13)
    assert a.grad.shape == a_shape
    assert b.grad.shape == b_shape


def test_noncontiguous_and_negative_stride_operands_use_logical_values():
    base_a = tensor([1, 2, 3, 4, 5, 6], (2, 3))
    base_b = tensor([1, 2, 3, 4, 5, 6, 7, 8], (2, 4))
    transposed_a = Tensor._from_view(base_a, (3, 2), (1, 3), 0)
    reversed_b = Tensor._from_view(base_b, (2, 4), (4, -1), 3)
    expected_shape, expected = scalar_reference(
        transposed_a.to_flat_list(), transposed_a.shape,
        reversed_b.to_flat_list(), reversed_b.shape,
    )
    actual = matmul(transposed_a, reversed_b)
    assert actual.shape == expected_shape
    assert actual.to_flat_list() == pytest.approx(expected, rel=1e-13, abs=1e-13)


@pytest.mark.parametrize(
    ("dtype", "left_values", "right_values", "guard"),
    [
        (DType.BOOL, [True, False, True, True, False, True, False, True],
         [True, True, False, True], False),
        (DType.INT32, [1, -2, 3, 4, -5, 6, 7, -8],
         [2, 1, -1, 3], 99),
        (DType.INT64, [2**40, -2, 3, 4, -5, 6, 7, -8],
         [2, 1, -1, 3], 99),
        (DType.FLOAT32, [0.25, -2.5, 3.0, 4.25, -5.5, 6.0, 7.25, -8.0],
         [2.0, 1.5, -1.0, 3.0], 99.0),
        (DType.FLOAT64, [0.25, -2.5, 3.0, 4.25, -5.5, 6.0, 7.25, -8.0],
         [2.0, 1.5, -1.0, 3.0], 99.0),
    ],
)
def test_contiguous_batched_views_with_storage_offsets_match_scalar_oracle(
    dtype, left_values, right_values, guard
):
    left_owner = Tensor.from_flat([guard, *left_values, guard], (10,), dtype=dtype)
    right_owner = Tensor.from_flat([guard, *right_values, guard], (6,), dtype=dtype)
    left = Tensor._from_view(left_owner, (2, 2, 2), (4, 2, 1), 1)
    # The single right batch is broadcast across the two left batches.
    right = Tensor._from_view(right_owner, (1, 2, 2), (4, 2, 1), 1)

    expected_shape, expected = scalar_reference(
        left.to_flat_list(), left.shape, right.to_flat_list(), right.shape
    )
    actual = matmul(left, right)

    assert actual.shape == expected_shape == (2, 2, 2)
    assert actual.to_flat_list() == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_zero_batch_dimension_broadcasts_against_singleton_batch():
    left = tensor([], (0, 2, 3))
    right = tensor([float(i + 1) for i in range(12)], (1, 3, 4))

    result = matmul(left, right)

    assert result.shape == (0, 2, 4)
    assert result.to_flat_list() == []
