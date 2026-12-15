"""Independent conformance probes for RID v3 tensors.

These tests intentionally use Python tuples/lists and Fraction as their oracle;
they do not call implementation helpers to calculate expected values.
"""
from fractions import Fraction
import gc
import itertools
import math
import weakref

import pytest

from prototypes.rid_v3.tensor import Tensor, TensorEngine
from prototypes.rid_v3.ops import (
    add, broadcast_to, broadcast_to_view, dot, gather, matmul, mean,
    multiply, permute, permute_view, reshape, slice_tensor, slice_view,
    sum as tensor_sum, transpose,
)


def flat_nested(values, shape):
    """Independent row-major coordinate oracle."""
    if not shape:
        return values[0]
    if any(d == 0 for d in shape):
        return []
    if len(shape) == 1:
        return list(values)
    width = math.prod(shape[1:])
    return [flat_nested(values[i:i + width], shape[1:])
            for i in range(0, len(values), width)]


def test_exact_fraction_dot_and_reductions_against_independent_oracle():
    engine = TensorEngine(1 << 16)
    a = [Fraction(1, 3), Fraction(-7, 5), Fraction(11, 8), Fraction(2, 7)]
    b = [Fraction(5, 9), Fraction(3, 4), Fraction(-2, 3), Fraction(13, 6)]
    left = engine.tensor([float(x) for x in a], (4,))
    right = engine.tensor([float(x) for x in b], (4,))
    expected = float(sum((x * y for x, y in zip(a, b)), Fraction()))
    assert dot(left, right).item() == pytest.approx(expected, rel=2e-15, abs=1e-15)

    values = [Fraction(i * 7 - 9, i + 2) for i in range(12)]
    tensor = engine.tensor([float(x) for x in values], (3, 4))
    expected_rows = [float(sum(values[i:i + 4], Fraction())) for i in (0, 4, 8)]
    assert tensor_sum(tensor, axis=1).to_flat_list() == pytest.approx(expected_rows)
    expected_columns = [float(sum((values[r * 4 + c] for r in range(3)), Fraction()))
                        for c in range(4)]
    assert tensor_sum(tensor, axis=0).to_flat_list() == pytest.approx(expected_columns)
    assert mean(tensor, axis=0).to_flat_list() == pytest.approx(
        [x / 3 for x in expected_columns]
    )


@pytest.mark.parametrize("shape", [(), (1,), (2, 1), (1, 3), (2, 1, 3), (0, 3), (2, 0, 3)])
def test_broadcast_materialization_matches_coordinate_definition(shape):
    engine = TensorEngine(1 << 16)
    count = math.prod(shape) if shape else 1
    source_values = [float(i - 2) for i in range(count)]
    source = engine.tensor(source_values, shape)
    targets = {
        (): [()],
        (1,): [(4,)],
        (2, 1): [(2, 4)],
        (1, 3): [(5, 3)],
        (2, 1, 3): [(2, 4, 3)],
        (0, 3): [(2, 0, 3)],
        (2, 0, 3): [(2, 0, 3)],
    }
    for target in targets[shape]:
        result = broadcast_to(source, target)
        assert result.shape == target
        assert result.to_flat_list() == source_values if target == shape else len(result.to_flat_list()) == math.prod(target)


def test_read_only_view_alias_retains_allocation_after_owner_collection():
    engine = TensorEngine(4096)
    owner = engine.tensor([float(i) for i in range(12)], (3, 4))
    allocation_id = id(owner._allocation)
    view = permute_view(owner, (1, 0))
    owner_ref = weakref.ref(owner)
    before = engine.memory_snapshot()["persistent"]
    assert before == 96
    del owner
    gc.collect()
    assert owner_ref() is None
    assert id(view._allocation) == allocation_id
    assert view.shape == (4, 3)
    assert view.to_flat_list() == [0.0, 4.0, 8.0, 1.0, 5.0, 9.0,
                                   2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    assert engine.memory_snapshot()["persistent"] == 96
    del view
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_signed_zero_stride_and_offset_view_addressing_matches_oracle():
    owner = Tensor.from_flat([10, 20, 30, 40, 50], (5,))
    reverse = Tensor._from_view(owner, (5,), (-1,), 4)
    repeated = Tensor._from_view(owner, (3, 4), (0, 0), 2)
    interior = Tensor._from_view(owner, (2, 2), (2, 1), 1)
    assert reverse.to_flat_list() == [50, 40, 30, 20, 10]
    assert repeated.to_flat_list() == [30] * 12
    assert interior.to_flat_list() == [20, 30, 40, 50]
    for shape, strides, offset in [((1,), (1,), -1), ((6,), (1,), 0)]:
        with pytest.raises(ValueError):
            Tensor._from_view(owner, shape, strides, offset)
    with pytest.raises(TypeError):
        Tensor._from_view(owner, (2,), (True,), 0)


def test_empty_view_boundary_offsets_and_empty_reductions():
    owner = Tensor.from_flat([1.0, 2.0], (2,))
    for offset in (0, 2):
        empty = Tensor._from_view(owner, (0, 7), (10**30, -10**30), offset)
        assert empty.numel == 0
        assert empty.to_flat_list() == []
    with pytest.raises(ValueError):
        Tensor._from_view(owner, (0,), (1,), 3)
    empty = Tensor.from_flat([], (2, 0, 3))
    assert tensor_sum(empty, axis=1).shape == (2, 3)
    assert tensor_sum(empty, axis=1).to_flat_list() == [0.0] * 6
    with pytest.raises(ValueError, match="empty"):
        mean(empty, axis=1)


def test_matmul_rectangular_and_zero_inner_dimension_matches_triple_loop_oracle():
    engine = TensorEngine(1 << 16)
    m, k, n = 3, 4, 2
    a = [float(i - 3) for i in range(m * k)]
    b = [float(2 * i + 1) for i in range(k * n)]
    actual = matmul(engine.tensor(a, (m, k)), engine.tensor(b, (k, n)))
    expected = [sum(a[r*k+p] * b[p*n+c] for p in range(k))
                for r in range(m) for c in range(n)]
    assert actual.shape == (m, n)
    assert actual.to_flat_list() == pytest.approx(expected)

    zero = matmul(engine.tensor([], (3, 0)), engine.tensor([], (0, 2)))
    assert zero.shape == (3, 2)
    assert zero.to_flat_list() == [0.0] * 6


def test_gather_repeated_indices_and_negative_slice_have_python_sequence_semantics():
    source = Tensor.from_flat([2, 3, 5, 7, 11, 13], (2, 3))
    selected = gather(source, [2, 0, 2], axis=1)
    assert selected.shape == (2, 3)
    assert selected.to_flat_list() == [5, 2, 5, 13, 7, 13]
    sliced = slice_tensor(source, (slice(None), slice(None, None, -1)))
    assert sliced.to_flat_list() == [5, 3, 2, 13, 11, 7]
    view = slice_view(source, (slice(None), slice(None, None, -1)))
    assert view.to_flat_list() == sliced.to_flat_list()


def test_permutation_and_copy_reshape_are_logical_not_physical_order():
    source = Tensor.from_flat(range(24), (2, 3, 4))
    assert permute(source, (2, 0, 1)).to_flat_list() == [
        source.at(i, j, k) for k in range(4) for i in range(2) for j in range(3)
    ]
    assert transpose(Tensor.from_flat(range(6), (2, 3))).to_flat_list() == [
        0, 3, 1, 4, 2, 5
    ]
    assert reshape(source, (4, 6)).to_flat_list() == list(map(float, range(24)))


def test_nan_inf_and_signed_zero_forward_contracts_are_explicit():
    engine = TensorEngine(1 << 16)
    values = engine.tensor([math.nan, math.inf, -math.inf, -0.0], (4,))
    doubled = add(values, values)
    result = doubled.to_flat_list()
    assert math.isnan(result[0])
    assert result[1] == math.inf
    assert result[2] == -math.inf
    assert math.copysign(1.0, result[3]) < 0
    with pytest.raises(ZeroDivisionError):
        from prototypes.rid_v3.ops import divide
        divide(engine.tensor([1.0], (1,)), engine.tensor([-0.0], (1,)))


def test_gather_repeated_index_vjp_accumulates_each_occurrence():
    source = Tensor.from_flat(
        [2, 3, 5, 7, 11, 13], (2, 3), requires_grad=True
    )
    selected = gather(source, [2, 0, 2], axis=1)
    assert selected.to_flat_list() == [5, 2, 5, 13, 7, 13]
    selected.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3)))
    assert source.grad.to_flat_list() == [2, 0, 4, 5, 0, 10]
