"""Broadcast semantics and reduction-of-gradient tests."""

import pytest

from prototypes.rid_v3.ops import add, broadcast_to, divide, multiply, subtract
from prototypes.rid_v3.tensor import Tensor


def test_broadcast_to_materializes_scalar_and_vector_expansion():
    scalar = Tensor.from_flat([2.0], ())
    expanded_scalar = broadcast_to(scalar, (2, 2))
    assert expanded_scalar.shape == (2, 2)
    assert expanded_scalar.to_flat_list() == [2.0] * 4
    assert expanded_scalar._allocation is not scalar._allocation

    row = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    expanded_row = broadcast_to(row, (2, 3))
    assert expanded_row.to_flat_list() == [1.0, 2.0, 3.0] * 2


def test_broadcast_to_rejects_rank_reduction_and_incompatible_dimensions():
    source = Tensor.from_flat([1.0, 2.0, 3.0], (3,))
    with pytest.raises(ValueError, match="rank"):
        broadcast_to(source, ())
    with pytest.raises(ValueError, match="cannot broadcast"):
        broadcast_to(source, (2, 2))


def test_broadcasted_add_supports_scalar_and_row_vector():
    matrix = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3))
    row = Tensor.from_flat([10, 20, 30], (3,))
    result = add(matrix, row)
    assert result.shape == (2, 3)
    assert result.to_flat_list() == [11, 22, 33, 14, 25, 36]

    scalar = Tensor.from_flat([2], ())
    assert add(matrix, scalar).to_flat_list() == [3, 4, 5, 6, 7, 8]


def test_broadcasted_binary_ops_reduce_gradients_to_original_shapes():
    matrix = Tensor.from_flat([1, 2, 3, 4, 5, 6], (2, 3), requires_grad=True)
    row = Tensor.from_flat([2, 3, 4], (3,), requires_grad=True)
    loss = add(multiply(matrix, row), row)
    loss.backward(Tensor.from_flat([1, 1, 1, 1, 1, 1], (2, 3)))
    assert matrix.grad.to_flat_list() == [2, 3, 4, 2, 3, 4]
    assert row.grad.to_flat_list() == [7, 9, 11]


def test_broadcasted_subtract_and_divide_have_correct_scalar_gradients():
    values = Tensor.from_flat([4, 6, 8, 10], (2, 2), requires_grad=True)
    scalar = Tensor.from_flat([2], (), requires_grad=True)
    sum_result = subtract(values, scalar)
    sum_result.backward(Tensor.from_flat([1, 1, 1, 1], (2, 2)))
    assert values.grad.to_flat_list() == [1, 1, 1, 1]
    assert scalar.grad.item() == -4

    values.zero_grad()
    scalar.zero_grad()
    divide(values, scalar).backward(Tensor.from_flat([1, 1, 1, 1], (2, 2)))
    assert values.grad.to_flat_list() == [0.5] * 4
    assert scalar.grad.item() == pytest.approx(-7.0)


def test_broadcasting_handles_zero_sized_dimensions():
    empty = Tensor.from_flat([], (0, 3))
    row = Tensor.from_flat([1, 2, 3], (1, 3))
    result = add(empty, row)
    assert result.shape == (0, 3)
    assert result.to_flat_list() == []


def test_broadcast_to_preserves_engine_and_broadcast_gradient():
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    row = engine.tensor([1, 2, 3], (3,), requires_grad=True)
    output = broadcast_to(row, (2, 3))
    output.backward(engine.tensor([1, 2, 3, 4, 5, 6], (2, 3)))
    assert row.grad.to_flat_list() == [5, 7, 9]
    assert row.grad.engine is engine


def test_broadcast_incompatibility_is_rejected_before_output_allocation():
    left = Tensor.from_flat([1, 2], (2,))
    right = Tensor.from_flat([1, 2, 3], (3,))
    with pytest.raises(ValueError, match="not broadcast-compatible"):
        add(left, right)
