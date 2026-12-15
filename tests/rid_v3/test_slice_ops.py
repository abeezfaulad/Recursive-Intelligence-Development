"""Tests for checked materialized basic indexing and slice VJPs."""

import pytest

from prototypes.rid_v3.ops import slice_tensor, sum
from prototypes.rid_v3.tensor import Tensor


def test_integer_and_slice_indexing_materializes_expected_values():
    source = Tensor.from_flat(range(1, 13), (3, 4))
    assert slice_tensor(source, (1, slice(1, 4))).shape == (3,)
    assert slice_tensor(source, (1, slice(1, 4))).to_flat_list() == [6, 7, 8]
    assert slice_tensor(source, (slice(None), 2)).to_flat_list() == [3, 7, 11]
    assert slice_tensor(source, (2, 3)).item() == 12


def test_slicing_supports_negative_steps_and_ellipsis():
    source = Tensor.from_flat(range(1, 13), (3, 4))
    reversed_rows = slice_tensor(source, (slice(None, None, -1), Ellipsis))
    assert reversed_rows.shape == (3, 4)
    assert reversed_rows.to_flat_list() == [
        9, 10, 11, 12, 5, 6, 7, 8, 1, 2, 3, 4
    ]
    assert slice_tensor(source, (..., 1)).to_flat_list() == [2, 6, 10]


def test_empty_slice_and_scalar_slice_are_well_defined():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    empty = slice_tensor(source, (slice(0, 0), slice(None)))
    assert empty.shape == (0, 2)
    assert empty.to_flat_list() == []
    assert slice_tensor(source, (1, 0)).item() == 3


def test_slice_vjp_scatter_adds_into_original_tensor():
    source = Tensor.from_flat(range(1, 13), (3, 4), requires_grad=True)
    selected = slice_tensor(source, (slice(None), slice(1, 3)))
    selected.backward(Tensor.from_flat([1, 2, 3, 4, 5, 6], (3, 2)))
    assert source.grad.to_flat_list() == [
        0, 1, 2, 0,
        0, 3, 4, 0,
        0, 5, 6, 0,
    ]


def test_slice_chain_and_negative_step_gradient():
    source = Tensor.from_flat([1, 2, 3, 4, 5], (5,), requires_grad=True)
    selected = slice_tensor(slice_tensor(source, slice(None, None, -1)), slice(1, 4))
    sum(selected).backward()
    assert source.grad.to_flat_list() == [0, 1, 1, 1, 0]


@pytest.mark.parametrize(
    "key",
    [
        (slice(None), slice(None), slice(None)),
        (True,),
        (None,),
        (Ellipsis, Ellipsis),
        (slice(None, None, 0),),
        (5,),
    ],
)
def test_slice_rejects_invalid_indices(key):
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    with pytest.raises((IndexError, TypeError, ValueError)):
        slice_tensor(source, key)


def test_slice_respects_engine_memory_ownership():
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(4096)
    source = engine.tensor([1, 2, 3, 4], (2, 2), requires_grad=True)
    selected = slice_tensor(source, (slice(None), 1))
    selected.backward(engine.tensor([2, 3], (2,)))
    assert source.grad.to_flat_list() == [0, 2, 0, 3]
    assert source.grad.engine is engine
