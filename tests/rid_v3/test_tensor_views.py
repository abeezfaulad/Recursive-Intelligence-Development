"""Read-only strided view tests: owner retention, spans, and gradient rules."""

import gc
import weakref

import pytest

from prototypes.rid_v3.ops import broadcast_to_view, permute_view, slice_view, sum
from prototypes.rid_v3.tensor import Tensor


def test_permute_view_shares_storage_and_reads_logical_order():
    source = Tensor.from_flat(range(1, 7), (2, 3))
    view = permute_view(source, (1, 0))
    assert view.shape == (3, 2)
    assert view.strides == (1, 3)
    assert view.storage_offset == 0
    assert view._allocation is source._allocation
    assert view.to_flat_list() == [1, 4, 2, 5, 3, 6]
    assert view.at(2, 1) == 6


def test_slice_view_supports_offsets_steps_and_negative_strides():
    source = Tensor.from_flat(range(1, 13), (3, 4))
    view = slice_view(source, (slice(None, None, -1), slice(1, 4, 2)))
    assert view.shape == (3, 2)
    assert view.strides == (-4, 2)
    assert view.storage_offset == 9
    assert view.to_flat_list() == [10, 12, 6, 8, 2, 4]


def test_broadcast_view_uses_zero_strides_without_copying():
    source = Tensor.from_flat([1, 2, 3], (3,))
    view = broadcast_to_view(source, (2, 3))
    assert view.strides == (0, 1)
    assert view._allocation is source._allocation
    assert view.to_flat_list() == [1, 2, 3, 1, 2, 3]


def test_views_keep_allocation_alive_after_original_tensor_is_collected():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    reference = weakref.ref(source)
    view = permute_view(source, (1, 0))
    del source
    gc.collect()
    assert reference() is None
    assert view.to_flat_list() == [1, 3, 2, 4]


def test_view_gradients_flow_through_permute_slice_and_broadcast():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2), requires_grad=True)
    view = permute_view(source, (1, 0))
    sum(view).backward()
    assert source.grad.to_flat_list() == [1, 1, 1, 1]

    row = Tensor.from_flat([1, 2], (2,), requires_grad=True)
    broadcasted = broadcast_to_view(row, (3, 2))
    sum(broadcasted).backward()
    assert row.grad.to_flat_list() == [3, 3]

    matrix = Tensor.from_flat(range(1, 10), (3, 3), requires_grad=True)
    selected = slice_view(matrix, (slice(None, None, -1), slice(0, 2)))
    sum(selected).backward()
    assert matrix.grad.to_flat_list() == [1, 1, 0] * 3


def test_view_span_validation_rejects_out_of_bounds_descriptor():
    source = Tensor.from_flat([1, 2, 3, 4], (2, 2))
    with pytest.raises(ValueError, match="reachable storage span"):
        Tensor._from_view(source, (3, 2), (2, 1), 0)
    with pytest.raises(ValueError, match="reachable storage span"):
        Tensor._from_view(source, (2, 2), (-2, 1), 0)
    with pytest.raises(TypeError, match="strides"):
        Tensor._from_view(source, (2, 2), (2, True), 0)


def test_empty_views_allow_safe_boundary_offsets_only():
    source = Tensor.from_flat([], (0, 3))
    view = slice_view(source, (slice(None), slice(None)))
    assert view.shape == (0, 3)
    assert view.to_flat_list() == []
    with pytest.raises(ValueError, match="empty view storage offset"):
        Tensor._from_view(source, (0,), (1,), 1)


def test_tensor_getitem_returns_read_only_basic_indexing_views():
    source = Tensor.from_flat(range(1, 7), (2, 3))
    row = source[1, :]
    scalar = source[0, 1]
    assert row.to_flat_list() == [4, 5, 6]
    assert scalar.shape == ()
    assert scalar.item() == 2
    assert row._allocation is source._allocation


def test_view_retains_engine_memory_reservation_without_double_charging():
    from prototypes.rid_v3.tensor import TensorEngine

    engine = TensorEngine(128)
    source = engine.tensor([1, 2, 3, 4], (2, 2))
    assert engine.memory_snapshot()["persistent"] == 32
    view = permute_view(source, (1, 0))
    assert engine.memory_snapshot()["persistent"] == 32
    del source
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 32
    del view
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_contiguity_metadata_distinguishes_owning_and_strided_views():
    source = Tensor.from_flat(range(1, 7), (2, 3))
    assert source.is_contiguous
    assert permute_view(source, (1, 0)).is_contiguous is False
    assert source[:, 1:].is_contiguous is False
    assert source[:, :].is_contiguous
    assert Tensor.from_flat([], (0, 3)).is_contiguous
