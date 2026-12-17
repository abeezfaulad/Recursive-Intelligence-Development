"""Bound slice selector metadata instead of materializing every selected index."""

import gc
import tracemalloc

from prototypes.rid_v3.ops import slice_tensor, slice_view
from prototypes.rid_v3.tensor import Tensor


def _retained_allocation_bytes(operation):
    gc.collect()
    tracemalloc.start()
    try:
        result = operation()
        current, _peak = tracemalloc.get_traced_memory()
        return result, current
    finally:
        tracemalloc.stop()


def test_negative_stride_slice_view_retains_constant_size_selector_metadata():
    source = Tensor.from_flat(range(100_000), (100_000,), requires_grad=True)

    view, retained_bytes = _retained_allocation_bytes(
        lambda: slice_view(source, slice(None, None, -1))
    )

    assert view.shape == (100_000,)
    assert view.at(0) == 99_999
    assert view.at(1) == 99_998
    assert view.requires_grad
    # A range descriptor is O(1); a tuple of 100k Python indices is several MiB.
    assert retained_bytes < 2_000_000


def test_negative_stride_materialized_slice_uses_compact_selector_metadata():
    source = Tensor.from_flat(range(100_000), (100_000,), requires_grad=True)

    copied, retained_bytes = _retained_allocation_bytes(
        lambda: slice_tensor(source, slice(None, None, -1))
    )

    assert copied.shape == (100_000,)
    assert copied.at(0) == 99_999
    assert copied.at(1) == 99_998
    assert copied.requires_grad
    # Includes the copied 800 KB float64 payload, but not an O(n) index tuple.
    assert retained_bytes < 2_000_000
