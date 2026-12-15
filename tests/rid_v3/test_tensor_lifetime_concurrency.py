"""Storage lifetime and concurrent budget stress tests for RID v3."""

from concurrent.futures import ThreadPoolExecutor
import gc
import threading

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.memory import AllocationCategory\nfrom prototypes.rid_v3.tensor import Tensor, TensorEngine


def test_view_keeps_owner_allocation_and_budget_alive_after_base_is_deleted():
    engine = TensorEngine(64)
    base = Tensor.from_flat(
        [1, 2, 3, 4], (2, 2), dtype=DType.INT32, engine=engine
    )
    view = base[1]
    assert engine.memory_snapshot()["persistent"] == 16

    del base
    gc.collect()

    assert view.to_flat_list() == [3, 4]
    assert engine.memory_snapshot()["persistent"] == 16

    del view
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_copy_has_independent_allocation_while_view_shares_allocation():
    engine = TensorEngine(128)
    base = Tensor.from_flat([1, 2, 3, 4], (2, 2), dtype=DType.INT32, engine=engine)
    view = base[0]
    copied = view.copy()

    assert engine.memory_snapshot()["persistent"] == 24
    del base
    gc.collect()
    assert view.to_flat_list() == [1, 2]
    assert copied.to_flat_list() == [1, 2]

    del view
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 16
    del copied
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_concurrent_tensor_allocations_never_exceed_engine_budget():
    workers = 12
    engine = TensorEngine(32)
    barrier = threading.Barrier(workers)

    def allocate():
        barrier.wait()
        try:
            return engine.tensor([1, 2], (2,), dtype=DType.INT32)
        except MemoryError:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: allocate(), range(workers)))

    tensors = [tensor for tensor in results if tensor is not None]
    snapshot = engine.memory_snapshot()
    assert len(tensors) == 4
    assert snapshot["persistent"] == 32
    assert snapshot["pending"] == 0
    assert snapshot["total"] <= snapshot["limit"]

    tensors.clear()
    del results
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_concurrent_reservation_release_is_idempotent_and_balanced():
    engine = TensorEngine(4096)
    reservations = [engine.memory_budget.reserve(8) for _ in range(128)]
    for reservation in reservations:
        reservation.commit(__import__(
            "prototypes.rid_v3.memory", fromlist=["AllocationCategory"]
        ).AllocationCategory.TEMPORARY)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda reservation: reservation.release(), reservations * 2))

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0
