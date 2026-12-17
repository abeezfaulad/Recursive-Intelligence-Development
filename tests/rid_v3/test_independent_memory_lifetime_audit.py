"""Independent failure-atomicity and allocation-lifetime audit for RID v3.

The checks inspect public engine accounting and observable tensor/autograd
behavior, including the ordering of payload destruction and budget release.
"""
import builtins
import gc
import weakref
from types import SimpleNamespace

import prototypes.rid_v3.tensor as tensor_module

import pytest

from prototypes.rid_v3.memory import AllocationCategory
from prototypes.rid_v3.ops import multiply, permute_view, slice_view, sum
from prototypes.rid_v3.tensor import Tensor, TensorEngine, _Float64Workspace, _TensorAllocation


def _assert_empty_scratch(snapshot):
    assert snapshot["pending"] == 0
    assert snapshot["temporary"] == 0


def test_tensor_generator_failure_rolls_back_pending_persistent_reservation():
    engine = TensorEngine(128)

    def broken_values():
        yield 1.0
        raise RuntimeError("injected tensor source failure")

    with pytest.raises(RuntimeError, match="source failure"):
        engine.tensor(broken_values(), (4,))

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 2.0],
        [1.0, 2.0, 3.0, 4.0],
    ],
)
def test_tensor_length_mismatch_rolls_back_persistent_reservation(values):
    engine = TensorEngine(128)

    with pytest.raises(ValueError, match="requires"):
        engine.tensor(values, (3,))

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    _assert_empty_scratch(snapshot)
    assert snapshot["available"] == 128


def test_tensor_payload_dies_before_length_error_releases_pending_budget(monkeypatch):
    engine = TensorEngine(64)
    observed_pending_bytes = []
    original_storage = tensor_module.ArrayStorage

    class StorageProbe:
        def __init__(self, values, *, dtype):
            self.inner = original_storage(values, dtype=dtype)

        def __len__(self):
            return len(self.inner)

        def __del__(self):
            observed_pending_bytes.append(engine.memory_snapshot()["pending"])

    monkeypatch.setattr(tensor_module, "ArrayStorage", StorageProbe)

    with pytest.raises(ValueError, match="at least one extra"):
        engine.tensor([1.0, 2.0], (1,))

    # The fully built payload is destroyed while its reservation is still pending.
    assert observed_pending_bytes == [8]
    snapshot = engine.memory_snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0


def test_failed_budget_admission_does_not_charge_or_leak_pending_bytes():
    engine = TensorEngine(15)

    with pytest.raises(MemoryError, match="budget exceeded"):
        engine.tensor([1.0, 2.0], (2,))

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0


def test_workspace_generator_failure_rolls_back_temporary_reservation():
    engine = TensorEngine(128)

    def broken_values():
        yield 1.0
        raise RuntimeError("injected workspace source failure")

    with pytest.raises(RuntimeError, match="workspace source failure"):
        _Float64Workspace.from_values(engine, 4, broken_values())

    snapshot = engine.memory_snapshot()
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0


@pytest.mark.parametrize("values", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
def test_workspace_length_mismatch_rolls_back_temporary_reservation(values):
    engine = TensorEngine(128)

    with pytest.raises(ValueError, match="requires"):
        _Float64Workspace.from_values(engine, 3, values)

    snapshot = engine.memory_snapshot()
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0


def test_workspace_payload_dies_before_length_error_releases_temporary_budget(monkeypatch):
    engine = TensorEngine(64)
    observed_pending_bytes = []

    class ArrayProbe:
        def __init__(self, typecode, values=()):
            self.values = list(values)
            self.itemsize = 8

        def __len__(self):
            return len(self.values)

        def __iter__(self):
            return iter(self.values)

        def __getitem__(self, index):
            return self.values[index]

        def __setitem__(self, index, value):
            self.values[index] = value

        def __del__(self):
            if self.values:
                observed_pending_bytes.append(
                    engine.memory_snapshot()["pending"]
                )

    monkeypatch.setattr(tensor_module, "array", SimpleNamespace(array=ArrayProbe))

    with pytest.raises(ValueError, match="at least one extra"):
        _Float64Workspace.from_values(engine, 1, [1.0, 2.0])

    assert observed_pending_bytes == [8]
    snapshot = engine.memory_snapshot()
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0


def test_workspace_iterator_observes_release_and_budget_is_released_once():
    engine = TensorEngine(128)
    workspace = _Float64Workspace.from_values(engine, 3, [1.0, 2.0, 3.0])
    iterator = iter(workspace)

    assert engine.memory_snapshot()["temporary"] == 24
    assert next(iterator) == 1.0

    workspace.release()
    workspace.release()

    snapshot = engine.memory_snapshot()
    _assert_empty_scratch(snapshot)
    assert snapshot["total"] == 0
    with pytest.raises(RuntimeError, match="released"):
        next(iterator)


def test_chained_views_keep_one_owner_allocation_until_last_alias_dies():
    engine = TensorEngine(256)
    owner = engine.tensor(range(1, 13), (3, 4))
    owner_ref = weakref.ref(owner)
    allocation_identity = id(owner._allocation)

    transposed = permute_view(owner, (1, 0))
    transposed_ref = weakref.ref(transposed)
    selected = slice_view(transposed, (slice(None, None, -1), slice(1, 3)))
    assert id(selected._allocation) == allocation_identity
    assert engine.memory_snapshot()["persistent"] == 96

    del owner
    del transposed
    gc.collect()

    assert owner_ref() is None
    assert transposed_ref() is None
    assert selected.to_flat_list() == [8, 12, 7, 11, 6, 10, 5, 9]
    assert engine.memory_snapshot()["persistent"] == 96

    del selected
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 0


def test_backward_partial_vjp_workspace_failure_releases_all_temporary_bytes():
    # Inputs, product, and scalar loss use 56 persistent bytes. The remaining
    # 40 bytes admit the seed (8), sum VJP (16), and first multiply VJP buffer
    # (16), but not the second multiply VJP buffer. _workspace_pair must release
    # the first allocation; graph cleanup must release all earlier workspaces.
    engine = TensorEngine(96)
    left = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    right = engine.tensor([5.0, 7.0], (2,), requires_grad=True)
    product = multiply(left, right)
    loss = sum(product)

    before = engine.memory_snapshot()
    assert before["persistent"] == 56
    assert before["temporary"] == 0
    assert before["autodiff"] == 0

    with pytest.raises(MemoryError, match="budget exceeded"):
        loss.backward()

    after = engine.memory_snapshot()
    assert after["persistent"] == 56
    assert after["autodiff"] == 0
    _assert_empty_scratch(after)
    assert after["total"] == before["persistent"]
    assert left.grad is None
    assert right.grad is None
    assert product.grad is None
    assert loss.grad is None


def test_successful_backward_releases_temporary_scratch_but_retains_gradients():
    engine = TensorEngine(256)
    left = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    right = engine.tensor([5.0, 7.0], (2,), requires_grad=True)
    loss = sum(multiply(left, right))

    loss.backward()

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] > 0
    assert left.grad.to_flat_list() == [5.0, 7.0]
    assert right.grad.to_flat_list() == [2.0, 3.0]


def test_zero_grad_and_weak_gradient_registry_release_autodiff_allocations():
    engine = TensorEngine(256)
    variable = engine.tensor([1.0, 2.0], (2,), requires_grad=True)
    output = sum(multiply(variable, variable))
    output_ref = weakref.ref(output)

    output.backward()
    snapshot = engine.memory_snapshot()
    assert snapshot["autodiff"] > 0
    assert variable.grad.to_flat_list() == [2.0, 4.0]

    variable.zero_grad()
    after_zero = engine.memory_snapshot()
    assert after_zero["autodiff"] < snapshot["autodiff"]
    assert variable.grad is None
    assert output.grad is not None

    del output
    gc.collect()

    assert output_ref() is None
    after_collection = engine.memory_snapshot()
    assert after_collection["autodiff"] == 0
    assert after_collection["pending"] == 0
    assert after_collection["temporary"] == 0


def test_concurrent_tensor_allocations_respect_shared_engine_budget_and_release():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = 8
    payload_count = 64
    payload_bytes = payload_count * 8
    engine = TensorEngine(workers * payload_bytes)
    allocated = Barrier(workers + 1)
    release = Barrier(workers + 1)

    def hold_tensor():
        tensor = engine.tensor(range(payload_count), (payload_count,))
        allocated.wait(timeout=10)
        release.wait(timeout=10)
        assert tensor.numel == payload_count

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(hold_tensor) for _ in range(workers)]
        allocated.wait(timeout=10)

        snapshot = engine.memory_snapshot()
        assert snapshot["persistent"] == workers * payload_bytes
        assert snapshot["total"] == snapshot["limit"]
        assert snapshot["available"] == 0
        release.wait(timeout=10)
        for future in futures:
            future.result()

    gc.collect()
    final = engine.memory_snapshot()
    assert final["persistent"] == 0
    assert final["total"] == 0
    assert final["pending"] == 0


def test_concurrent_backward_calls_on_one_engine_serialize_and_accumulate():
    from concurrent.futures import ThreadPoolExecutor

    engine = TensorEngine(4096)
    variable = engine.tensor([2.0], (), requires_grad=True)
    output = multiply(variable, variable)

    repetitions = 12
    with ThreadPoolExecutor(max_workers=repetitions) as executor:
        futures = [
            executor.submit(output.backward, retain_graph=True)
            for _ in range(repetitions)
        ]
        for future in futures:
            future.result()

    assert variable.grad.item() == pytest.approx(4.0 * repetitions)
    snapshot = engine.memory_snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["autodiff"] > 0


def test_tensor_payload_is_destroyed_before_persistent_budget_is_released():
    engine = TensorEngine(64)
    reservation = engine.memory_budget.reserve(8)
    reservation.commit(AllocationCategory.PERSISTENT)
    observed_persistent_bytes = []

    class PayloadProbe:
        def __del__(self):
            observed_persistent_bytes.append(
                engine.memory_snapshot()["persistent"]
            )

    allocation = _TensorAllocation(PayloadProbe(), engine, reservation)
    assert engine.memory_snapshot()["persistent"] == 8

    del allocation
    gc.collect()

    # The payload's finalizer runs while its reservation is still charged.
    assert observed_persistent_bytes == [8]
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0



def test_concurrent_allocation_release_stress_returns_shared_budget_to_zero():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = 8
    iterations = 100
    engine = TensorEngine(8 * 64 * 8)
    start = Barrier(workers)

    def allocate_and_release(worker):
        start.wait(timeout=10)
        for iteration in range(iterations):
            values = [float(worker), float(iteration)] * 4
            tensor = engine.tensor(values, (8,))
            assert tensor.to_flat_list() == values
            del tensor

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(allocate_and_release, worker)
            for worker in range(workers)
        ]
        for future in futures:
            future.result(timeout=30)

    gc.collect()
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0


def test_concurrent_view_ownership_survives_owner_release():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = 8
    engine = TensorEngine(workers * 64 * 8)
    owners_created = Barrier(workers)
    owners_released = Barrier(workers)

    def retain_view(worker):
        owner = engine.tensor(range(worker * 64, (worker + 1) * 64), (8, 8))
        view = owner[::-1, ::-1]
        owners_created.wait(timeout=10)
        del owner
        gc.collect()
        owners_released.wait(timeout=10)
        expected = list(range(worker * 64, (worker + 1) * 64))
        assert view.to_flat_list() == list(reversed(expected))
        return view

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(retain_view, worker) for worker in range(workers)]
        views = [future.result(timeout=30) for future in futures]

    assert engine.memory_snapshot()["persistent"] == workers * 64 * 8
    del views
    # Future objects retain their return values; release them before checking
    # that the final view aliases have relinquished their owner allocations.
    del futures
    gc.collect()
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["total"] == 0


def test_concurrent_budget_contention_admits_only_capacity_and_releases_all():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = 8
    payload_count = 8
    payload_bytes = payload_count * 8
    capacity = 4
    engine = TensorEngine(capacity * payload_bytes)
    start = Barrier(workers + 1)
    attempted = Barrier(workers + 1)
    release = Barrier(workers + 1)

    def contend():
        start.wait(timeout=10)
        tensor = None
        admitted = False
        try:
            tensor = engine.tensor(range(payload_count), (payload_count,))
            admitted = True
        except MemoryError:
            pass
        attempted.wait(timeout=10)
        release.wait(timeout=10)
        return admitted, tensor

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(contend) for _ in range(workers)]
        start.wait(timeout=10)
        attempted.wait(timeout=10)
        snapshot = engine.memory_snapshot()
        results = [future for future in futures]
        assert snapshot["persistent"] == capacity * payload_bytes
        assert snapshot["total"] == engine.memory_snapshot()["limit"]
        release.wait(timeout=10)
        outcomes = [future.result(timeout=30) for future in results]

    assert builtins.sum(admitted for admitted, _ in outcomes) == capacity
    # The outcomes and Future objects retain successful tensors until released.
    del outcomes
    # results aliases the Future objects and their return values.
    del results
    del futures
    gc.collect()
    final = engine.memory_snapshot()
    assert final["persistent"] == 0
    assert final["temporary"] == 0
    assert final["pending"] == 0
    assert final["total"] == 0
