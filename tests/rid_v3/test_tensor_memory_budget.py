"""Tests for TensorEngine-owned persistent and autodiff tensor allocations."""

import gc
import weakref
from builtins import sum as builtin_sum
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from prototypes.rid_v3.memory import AllocationCategory, MemoryBudget
from prototypes.rid_v3.ops import add, divide, dot, matmul, mean, multiply, negate, subtract, sum
from prototypes.rid_v3.tensor import Tensor, TensorEngine, _Float64Workspace


def test_engine_tracks_live_tensor_storage_and_releases_on_collection():
    engine = TensorEngine(32)
    left = engine.tensor([1.0, 2.0], (2,))
    assert engine.memory_snapshot()["persistent"] == 16

    result = add(left, left)
    assert result.engine is engine
    assert engine.memory_snapshot()["persistent"] == 32

    with pytest.raises(MemoryError, match="budget exceeded"):
        engine.tensor([3.0], (1,))

    del result
    gc.collect()
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 16
    assert snapshot["total"] == 16

    del left
    gc.collect()
    assert engine.memory_snapshot()["total"] == 0


def test_budget_exhaustion_occurs_before_consuming_caller_values():
    engine = TensorEngine(8)
    consumed = 0

    def values():
        nonlocal consumed
        consumed += 1
        yield 1.0
        consumed += 1
        yield 2.0

    with pytest.raises(MemoryError):
        engine.tensor(values(), (2,))

    assert consumed == 0
    assert engine.memory_snapshot()["total"] == 0


def test_failed_tensor_population_rolls_back_pending_reservation():
    engine = TensorEngine(32)

    with pytest.raises(TypeError, match="Python int or float"):
        engine.tensor([1.0, "invalid"], (2,))

    snapshot = engine.memory_snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["persistent"] == 0
    assert snapshot["total"] == 0


def test_shape_mismatch_after_storage_creation_rolls_back_reservation():
    engine = TensorEngine(32)

    with pytest.raises(ValueError, match="extra value"):
        engine.tensor([1.0, 2.0, 3.0], (2,))

    assert engine.memory_snapshot()["total"] == 0


def test_tensor_copy_keeps_engine_ownership_and_is_charged_separately():
    engine = TensorEngine(32)
    original = engine.tensor([2.0, 4.0], (2,))
    copied = original.copy()

    assert copied.engine is engine
    assert copied.to_flat_list() == original.to_flat_list()
    assert engine.memory_snapshot()["persistent"] == 32

    del copied
    gc.collect()
    assert engine.memory_snapshot()["persistent"] == 16


def test_operations_reject_operands_from_different_engines():
    first_engine = TensorEngine(32)
    second_engine = TensorEngine(32)
    left = first_engine.tensor([1.0], (1,))
    right = second_engine.tensor([2.0], (1,))

    with pytest.raises(ValueError, match="same TensorEngine"):
        add(left, right)

    assert first_engine.memory_snapshot()["persistent"] == 8
    assert second_engine.memory_snapshot()["persistent"] == 8


def test_all_native_operation_families_preserve_engine_ownership():
    engine = TensorEngine(4096)
    matrix_left = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    matrix_right = engine.tensor([5.0, 6.0, 7.0, 8.0], (2, 2))
    vector_left = engine.tensor([1.0, 2.0], (2,))
    vector_right = engine.tensor([3.0, 4.0], (2,))

    outputs = (
        add(matrix_left, matrix_right),
        subtract(matrix_left, matrix_right),
        multiply(matrix_left, matrix_right),
        divide(matrix_left, matrix_right),
        negate(matrix_left),
        sum(matrix_left),
        mean(matrix_left, axis=0),
        dot(vector_left, vector_right),
        matmul(matrix_left, matrix_right),
    )
    assert all(output.engine is engine for output in outputs)
    input_bytes = builtin_sum(
        tensor.numel * 8
        for tensor in (matrix_left, matrix_right, vector_left, vector_right)
    )
    output_bytes = builtin_sum(output.numel * 8 for output in outputs)
    assert engine.memory_snapshot()["persistent"] == input_bytes + output_bytes


def test_autograd_gradient_tensors_are_charged_to_autodiff_category():
    engine = TensorEngine(128)
    variable = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    intermediate = multiply(variable, variable)
    loss = sum(intermediate)

    before = engine.memory_snapshot()
    assert before["persistent"] == 40
    assert before["autodiff"] == 0

    loss.backward()
    after = engine.memory_snapshot()
    assert after["persistent"] == 40
    assert after["autodiff"] == 40
    assert after["temporary"] == 0
    assert variable.grad.engine is engine

    variable.zero_grad()
    intermediate.zero_grad()
    loss.zero_grad()
    gc.collect()
    assert engine.memory_snapshot()["autodiff"] == 0


def test_gradient_allocation_failure_rolls_back_without_partial_commit():
    engine = TensorEngine(64)
    variable = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(variable, variable)
    loss = sum(intermediate)

    assert engine.memory_snapshot()["persistent"] == 24
    with pytest.raises(MemoryError) as failure:
        loss.backward()

    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert variable.grad is None
    assert intermediate.grad is None
    assert loss.grad is None
    assert snapshot["persistent"] == 24
    assert snapshot["autodiff"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["temporary"] == 0


def test_backward_temporary_workspace_exhaustion_rolls_back_without_gradients():
    engine = TensorEngine(40)
    variable = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(variable, variable)
    loss = sum(intermediate)

    with pytest.raises(MemoryError) as failure:
        loss.backward()

    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert variable.grad is None
    assert intermediate.grad is None
    assert loss.grad is None
    assert snapshot["persistent"] == 24
    assert snapshot["autodiff"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_engine_owned_gradient_seed_must_share_output_engine():
    engine = TensorEngine(64)
    other_engine = TensorEngine(64)
    variable = engine.tensor([1.0], (1,), requires_grad=True)
    output = multiply(variable, variable)
    seed = other_engine.tensor([1.0], (1,))
    unowned_seed = Tensor.from_flat([1.0], (1,))

    with pytest.raises(ValueError, match="gradient seed"):
        output.backward(seed)
    with pytest.raises(ValueError, match="gradient seed"):
        output.backward(unowned_seed)

    assert variable.grad is None
    assert engine.memory_snapshot()["autodiff"] == 0


def test_native_ops_copy_and_first_order_vjps_avoid_full_input_lists(monkeypatch):
    engine = TensorEngine(2048)
    left = engine.tensor([1.0, 2.0], (2,), requires_grad=True)
    right = engine.tensor([3.0, 4.0], (2,), requires_grad=True)

    def reject_list_materialization(self):
        raise AssertionError("native engine path must not materialize a full input list")

    monkeypatch.setattr(Tensor, "to_flat_list", reject_list_materialization)

    copied = left.copy()
    combined = add(copied, right)
    difference = subtract(copied, right)
    product = multiply(combined, difference)
    loss = sum(product)

    # Exercise every native operation family while public list conversion is
    # disabled; these results are independent of the differentiated loss.
    divide(copied, right)
    negate(copied)
    mean(copied)
    dot(copied, right)
    matrix_left = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    matrix_right = engine.tensor([5.0, 6.0, 7.0, 8.0], (2, 2))
    matmul(matrix_left, matrix_right)

    loss.backward(retain_graph=True)
    loss.backward()

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] > 0
    assert snapshot["autodiff"] > 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_concurrent_engine_tensor_allocations_never_exceed_shared_budget():
    engine = TensorEngine(80)

    def allocate(_):
        try:
            return engine.tensor([1.0], (1,))
        except MemoryError:
            return None

    with ThreadPoolExecutor(max_workers=16) as executor:
        tensors = list(executor.map(allocate, range(40)))

    live = [tensor for tensor in tensors if tensor is not None]
    assert len(live) == 10
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 80
    assert snapshot["total"] <= snapshot["limit"]

    del live
    del tensors
    gc.collect()
    assert engine.memory_snapshot()["total"] == 0


def test_packed_workspace_is_charged_to_temporary_category_and_released():
    engine = TensorEngine(16)
    workspace = _Float64Workspace.zeros(engine, 2)
    workspace[0] = 1.25
    workspace[1] = -2.5

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 16
    assert snapshot["persistent"] == 0
    assert snapshot["peak_reserved_bytes"] == 16

    del workspace
    gc.collect()
    released = engine.memory_snapshot()
    assert released["temporary"] == 0
    assert released["peak_reserved_bytes"] == 16


def test_workspace_budget_failure_precedes_iterable_consumption():
    engine = TensorEngine(8)
    consumed = 0

    def values():
        nonlocal consumed
        consumed += 1
        yield 1.0
        consumed += 1
        yield 2.0

    with pytest.raises(MemoryError):
        _Float64Workspace.from_values(engine, 2, values())

    assert consumed == 0
    assert engine.memory_snapshot()["total"] == 0


def test_workspace_population_failure_rolls_back_temporary_reservation():
    engine = TensorEngine(16)

    with pytest.raises(TypeError, match="workspace value"):
        _Float64Workspace.from_values(engine, 2, [1.0, "bad"])

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0


def test_vjp_failure_releases_temporary_buffers_and_preserves_graph():
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(128)
    variable = engine.tensor([2.0], (), requires_grad=True)
    intermediate = multiply(variable, variable)
    loss = sum(intermediate)
    node = autograd._NODES[loss]

    def failing_vjp(_upstream):
        raise ArithmeticError("injected workspace VJP failure")

    autograd._NODES[loss] = autograd._Node(node.parents, failing_vjp)
    with pytest.raises(ArithmeticError, match="workspace VJP failure") as failure:
        loss.backward()
    autograd._NODES[loss] = node

    assert failure.value.__traceback__ is not None
    after_failure = engine.memory_snapshot()
    assert after_failure["temporary"] == 0
    assert after_failure["autodiff"] == 0
    assert loss not in autograd._FREED

    loss.backward()
    after_success = engine.memory_snapshot()
    assert after_success["temporary"] == 0
    assert after_success["autodiff"] > 0


def test_workspace_rejects_non_engine_owner_before_allocation():
    with pytest.raises(TypeError, match="workspace engine"):
        _Float64Workspace.zeros(object(), 1)


def test_explicit_backward_seed_uses_temporary_budget_and_releases_it():
    engine = TensorEngine(256)
    variable = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    output = multiply(variable, variable)
    seed = engine.tensor([1.0, 2.0], (2,))

    output.backward(seed)

    snapshot = engine.memory_snapshot()
    assert variable.grad.to_flat_list() == [4.0, 12.0]
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] == 32


def test_concurrent_backward_calls_on_one_engine_accumulate_atomically():
    engine = TensorEngine(4096)
    variable = engine.tensor([2.0], (), requires_grad=True)
    squared = multiply(variable, variable)
    loss = sum(squared)
    workers = 8
    barrier = Barrier(workers)

    def backward_once(_):
        barrier.wait()
        loss.backward(retain_graph=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(backward_once, range(workers)))

    assert variable.grad.item() == 4.0 * workers
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] > 0


def test_autograd_weak_registries_are_safe_across_independent_engines():
    workers = 12
    barrier = Barrier(workers)

    def compute(index):
        engine = TensorEngine(256)
        value = float(index + 1)
        variable = engine.tensor([value], (), requires_grad=True)
        squared = multiply(variable, variable)
        loss = sum(squared)
        barrier.wait()
        loss.backward()
        gradient = variable.grad.item()
        variable.zero_grad()
        assert variable.grad is None
        snapshot = engine.memory_snapshot()
        assert snapshot["temporary"] == 0
        assert snapshot["pending"] == 0
        return gradient

    with ThreadPoolExecutor(max_workers=workers) as executor:
        gradients = list(executor.map(compute, range(workers)))

    assert gradients == [2.0 * (index + 1) for index in range(workers)]


def test_concurrent_autograd_registry_weakref_cleanup_is_safe():
    from prototypes.rid_v3 import autograd

    gc.collect()
    engine = TensorEngine(4096)
    parent = engine.tensor([2.0], (), requires_grad=True)
    baseline = len(autograd._NODES)
    workers = 8
    outputs_per_worker = 100
    barrier = Barrier(workers)

    def create_outputs(_):
        references = []
        barrier.wait()
        for _ in range(outputs_per_worker):
            output = multiply(parent, parent)
            references.append(weakref.ref(output))
        return references

    with ThreadPoolExecutor(max_workers=workers) as executor:
        references = [
            reference
            for group in executor.map(create_outputs, range(workers))
            for reference in group
        ]

    gc.collect()
    assert all(reference() is None for reference in references)
    assert len(autograd._NODES) == baseline




def test_weakref_cleanup_overlaps_registry_access_on_other_engines():
    engines = [TensorEngine(2048), TensorEngine(2048)]
    left = engines[0].tensor([2.0], (), requires_grad=True)
    right = engines[1].tensor([3.0], (), requires_grad=True)
    barrier = Barrier(2)

    def collect_ephemeral_nodes(_):
        barrier.wait()
        for index in range(300):
            transient = multiply(left, left)
            if index % 10 == 0:
                gc.collect()
            del transient

    def keep_registry_busy(_):
        barrier.wait()
        for _ in range(300):
            transient = multiply(right, right)
            loss = sum(transient)
            loss.backward(retain_graph=True)
            right.zero_grad()
            _ = right.grad
            del loss, transient
            gc.collect()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(collect_ephemeral_nodes, 0)
        second = executor.submit(keep_registry_busy, 1)
        first.result()
        second.result()

    gc.collect()
    assert right.grad is None
    assert engines[0].memory_snapshot()["temporary"] == 0
    assert engines[1].memory_snapshot()["temporary"] == 0


def test_locked_weak_registry_clear_is_synchronized_and_reusable():
    from prototypes.rid_v3.autograd import _LockedWeakKeyDictionary
    from threading import RLock

    registry = _LockedWeakKeyDictionary(RLock())
    first = TensorEngine(32).tensor([1.0], ())
    second = TensorEngine(32).tensor([2.0], ())
    registry[first] = "first"
    registry[second] = "second"

    assert len(registry) == 2
    assert registry.get(first) == "first"
    assert len(registry.items()) == 2

    registry.clear()
    assert len(registry) == 0
    assert registry.get(first) is None

    registry[second] = "reused"
    assert registry[second] == "reused"


def test_independent_engines_publish_gradients_without_lost_updates():
    workers = 16
    rounds = 5

    for _ in range(rounds):
        barrier = Barrier(workers)

        def publish(index):
            engine = TensorEngine(256)
            value = float(index + 1)
            variable = engine.tensor([value], (), requires_grad=True)
            squared = multiply(variable, variable)
            loss = sum(squared)
            loss.backward(retain_graph=True)
            barrier.wait()
            gradient = variable.grad
            assert gradient is not None
            return gradient.item()

        with ThreadPoolExecutor(max_workers=workers) as executor:
            gradients = list(executor.map(publish, range(workers)))

        assert gradients == [2.0 * (index + 1) for index in range(workers)]


def test_workspace_explicit_release_is_idempotent_and_rejects_further_access():
    engine = TensorEngine(32)
    workspace = _Float64Workspace.from_values(engine, 2, [1.0, 2.0])
    assert engine.memory_snapshot()["temporary"] == 16

    workspace.release()
    workspace.release()

    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["total"] == 0
    with pytest.raises(RuntimeError, match="released"):
        len(workspace)
    with pytest.raises(RuntimeError, match="released"):
        workspace[0]


def test_matmul_vjp_releases_first_workspace_when_second_allocation_fails():
    engine = TensorEngine(208)
    left = engine.tensor(
        [1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True
    )
    right = engine.tensor(
        [5.0, 6.0, 7.0, 8.0], (2, 2), requires_grad=True
    )
    output = matmul(left, right)
    seed = engine.tensor([1.0, 1.0, 1.0, 1.0], (2, 2))

    with pytest.raises(MemoryError) as failure:
        output.backward(seed)

    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 128
    assert snapshot["autodiff"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert left.grad is None
    assert right.grad is None


def test_vjp_rejects_aliased_parent_workspaces_and_releases_them():
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(128)
    left = engine.tensor([2.0], (), requires_grad=True)
    right = engine.tensor([3.0], (), requires_grad=True)
    output = add(left, right)
    original = autograd._NODES[output]
    shared = _Float64Workspace.zeros(engine, 1)
    autograd._NODES[output] = autograd._Node(
        original.parents,
        lambda _upstream: (shared, shared),
    )

    with pytest.raises(RuntimeError, match="distinct workspace buffers") as failure:
        output.backward()

    autograd._NODES[output] = original
    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["autodiff"] == 0
    assert snapshot["pending"] == 0
    assert left.grad is None
    assert right.grad is None
    with pytest.raises(RuntimeError, match="released"):
        shared[0]



def test_vjp_rejects_aliasing_an_existing_live_upstream_workspace():
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(128)
    variable = engine.tensor([2.0], (), requires_grad=True)
    output = negate(variable)
    original = autograd._NODES[output]
    autograd._NODES[output] = autograd._Node(
        original.parents,
        lambda upstream: (upstream,),
    )

    with pytest.raises(RuntimeError, match="alias live gradients") as failure:
        output.backward()

    autograd._NODES[output] = original
    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["autodiff"] == 0
    assert snapshot["pending"] == 0
    assert variable.grad is None


def test_binary_vjp_skips_workspace_for_non_differentiable_parent(monkeypatch):
    engine = TensorEngine(256)
    variable = engine.tensor([2.0], (), requires_grad=True)
    constant = engine.tensor([3.0], ())
    output = multiply(variable, constant)

    created_sizes = []
    original = _Float64Workspace.from_values

    def track_workspace(cls, owner, size, values):
        created_sizes.append(size)
        return original(owner, size, values)

    monkeypatch.setattr(
        _Float64Workspace,
        "from_values",
        classmethod(track_workspace),
    )
    output.backward()

    # One workspace is the scalar seed; only the differentiable parent gets
    # a second workspace. The constant's unused gradient is not materialized.
    assert created_sizes == [1, 1]
    assert variable.grad.item() == 3.0
    assert constant.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_workspace_iterator_cannot_read_payload_after_release():
    engine = TensorEngine(32)
    workspace = _Float64Workspace.from_values(engine, 2, [7.0, 9.0])
    iterator = iter(workspace)

    assert next(iterator) == 7.0
    workspace.release()

    with pytest.raises(RuntimeError, match="released"):
        next(iterator)
    assert engine.memory_snapshot()["temporary"] == 0


def test_dot_vjp_skips_buffer_for_frozen_parent():
    engine = TensorEngine(256)
    trainable = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    frozen = engine.tensor([4.0, 5.0], (2,))
    loss = dot(trainable, frozen)

    loss.backward()

    assert trainable.grad.to_flat_list() == [4.0, 5.0]
    assert frozen.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_matmul_vjp_skips_buffer_for_frozen_parent():
    engine = TensorEngine(512)
    trainable = engine.tensor(
        [1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True
    )
    frozen = engine.tensor([5.0, 6.0, 7.0, 8.0], (2, 2))
    output = matmul(trainable, frozen)
    seed = engine.tensor([1.0, 1.0, 1.0, 1.0], (2, 2))

    output.backward(seed)

    assert trainable.grad.to_flat_list() == [11.0, 15.0, 11.0, 15.0]
    assert frozen.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


@pytest.mark.parametrize(
    ("operation", "expected_gradient"),
    [
        (subtract, [-1.0, -1.0]),
        (divide, [-1.25, -0.5]),
    ],
)
def test_binary_vjp_allocates_only_right_trainable_parent_workspace(
    operation, expected_gradient
):
    engine = TensorEngine(256)
    frozen_left = engine.tensor([5.0, 8.0], (2,))
    trainable_right = engine.tensor([2.0, 4.0], (2,), requires_grad=True)
    loss = sum(operation(frozen_left, trainable_right))

    loss.backward()

    assert frozen_left.grad is None
    assert trainable_right.grad.to_flat_list() == expected_gradient
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    # The scalar loss retains its own one-element gradient (8 bytes) in
    # addition to the trainable parent gradient (16 bytes).
    assert snapshot["autodiff"] == 24


def test_vjp_rejects_workspace_for_non_differentiable_parent_and_releases_it():
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(128)
    trainable = engine.tensor([2.0], (), requires_grad=True)
    frozen = engine.tensor([3.0], ())
    output = add(trainable, frozen)
    original = autograd._NODES[output]
    unwanted = _Float64Workspace.zeros(engine, 1)
    autograd._NODES[output] = autograd._Node(
        original.parents,
        lambda _upstream: (_Float64Workspace.zeros(engine, 1), unwanted),
    )

    with pytest.raises(RuntimeError, match="must return None") as failure:
        output.backward()

    autograd._NODES[output] = original
    assert failure.value.__traceback__ is not None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["autodiff"] == 0
    assert snapshot["pending"] == 0
    with pytest.raises(RuntimeError, match="released"):
        unwanted[0]


def test_dot_vjp_skips_buffer_for_frozen_left_parent():
    engine = TensorEngine(256)
    frozen = engine.tensor([4.0, 5.0], (2,))
    trainable = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    loss = dot(frozen, trainable)

    loss.backward()

    assert frozen.grad is None
    assert trainable.grad.to_flat_list() == [4.0, 5.0]
    assert engine.memory_snapshot()["temporary"] == 0


def test_matmul_vjp_skips_buffer_for_frozen_left_parent():
    engine = TensorEngine(512)
    frozen = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    trainable = engine.tensor(
        [5.0, 6.0, 7.0, 8.0], (2, 2), requires_grad=True
    )
    output = matmul(frozen, trainable)
    seed = engine.tensor([1.0, 1.0, 1.0, 1.0], (2, 2))

    output.backward(seed)

    assert frozen.grad is None
    assert trainable.grad.to_flat_list() == [4.0, 4.0, 6.0, 6.0]
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0


def test_tensor_engine_and_storage_owner_cannot_be_replaced():
    engine = TensorEngine(64)
    original_budget = engine.memory_budget
    original_lock = engine._autograd_lock

    with pytest.raises(AttributeError, match="ownership fields are immutable"):
        engine._memory_budget = MemoryBudget(128)
    with pytest.raises(AttributeError, match="ownership fields are immutable"):
        engine._autograd_lock = object()
    with pytest.raises(AttributeError):
        engine.extra_state = object()

    tensor = engine.tensor([1.0], ())
    allocation = tensor._allocation
    original_storage = allocation.storage
    original_reservation = allocation.reservation

    with pytest.raises(AttributeError, match="ownership fields are immutable"):
        allocation.storage = object()
    with pytest.raises(AttributeError, match="ownership fields are immutable"):
        allocation.engine = TensorEngine(128)
    with pytest.raises(AttributeError, match="ownership fields are immutable"):
        allocation.reservation = None

    assert engine.memory_budget is original_budget
    assert engine._autograd_lock is original_lock
    assert allocation.storage is original_storage
    assert allocation.reservation is original_reservation
    assert tensor.engine is engine
    assert engine.memory_snapshot()["persistent"] == 8


def test_float64_workspace_ownership_fields_cannot_be_replaced():
    engine = TensorEngine(32)
    workspace = _Float64Workspace.from_values(engine, 2, [1.0, 2.0])
    original_engine = workspace._engine
    original_values = workspace._values
    original_reservation = workspace._reservation

    with pytest.raises(AttributeError, match="workspace ownership fields are immutable"):
        workspace._engine = TensorEngine(64)
    with pytest.raises(AttributeError, match="workspace ownership fields are immutable"):
        workspace._values = object()
    with pytest.raises(AttributeError, match="workspace ownership fields are immutable"):
        workspace._reservation = None
    with pytest.raises(AttributeError, match="workspace ownership fields are immutable"):
        workspace._released = True

    assert workspace._engine is original_engine
    assert workspace._values is original_values
    assert workspace._reservation is original_reservation
    assert workspace[1] == 2.0
    assert engine.memory_snapshot()["temporary"] == 16

    workspace.release()
    assert engine.memory_snapshot()["temporary"] == 0

def test_legacy_tensor_path_without_engine_is_explicitly_unbudgeted():
    engine = TensorEngine(8)
    managed = engine.tensor([10.0], ())
    legacy = Tensor.from_flat([2.0, 3.0], (2,), requires_grad=True)

    loss = sum(multiply(legacy, legacy))
    loss.backward()

    assert managed.engine is engine
    assert legacy.engine is None
    assert loss.engine is None
    assert legacy.grad.to_flat_list() == [4.0, 6.0]
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == 8
    assert snapshot["autodiff"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0

@pytest.mark.parametrize(
    "failure_stage",
    ["gradient-copy", "gradient-update", "node-copy", "freed-copy", "freed-add"],
)
def test_registry_publication_failure_is_atomic_and_graph_remains_usable(
    monkeypatch, failure_stage
):
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(256)
    variable = engine.tensor([2.0], (), requires_grad=True)
    squared = multiply(variable, variable)
    loss = sum(squared)
    original_nodes = autograd._NODES
    original_freed = autograd._FREED
    original_gradients = autograd._GRADIENTS

    def fail(*_args, **_kwargs):
        raise MemoryError(f"injected registry publication failure: {failure_stage}")

    with monkeypatch.context() as patch:
        if failure_stage == "gradient-copy":
            patch.setattr(original_gradients, "copy", fail)
        elif failure_stage == "gradient-update":
            patch.setattr(autograd._LockedWeakKeyDictionary, "update", fail)
        elif failure_stage == "node-copy":
            patch.setattr(original_nodes, "copy", fail)
        elif failure_stage == "freed-copy":
            patch.setattr(original_freed, "copy", fail)
        else:
            patch.setattr(autograd._LockedWeakSet, "add", fail)

        with pytest.raises(MemoryError, match="injected registry publication failure"):
            loss.backward()

    assert autograd._NODES is original_nodes
    assert autograd._FREED is original_freed
    assert autograd._GRADIENTS is original_gradients
    assert loss in autograd._NODES
    assert variable.grad is None
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0

    # The failed publication did not poison the graph or registry state.
    loss.backward()
    assert variable.grad.item() == pytest.approx(4.0)
    assert engine.memory_snapshot()["temporary"] == 0
    assert engine.memory_snapshot()["pending"] == 0



def test_concurrent_jvp_and_backward_calls_share_engine_lock_safely():
    from prototypes.rid_v3.autograd import jvp

    engine = TensorEngine(8192)
    variable = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = multiply(variable, variable)
    workers = 8
    rounds = 6
    barrier = Barrier(workers)

    def execute(_):
        barrier.wait()
        observed = []
        for _ in range(rounds):
            tangent = jvp(output, (variable,), (direction,))
            observed.append(tangent.item())
            output.backward(retain_graph=True)
        return observed

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(execute, range(workers)))

    assert all(values == [2.0] * rounds for values in results)
    assert variable.grad.item() == pytest.approx(4.0 * workers * rounds)
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] == 16



def test_jvp_result_storage_is_released_when_tangent_tensor_is_collected():
    import gc
    import weakref

    from prototypes.rid_v3.autograd import jvp

    engine = TensorEngine(512)
    primal = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    direction = engine.tensor([0.25, -0.5], (2,))
    output = multiply(primal, primal)
    baseline = engine.memory_snapshot()["persistent"]

    tangent_output = jvp(output, (primal,), (direction,))
    tangent_reference = weakref.ref(tangent_output)
    assert tangent_output.to_flat_list() == [1.0, -3.0]
    assert engine.memory_snapshot()["persistent"] == baseline + 16
    assert engine.memory_snapshot()["temporary"] == 0

    del tangent_output
    gc.collect()
    assert tangent_reference() is None
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == baseline
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0

def test_mixed_jvp_backward_and_collection_release_storage_under_contention():
    from prototypes.rid_v3.autograd import jvp

    engine = TensorEngine(256)
    variable = engine.tensor([2.0], (), requires_grad=True)
    direction = engine.tensor([0.5], ())
    output = multiply(variable, variable)
    baseline_persistent = engine.memory_snapshot()["persistent"]
    rounds = 48
    barrier = Barrier(3)
    tangent_refs = []

    def run_jvp():
        barrier.wait(timeout=10)
        for index in range(rounds):
            tangent = jvp(output, (variable,), (direction,))
            assert tangent.item() == pytest.approx(2.0)
            tangent_refs.append(weakref.ref(tangent))
            del tangent
            if index % 3 == 0:
                gc.collect()

    def run_backward():
        barrier.wait(timeout=10)
        for _ in range(rounds):
            output.backward(retain_graph=True)

    def collect_concurrently():
        barrier.wait(timeout=10)
        for _ in range(rounds * 2):
            gc.collect()

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(run_jvp),
            executor.submit(run_backward),
            executor.submit(collect_concurrently),
        ]
        for future in futures:
            future.result()

    gc.collect()
    assert len(tangent_refs) == rounds
    assert all(reference() is None for reference in tangent_refs)
    assert variable.grad.item() == pytest.approx(4.0 * rounds)
    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == baseline_persistent
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["autodiff"] == 16
    assert snapshot["total"] == snapshot["persistent"] + snapshot["autodiff"]



def test_concurrent_reservation_and_release_is_balanced():
    budget = MemoryBudget(64)

    def reserve_and_release(_):
        completed = 0
        for _ in range(200):
            try:
                reservation = budget.reserve(8)
            except MemoryError:
                continue
            reservation.release()
            completed += 1
            snapshot = budget.snapshot()
            assert 0 <= snapshot["total"] <= snapshot["limit"]
            assert snapshot["pending"] >= 0
        return completed

    with ThreadPoolExecutor(max_workers=16) as executor:
        completed = list(executor.map(reserve_and_release, range(16)))

    assert builtin_sum(completed) > 0
    snapshot = budget.snapshot()
    assert snapshot["pending"] == 0
    assert snapshot["persistent"] == 0
    assert snapshot["autodiff"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["total"] == 0


def test_concurrent_release_of_one_committed_reservation_is_idempotent():
    budget = MemoryBudget(64)
    reservation = budget.reserve(16)
    reservation.commit(AllocationCategory.PERSISTENT)

    with ThreadPoolExecutor(max_workers=16) as executor:
        list(executor.map(lambda _: reservation.release(), range(64)))

    snapshot = budget.snapshot()
    assert reservation.state == "released"
    assert snapshot["persistent"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == 0


def test_jvp_later_callback_failure_releases_earlier_node_workspaces():
    from prototypes.rid_v3 import autograd

    engine = TensorEngine(256)
    primal = engine.tensor([1.0, -2.0], (2,), requires_grad=True)
    tangent = engine.tensor([0.25, 0.5], (2,))
    first = negate(primal)
    output = negate(first)
    node = autograd._NODES[output]

    def failing_jvp(_parent_tangents):
        raise ArithmeticError("injected later-node JVP failure")

    baseline = engine.memory_snapshot()
    autograd._NODES[output] = autograd._Node(
        node.parents, node.vjp, failing_jvp
    )
    try:
        with pytest.raises(ArithmeticError, match="later-node JVP failure"):
            autograd.jvp(output, (primal,), (tangent,))
    finally:
        autograd._NODES[output] = node

    snapshot = engine.memory_snapshot()
    assert snapshot["persistent"] == baseline["persistent"]
    assert snapshot["autodiff"] == baseline["autodiff"] == 0
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
