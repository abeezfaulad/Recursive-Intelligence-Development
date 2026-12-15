"""Independent failure-atomicity and allocation-lifetime audit for RID v3.

The checks inspect public engine accounting and observable tensor/autograd
behavior. They intentionally add tests only; production implementation stays
untouched.
"""
import gc
import weakref

import pytest

from prototypes.rid_v3.ops import multiply, permute_view, slice_view, sum
from prototypes.rid_v3.tensor import Tensor, TensorEngine, _Float64Workspace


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
