""""Failure-atomicity tests for JVP tangent workspace setup."""

import pytest

from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.linalg import matmul
from prototypes.rid_v3.ops import add
from prototypes.rid_v3.tensor import Tensor, TensorEngine


def test_jvp_releases_earlier_tangent_when_later_workspace_admission_fails():
    # Five one-element float64 tensors consume 40 bytes. The 48-byte engine
    # budget leaves room for exactly one 8-byte tangent workspace.
    engine = TensorEngine(48)
    left = engine.tensor([2.0], (), requires_grad=True)
    right = engine.tensor([3.0], (), requires_grad=True)
    left_tangent = engine.tensor([5.0], ())
    right_tangent = engine.tensor([7.0], ())
    output = add(left, right)

    before = engine.memory_snapshot()
    assert before["persistent"] == 40
    assert before["temporary"] == 0

    with pytest.raises(MemoryError, match="budget exceeded"):
        jvp(output, (left, right), (left_tangent, right_tangent))

    after = engine.memory_snapshot()
    assert after["persistent"] == before["persistent"]
    assert after["temporary"] == 0
    assert after["pending"] == 0
    assert after["total"] == after["persistent"]


def test_jvp_releases_tangent_when_duplicate_primal_is_rejected():
    engine = TensorEngine(64)
    primal = engine.tensor([2.0], (), requires_grad=True)
    tangent = engine.tensor([5.0], ())
    output = add(primal, primal)

    before = engine.memory_snapshot()
    assert before["temporary"] == 0

    with pytest.raises(ValueError, match="duplicate primal"):
        jvp(output, (primal, primal), (tangent, tangent))

    after = engine.memory_snapshot()
    assert after["persistent"] == before["persistent"]
    assert after["temporary"] == 0
    assert after["pending"] == 0
    assert after["total"] == after["persistent"]


def test_batched_matmul_jvp_writes_directly_into_budgeted_workspace():
    engine = TensorEngine(1024)
    left = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    right = engine.tensor([5.0, 7.0], (2, 1), requires_grad=True)
    left_tangent = engine.tensor([11.0, 13.0], (1, 2))
    right_tangent = engine.tensor([17.0, 19.0], (2, 1))
    output = matmul(left, right)

    tangent = jvp(
        output,
        (left, right),
        (left_tangent, right_tangent),
    )

    # d(A @ B) = dA @ B + A @ dB = 237 for these inputs.
    assert tangent.shape == (1, 1)
    assert tangent.to_flat_list() == [237.0]
    snapshot = engine.memory_snapshot()
    assert snapshot["temporary"] == 0
    assert snapshot["pending"] == 0
    assert snapshot["total"] == snapshot["persistent"]


def test_batched_matmul_jvp_releases_tangent_when_output_workspace_admission_fails():
    # Persistent operands and output use 72 bytes. JVP first reserves 32 bytes
    # for its two input tangents; the additional 8-byte matmul output workspace
    # must fail admission under this exact budget.
    engine = TensorEngine(104)
    left = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    right = engine.tensor([5.0, 7.0], (2, 1), requires_grad=True)
    left_tangent = engine.tensor([11.0, 13.0], (1, 2))
    right_tangent = engine.tensor([17.0, 19.0], (2, 1))
    output = matmul(left, right)

    before = engine.memory_snapshot()
    assert before["persistent"] == 72
    assert before["temporary"] == 0

    with pytest.raises(MemoryError, match="budget exceeded"):
        jvp(output, (left, right), (left_tangent, right_tangent))

    after = engine.memory_snapshot()
    assert after["persistent"] == before["persistent"]
    assert after["temporary"] == 0
    assert after["pending"] == 0
    assert after["total"] == after["persistent"]


def test_batched_matmul_jvp_releases_output_workspace_when_tangent_computation_fails(
    monkeypatch,
):
    engine = TensorEngine(1024)
    left = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    right = engine.tensor([5.0, 7.0], (2, 1), requires_grad=True)
    left_tangent = engine.tensor([11.0, 13.0], (1, 2))
    right_tangent = engine.tensor([17.0, 19.0], (2, 1))
    output = matmul(left, right)
    before = engine.memory_snapshot()

    original_read_flat = Tensor._read_flat

    def fail_while_reading_left_primal(self, index):
        if self is left:
            raise RuntimeError("injected matmul JVP computation failure")
        return original_read_flat(self, index)

    monkeypatch.setattr(Tensor, "_read_flat", fail_while_reading_left_primal)
    with pytest.raises(RuntimeError, match="injected matmul JVP computation failure"):
        jvp(output, (left, right), (left_tangent, right_tangent))

    failed = engine.memory_snapshot()
    assert failed["persistent"] == before["persistent"]
    assert failed["temporary"] == 0
    assert failed["pending"] == 0
    assert failed["total"] == failed["persistent"]

    monkeypatch.setattr(Tensor, "_read_flat", original_read_flat)
    tangent = jvp(output, (left, right), (left_tangent, right_tangent))
    assert tangent.to_flat_list() == [237.0]

    recovered = engine.memory_snapshot()
    assert recovered["temporary"] == 0
    assert recovered["pending"] == 0
    assert recovered["total"] == recovered["persistent"]
