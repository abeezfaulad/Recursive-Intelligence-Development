"""Failure-atomicity tests for JVP tangent workspace setup."""

import pytest

from prototypes.rid_v3.autograd import jvp
from prototypes.rid_v3.ops import add
from prototypes.rid_v3.tensor import TensorEngine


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
