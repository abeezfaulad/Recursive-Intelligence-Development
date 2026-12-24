"""Installed-wheel qualification for RID v3 capability expansion."""
import math
from pathlib import Path

import pytest

# The storage-prototype workflow imports this directory as tests.rid_v3,
# which intentionally shadows the installed rid_v3 package. This module is
# copied to tests.qualification_tests by the package workflow, where it runs
# against the clean installed wheel.
if Path(__file__).parent.name == "rid_v3":
    pytest.skip("installed-package-only qualification", allow_module_level=True)

from rid_v3 import (
    DType, TensorEngine, batched_matmul, broadcast_to, broadcast_to_view,
    dot, gather, matmul, multiply, permute_view, slice_tensor, slice_view, sum,
)
from rid_v3.autograd import grad
from rid_v3.custom import custom_op
from rid_v3.nn import Tanh
from rid_v3.transformer import (
    Embedding, LayerNorm, MultiHeadSelfAttention, Softmax, TransformerEncoder,
)


def test_custom_operation_higher_order_vjp_and_fail_closed():
    engine = TensorEngine(1_000_000)

    def derivative(upstream, inputs, output):
        three = engine.tensor([3.0], ())
        value = inputs[0]
        return (multiply(multiply(three, multiply(value, value)), upstream),)

    @custom_op(vjp=derivative, differentiable_vjp=derivative)
    def cube(value):
        return engine.tensor([value.item() ** 3], (), requires_grad=value.requires_grad)

    value = engine.tensor([2.0], (), requires_grad=True)
    first = grad(cube(value), value, create_graph=True)
    second = grad(first, value, create_graph=True)
    assert first.item() == 12.0
    assert second.item() == 12.0

    @custom_op(vjp=lambda upstream, inputs, output: (
        multiply(engine.tensor([2.0], ()), multiply(inputs[0], upstream)),
    ))
    def square(value):
        return engine.tensor([value.item() ** 2], (), requires_grad=value.requires_grad)

    import pytest
    with pytest.raises(RuntimeError, match="no differentiable VJP"):
        grad(square(value), value, create_graph=True)


def test_dot_and_rank_two_matmul_second_derivatives():
    engine = TensorEngine(2_000_000)
    value = engine.tensor([2.0, 3.0], (2,), requires_grad=True)
    first = grad(dot(value, value), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert first.to_flat_list() == [4.0, 6.0]
    assert second.to_flat_list() == [2.0, 2.0]

    left = engine.tensor([1.0, 2.0], (1, 2), requires_grad=True)
    right = engine.tensor([3.0, 4.0], (2, 1))
    product = matmul(left, right)
    first = grad(sum(multiply(product, product)), left, create_graph=True)
    second = grad(sum(first), left, create_graph=True)
    assert first.to_flat_list() == [66.0, 88.0]
    assert second.to_flat_list() == [42.0, 56.0]


def test_batched_matmul_broadcast_second_derivative():
    engine = TensorEngine(2_000_000)
    left = engine.tensor([1.0, 2.0, 2.0, 1.0], (2, 1, 2), requires_grad=True)
    right = engine.tensor([3.0, 4.0], (1, 2, 1))
    product = batched_matmul(left, right)
    first = grad(sum(multiply(product, product)), left, create_graph=True)
    second = grad(sum(first), left, create_graph=True)
    assert first.to_flat_list() == [66.0, 88.0, 60.0, 80.0]
    assert second.to_flat_list() == [42.0, 56.0, 42.0, 56.0]


def test_slice_gather_broadcast_and_permute_second_derivatives():
    engine = TensorEngine(2_000_000)
    value = engine.tensor([1.0, 2.0, 3.0, 4.0], (2, 2), requires_grad=True)
    for select in (slice_view, slice_tensor):
        selected = select(value, (0, slice(None)))
        first = grad(sum(multiply(selected, selected)), value, create_graph=True)
        second = grad(sum(first), value, create_graph=True)
        assert second.to_flat_list() == [2.0, 2.0, 0.0, 0.0]

    gathered = gather(value, [0], axis=0)
    first = grad(sum(multiply(gathered, gathered)), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert second.to_flat_list() == [2.0, 2.0, 0.0, 0.0]

    transposed = permute_view(value, (1, 0))
    first = grad(sum(multiply(transposed, transposed)), value, create_graph=True)
    second = grad(sum(first), value, create_graph=True)
    assert second.to_flat_list() == [2.0, 2.0, 2.0, 2.0]

    base = engine.tensor([2.0, 3.0], (1, 2), requires_grad=True)
    for expand in (broadcast_to_view, broadcast_to):
        expanded = expand(base, (3, 2))
        first = grad(sum(multiply(expanded, expanded)), base, create_graph=True)
        second = grad(sum(first), base, create_graph=True)
        assert second.to_flat_list() == [6.0, 6.0]


def test_tanh_second_derivative():
    engine = TensorEngine(1_000_000)
    value = engine.tensor([0.5], (), requires_grad=True)
    output = Tanh()(value)
    first = grad(output, value, create_graph=True)
    second = grad(first, value, create_graph=True)
    expected_first = 1.0 - math.tanh(0.5) ** 2
    expected_second = -2.0 * math.tanh(0.5) * expected_first
    assert abs(first.item() - expected_first) < 1e-12
    assert abs(second.item() - expected_second) < 1e-12


def test_transformer_modules_forward_and_backward_without_external_runtime():
    engine = TensorEngine(20_000_000)
    ids = engine.tensor([1, 3, 5, 2], (2, 2), dtype=DType.INT64)
    embedding = Embedding(16, 8, engine=engine, seed=7)
    embedded = embedding(ids)
    assert embedded.shape == (2, 2, 8)

    normalized = LayerNorm(8, engine=engine)(embedded)
    probabilities = Softmax()(normalized)
    assert probabilities.shape == normalized.shape

    inputs = engine.tensor(
        [float(index + 1) / 10.0 for index in range(24)],
        (1, 3, 8), requires_grad=True,
    )
    attended = MultiHeadSelfAttention(8, 2, engine=engine, seed=11)(inputs)
    assert attended.shape == inputs.shape
    encoder = TransformerEncoder(
        1, 8, 2, engine=engine, seed=23, feedforward_dim=16,
    )
    output = encoder(inputs)
    assert output.shape == inputs.shape
    sum(multiply(output, output)).backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in encoder.parameters())
