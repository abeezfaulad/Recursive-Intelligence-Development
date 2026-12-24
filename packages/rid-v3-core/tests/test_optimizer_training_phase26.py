"""Phase 26: end-to-end optimizer and unrolled-training qualification."""
from __future__ import annotations

import gc
import math

import pytest

from rid_v3 import TensorEngine, mean, multiply, subtract
from rid_v3.autograd import grad
from rid_v3.nn import Parameter
from rid_v3.optim import Adam, SGD


def _engine():
    return TensorEngine(64 * 1024 * 1024)


def _parameter(engine, value):
    return Parameter(engine.tensor([value], (), requires_grad=False))


def _loss(parameter, target):
    difference = subtract(
        parameter.tensor,
        parameter.tensor.engine.tensor([target], (), dtype=parameter.tensor.dtype),
    )
    return mean(multiply(difference, difference))


def _unroll_sgd(initial, target, learning_rate, steps):
    engine = _engine()
    parameter = _parameter(engine, initial)
    optimizer = SGD((parameter,), learning_rate)
    for _ in range(steps):
        optimizer.differentiable_step(_loss(parameter, target))
    return _loss(parameter, target).to_flat_list()[0]


def test_sgd_parameter_update_matches_analytic_gradient():
    engine = _engine()
    parameter = _parameter(engine, 2.0)
    loss = _loss(parameter, 3.0)
    loss.backward()
    assert parameter.grad.to_flat_list() == pytest.approx([-2.0])
    SGD((parameter,), 0.1).step()
    assert parameter.tensor.to_flat_list() == pytest.approx([2.2])


def test_adam_first_and_second_moment_state_and_bias_correction():
    engine = _engine()
    parameter = _parameter(engine, 2.0)
    optimizer = Adam((parameter,), learning_rate=0.1, beta1=0.8, beta2=0.9)
    _loss(parameter, 3.0).backward()
    optimizer.step()
    assert optimizer.step_count == 1
    key = id(parameter)
    assert optimizer._first_moment[key] == pytest.approx([-0.4])
    assert optimizer._second_moment[key] == pytest.approx([0.4])
    assert parameter.tensor.to_flat_list()[0] == pytest.approx(2.1, abs=2e-7)


@pytest.mark.parametrize("optimizer_type", [SGD, Adam])
def test_optimizer_training_loop_reduces_loss(optimizer_type):
    engine = _engine()
    parameter = _parameter(engine, -1.5)
    optimizer = optimizer_type((parameter,), learning_rate=0.08)
    initial = _loss(parameter, 2.0).to_flat_list()[0]
    for _ in range(80):
        optimizer.zero_grad()
        _loss(parameter, 2.0).backward()
        optimizer.step()
    final = _loss(parameter, 2.0).to_flat_list()[0]
    assert final < initial * 1e-3


def test_unrolled_sgd_preserves_second_order_derivatives_across_steps():
    engine = _engine()
    parameter = _parameter(engine, 0.35)
    initial_tensor = parameter.tensor
    optimizer = SGD((parameter,), 0.12)
    optimizer.differentiable_step(_loss(parameter, 1.4))
    optimizer.differentiable_step(_loss(parameter, 1.4))
    final_loss = _loss(parameter, 1.4)
    first = grad(final_loss, initial_tensor, create_graph=True, retain_graph=True)
    second = grad(first, initial_tensor)
    assert math.isfinite(first.to_flat_list()[0])
    assert math.isfinite(second.to_flat_list()[0])
    assert abs(second.to_flat_list()[0]) > 1e-8


def test_unrolled_sgd_outer_derivative_matches_finite_difference():
    initial, target, rate, steps = 0.35, 1.4, 0.12, 3
    engine = _engine()
    parameter = _parameter(engine, initial)
    initial_tensor = parameter.tensor
    optimizer = SGD((parameter,), rate)
    for _ in range(steps):
        optimizer.differentiable_step(_loss(parameter, target))
    derivative = grad(_loss(parameter, target), initial_tensor).to_flat_list()[0]
    epsilon = 1e-5
    numerical = (
        _unroll_sgd(initial + epsilon, target, rate, steps)
        - _unroll_sgd(initial - epsilon, target, rate, steps)
    ) / (2.0 * epsilon)
    assert derivative == pytest.approx(numerical, rel=2e-5, abs=2e-7)


def test_unrolled_adam_keeps_moments_and_higher_order_graph_connected():
    engine = _engine()
    parameter = _parameter(engine, 0.4)
    initial_tensor = parameter.tensor
    optimizer = Adam((parameter,), learning_rate=0.04)
    optimizer.differentiable_step(_loss(parameter, 1.2))
    optimizer.differentiable_step(_loss(parameter, 1.2))
    assert optimizer.step_count == 2
    assert len(optimizer._graph_first_moment) == 1
    assert len(optimizer._graph_second_moment) == 1
    outer = grad(_loss(parameter, 1.2), initial_tensor, create_graph=True, retain_graph=True)
    curvature = grad(outer, initial_tensor)
    assert math.isfinite(outer.to_flat_list()[0])
    assert math.isfinite(curvature.to_flat_list()[0])


def test_differentiable_step_validates_scalar_loss_before_parameter_publish():
    engine = _engine()
    parameter = _parameter(engine, 0.5)
    optimizer = SGD((parameter,), 0.1)
    before = parameter.tensor
    with pytest.raises(ValueError, match="scalar loss"):
        optimizer.differentiable_step(engine.tensor([1.0, 2.0], (2,)))
    assert parameter.tensor is before


def test_detach_graph_truncates_unrolled_parameter_history():
    engine = _engine()
    parameter = _parameter(engine, 0.5)
    old_leaf = parameter.tensor
    optimizer = SGD((parameter,), 0.1)
    optimizer.differentiable_step(_loss(parameter, 1.0))
    value_before = parameter.tensor.to_flat_list()
    optimizer.detach_graph()
    assert parameter.tensor is not old_leaf
    assert parameter.tensor.requires_grad
    assert parameter.tensor.to_flat_list() == pytest.approx(value_before)
    with pytest.raises(RuntimeError, match="unused"):
        grad(_loss(parameter, 1.0), old_leaf)


def test_repeated_eager_steps_release_graphs_and_keep_memory_bounded():
    engine = _engine()
    parameter = _parameter(engine, -0.75)
    optimizer = SGD((parameter,), 0.02)
    for _ in range(30):
        optimizer.zero_grad()
        loss = _loss(parameter, 1.0)
        loss.backward()
        optimizer.step()
        del loss
        gc.collect()
    snapshot = engine.memory_snapshot()
    assert snapshot["used_bytes"] < 8 * 1024 * 1024
    assert math.isfinite(parameter.tensor.to_flat_list()[0])
