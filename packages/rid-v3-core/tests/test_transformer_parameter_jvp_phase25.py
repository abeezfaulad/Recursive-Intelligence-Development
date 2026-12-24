"""Phase 25 qualification: trainable-parameter graph JVP and graph lifetime."""

import gc
import math

import pytest

from rid_v3 import DType, TensorEngine, sum
from rid_v3.autograd import grad, jvp
from rid_v3.nn import Linear
from rid_v3.transformer import (
    Dropout, Embedding, LayerNorm, MultiHeadSelfAttention, TransformerEncoder,
)


def _engine():
    return TensorEngine(40_000_000)


def _tensor(engine, values, shape, *, requires_grad=True, dtype=DType.FLOAT64):
    return engine.tensor(values, shape, requires_grad=requires_grad, dtype=dtype)


def _parameter_tangents(engine, parameters, scale=0.07):
    return tuple(
        _tensor(engine, [scale * (index + 1)] * parameter.tensor.numel,
                parameter.tensor.shape)
        for index, parameter in enumerate(parameters)
    )


def _parameter_finite_difference(module, inputs, parameters, tangents, *, epsilon=1e-6, forward=None, reset_generators=None):
    originals = tuple(parameter.tensor for parameter in parameters)

    def evaluate(sign):
        if reset_generators is not None:
            reset_generators()
        for parameter, original, tangent in zip(parameters, originals, tangents, strict=True):
            values = [
                value + sign * epsilon * direction
                for value, direction in zip(
                    original.to_flat_list(), tangent.to_flat_list(), strict=True
                )
            ]
            parameter._tensor = _tensor(
                original.engine, values, original.shape, requires_grad=True,
                dtype=original.dtype,
            )
        return (module(inputs) if forward is None else forward(inputs)).to_flat_list()

    try:
        plus = evaluate(1.0)
        minus = evaluate(-1.0)
    finally:
        for parameter, original in zip(parameters, originals, strict=True):
            parameter._tensor = original
    return [(a - b) / (2.0 * epsilon) for a, b in zip(plus, minus, strict=True)]


def test_linear_parameter_jvp_matches_finite_difference_and_mixed_mode():
    engine = _engine()
    module = Linear(2, 2, engine=engine, seed=101)
    inputs = _tensor(engine, [0.2, -0.4, 0.7, 0.3], (2, 2), requires_grad=False)
    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters)
    output = module(inputs)
    directional = jvp(output, tuple(p.tensor for p in parameters), tangents, create_graph=True)
    numerical = _parameter_finite_difference(module, inputs, parameters, tangents)
    assert directional.to_flat_list() == pytest.approx(numerical, rel=2e-6, abs=2e-8)

    scalar = sum(output)
    weight_gradient = grad(scalar, parameters[0].tensor, create_graph=True)
    mixed = jvp(
        weight_gradient, (parameters[0].tensor,), (tangents[0],), create_graph=True,
    )
    assert all(math.isfinite(value) for value in mixed.to_flat_list())


def test_layer_norm_parameter_jvp_covers_scale_and_shift():
    engine = _engine()
    module = LayerNorm(2, engine=engine, epsilon=1e-5)
    inputs = _tensor(engine, [0.2, -0.7, 1.1, 0.4], (2, 2), requires_grad=False)
    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters, scale=0.03)
    output = module(inputs)
    directional = jvp(output, tuple(p.tensor for p in parameters), tangents, create_graph=True)
    numerical = _parameter_finite_difference(module, inputs, parameters, tangents)
    assert directional.to_flat_list() == pytest.approx(numerical, rel=2e-5, abs=2e-7)


def test_embedding_parameter_jvp_matches_weight_finite_difference():
    engine = _engine()
    module = Embedding(4, 2, engine=engine, seed=17)
    ids = _tensor(engine, [0, 2, 2, 3], (4,), requires_grad=False, dtype=DType.INT64)
    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters)
    output = module(ids)
    directional = jvp(output, tuple(p.tensor for p in parameters), tangents, create_graph=True)
    numerical = _parameter_finite_difference(module, ids, parameters, tangents)
    assert directional.to_flat_list() == pytest.approx(numerical, rel=1e-8, abs=1e-9)


def test_attention_parameter_jvp_with_fixed_attention_and_padding_masks():
    engine = _engine()
    module = MultiHeadSelfAttention(2, 1, engine=engine, seed=29, dropout=0.0).eval()
    inputs = _tensor(engine, [0.2, -0.1, 0.4, 0.7, -0.3, 0.5], (1, 3, 2), requires_grad=False)
    attention_mask = _tensor(
        engine, [True, True, False, True, True, True, False, True, True], (3, 3),
        requires_grad=False, dtype=DType.BOOL,
    )
    padding_mask = _tensor(
        engine, [False, False, True], (1, 3),
        requires_grad=False, dtype=DType.BOOL,
    )
    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters, scale=0.01)
    call = lambda value: module(
        value, attention_mask=attention_mask, key_padding_mask=padding_mask,
    )
    output = call(inputs)
    directional = jvp(
        output, tuple(p.tensor for p in parameters), tangents, create_graph=True,
    )
    numerical = _parameter_finite_difference(module, inputs, parameters, tangents, forward=call)
    assert directional.to_flat_list() == pytest.approx(numerical, rel=5e-5, abs=5e-7)
    assert not attention_mask.requires_grad
    assert not padding_mask.requires_grad
    assert all(math.isfinite(value) for value in directional.to_flat_list())


def test_encoder_all_parameter_direction_matches_end_to_end_finite_difference():
    engine = _engine()
    module = TransformerEncoder(
        1, 2, 1, engine=engine, seed=43, feedforward_dim=3, dropout=0.0,
    ).eval()
    inputs = _tensor(engine, [0.2, -0.1, 0.4, 0.7], (1, 2, 2), requires_grad=False)
    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters, scale=0.002)
    output = module(inputs)
    directional = jvp(output, tuple(p.tensor for p in parameters), tangents, create_graph=True)
    numerical = _parameter_finite_difference(module, inputs, parameters, tangents)
    assert directional.to_flat_list() == pytest.approx(numerical, rel=3e-4, abs=2e-6)


def test_training_dropout_jvp_uses_one_fixed_realized_mask():
    engine = _engine()
    module = Dropout(0.35, seed=71).train()
    values = [0.2, -0.4, 0.7, 1.1, -0.3, 0.5]
    tangent_values = [0.3, 0.2, -0.1, 0.4, 0.6, -0.2]
    inputs = _tensor(engine, values, (2, 3))
    tangent = _tensor(engine, tangent_values, (2, 3))
    state = module._generator.getstate()
    output = module(inputs)
    directional = jvp(output, (inputs,), (tangent,), create_graph=True)

    epsilon = 1e-6
    def evaluate(sign):
        module._generator.setstate(state)
        shifted = _tensor(
            engine,
            [x + sign * epsilon * v for x, v in zip(values, tangent_values, strict=True)],
            (2, 3), requires_grad=False,
        )
        return module(shifted).to_flat_list()

    plus, minus = evaluate(1.0), evaluate(-1.0)
    numerical = [(a - b) / (2.0 * epsilon) for a, b in zip(plus, minus, strict=True)]
    assert directional.to_flat_list() == pytest.approx(numerical, rel=1e-8, abs=1e-9)


def test_repeated_higher_order_encoder_steps_keep_gradients_finite_and_isolated():
    engine = _engine()
    module = TransformerEncoder(
        1, 2, 1, engine=engine, seed=83, feedforward_dim=3, dropout=0.0,
    ).eval()
    inputs = _tensor(engine, [0.2, -0.1, 0.4, 0.7], (1, 2, 2))
    tangent = _tensor(engine, [0.1, 0.2, -0.3, 0.4], (1, 2, 2))
    parameters = module.parameters()
    parameter_tangent = _parameter_tangents(engine, parameters, scale=0.001)

    for _ in range(4):
        module.zero_grad()
        output = module(inputs)
        loss = sum(output)
        first = grad(loss, parameters[0].tensor, create_graph=True)
        second = jvp(first, (parameters[0].tensor,), (parameter_tangent[0],), create_graph=True)
        input_direction = jvp(output, (inputs,), (tangent,), create_graph=True)
        assert all(math.isfinite(value) for value in first.to_flat_list())
        assert all(math.isfinite(value) for value in second.to_flat_list())
        assert all(math.isfinite(value) for value in input_direction.to_flat_list())
        del output, loss, first, second, input_direction
        gc.collect()


def test_training_encoder_parameter_jvp_replays_all_dropout_realizations():
    engine = _engine()
    module = TransformerEncoder(
        1, 2, 1, engine=engine, seed=97, feedforward_dim=3, dropout=0.2,
    ).train()
    inputs = _tensor(engine, [0.2, -0.1, 0.4, 0.7], (1, 2, 2), requires_grad=False)
    dropouts = tuple(layer for layer in module.modules() if isinstance(layer, Dropout))
    states = tuple(layer._generator.getstate() for layer in dropouts)

    def reset_generators():
        for layer, state in zip(dropouts, states, strict=True):
            layer._generator.setstate(state)

    parameters = module.parameters()
    tangents = _parameter_tangents(engine, parameters, scale=0.001)
    output = module(inputs)
    directional = jvp(output, tuple(p.tensor for p in parameters), tangents, create_graph=True)
    numerical = _parameter_finite_difference(
        module, inputs, parameters, tangents, reset_generators=reset_generators,
    )
    assert directional.to_flat_list() == pytest.approx(numerical, rel=4e-4, abs=3e-6)
