"""Exact FLIS integration tests for model-state interventions."""
from dataclasses import replace

import numpy as np
import pytest

from rid.nn import (
    LayerState, ParameterTensor, RIDModel, compute_state_flis,
)


def _shift_parameter(state, *, field, amount):
    layer = state.layers[0]
    target = layer.weight if field == "weight" else layer.bias
    values = np.frombuffer(target.data, dtype=target.dtype).reshape(target.shape).copy()
    values.flat[0] += amount
    changed = ParameterTensor(target.shape, target.dtype, values.tobytes())
    updated = LayerState(
        weight=changed if field == "weight" else layer.weight,
        bias=changed if field == "bias" else layer.bias,
    )
    layers = list(state.layers)
    layers[0] = updated
    return replace(state, layers=tuple(layers))


def test_state_flis_evaluates_every_coalition_from_one_base_state():
    model = RIDModel(1, 1, hidden_dims=(), task="regression", seed=4)
    base = model.export_state()
    X = np.array([[0.5], [1.0], [1.5]])
    y = np.array([[0.2], [0.3], [0.4]])

    def loss(state):
        model.load_state(state)
        return model.evaluate(X, y)["mse"]

    result = compute_state_flis(
        base,
        {
            "weight_shift": lambda state: _shift_parameter(
                state, field="weight", amount=0.2
            ),
            "bias_shift": lambda state: _shift_parameter(
                state, field="bias", amount=-0.1
            ),
        },
        loss,
    )
    assert result.interventions == ("weight_shift", "bias_shift")
    assert len(result.improvements) == 4
    assert frozenset({"weight_shift", "bias_shift"}) in result.interactions
    # Evaluator callbacks may mutate their own model instance; restore it here.
    model.load_state(base)
    assert model.export_state().fingerprint == base.fingerprint


def test_state_flis_rejects_non_model_state_and_bad_intervention():
    model = RIDModel(1, 1, hidden_dims=(), task="regression")
    base = model.export_state()
    with pytest.raises(TypeError, match="return a ModelState"):
        compute_state_flis(base, {"bad": lambda state: None}, lambda state: 0.0)


def test_state_flis_guards_exponential_evaluation_budget():
    model = RIDModel(1, 1, hidden_dims=(), task="regression")
    base = model.export_state()
    interventions = {str(i): (lambda state: state) for i in range(4)}
    with pytest.raises(ValueError, match="16 coalition evaluations"):
        compute_state_flis(
            base, interventions, lambda state: 0.0, max_interventions=3
        )




def _affine_first_weight(state, *, scale, offset):
    layer = state.layers[0]
    target = layer.weight
    values = np.frombuffer(target.data, dtype=target.dtype).reshape(target.shape).copy()
    values.flat[0] = values.flat[0] * scale + offset
    changed = ParameterTensor(target.shape, target.dtype, values.tobytes())
    updated = LayerState(weight=changed, bias=layer.bias)
    layers = list(state.layers)
    layers[0] = updated
    return replace(state, layers=tuple(layers))


def test_state_flis_records_mapping_order_for_noncommuting_interventions():
    model = RIDModel(1, 1, hidden_dims=(), task="regression", seed=7)
    base = model.export_state()
    base_weight = float(
        np.frombuffer(base.layers[0].weight.data, dtype=base.layers[0].weight.dtype)[0]
    )

    scale = lambda state: _affine_first_weight(state, scale=2.0, offset=0.0)
    shift = lambda state: _affine_first_weight(state, scale=1.0, offset=1.0)

    def weight_loss(state):
        return float(
            np.frombuffer(
                state.layers[0].weight.data,
                dtype=state.layers[0].weight.dtype,
            )[0]
        )

    scale_then_shift = {"scale": scale, "shift": shift}
    shift_then_scale = {"shift": shift, "scale": scale}
    first = compute_state_flis(base, scale_then_shift, weight_loss)
    repeated = compute_state_flis(base, scale_then_shift, weight_loss)
    reversed_order = compute_state_flis(base, shift_then_scale, weight_loss)
    full = frozenset({"scale", "shift"})

    assert first.interventions == ("scale", "shift")
    assert reversed_order.interventions == ("shift", "scale")
    assert first.interactions == repeated.interactions
    # The coalition is evaluated by applying every included operation in the
    # mapping's order: scale then shift gives 2*w+1, while shift then scale
    # gives 2*w+2. These interventions therefore do not commute.
    assert first.baseline_loss - first.improvements[full] == pytest.approx(
        2.0 * base_weight + 1.0
    )
    assert reversed_order.baseline_loss - reversed_order.improvements[full] == pytest.approx(
        2.0 * base_weight + 2.0
    )
    # The immutable base snapshot is not modified by either evaluation.
    assert model.export_state().fingerprint == base.fingerprint

def test_state_flis_requires_finite_scalar_loss():
    model = RIDModel(1, 1, hidden_dims=(), task="regression")
    with pytest.raises(ValueError, match="finite scalar"):
        compute_state_flis(
            model.export_state(), {}, lambda state: float("nan")
        )
