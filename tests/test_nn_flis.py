"""Exact FLIS integration tests for model-state interventions."""
from dataclasses import replace

import numpy as np
import pytest

from rid.nn import (
    LayerState, ModelState, ParameterTensor, RIDModel, compute_state_flis,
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


def test_state_flis_requires_finite_scalar_loss():
    model = RIDModel(1, 1, hidden_dims=(), task="regression")
    with pytest.raises(ValueError, match="finite scalar"):
        compute_state_flis(
            model.export_state(), {}, lambda state: float("nan")
        )
