"""Qualification for transformer masking, position, and dropout features."""
import math
from pathlib import Path

import pytest

if Path(__file__).parent.name == "rid_v3":
    pytest.skip("installed-package-only qualification", allow_module_level=True)

from rid_v3 import DType, TensorEngine, sum
from rid_v3.transformer import (
    Dropout, MultiHeadSelfAttention, PositionalEncoding, TransformerEncoder,
)


def test_positional_encoding_matches_sinusoidal_reference_and_offsets():
    engine = TensorEngine(2_000_000)
    encoding = PositionalEncoding(8, 4, engine=engine)
    inputs = engine.tensor([0.0] * 8, (1, 2, 4))
    result = encoding(inputs, start_position=1)
    values = result.to_flat_list()
    expected = [
        math.sin(1.0), math.cos(1.0), math.sin(0.01), math.cos(0.01),
        math.sin(2.0), math.cos(2.0), math.sin(0.02), math.cos(0.02),
    ]
    assert all(abs(actual - wanted) < 1e-12
               for actual, wanted in zip(values, expected, strict=True))
    with pytest.raises(ValueError, match="max_length"):
        encoding(inputs, start_position=7)


def test_dropout_train_eval_and_seed_reproducibility():
    engine = TensorEngine(2_000_000)
    inputs = engine.tensor([1.0] * 128, (128,))
    first = Dropout(0.5, seed=31)
    second = Dropout(0.5, seed=31)
    first_values = first(inputs).to_flat_list()
    second_values = second(inputs).to_flat_list()
    assert first_values == second_values
    assert set(first_values) <= {0.0, 2.0}
    assert 0.0 in first_values and 2.0 in first_values

    first.eval()
    assert first(inputs) is inputs
    always_drop = Dropout(1.0, seed=1)
    assert always_drop(inputs).to_flat_list() == [0.0] * 128


def test_causal_attention_does_not_depend_on_future_tokens():
    engine = TensorEngine(8_000_000)
    first = engine.tensor(
        [0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.4, 0.3, 0.3, 0.4, 0.1, 0.2],
        (1, 3, 4),
    )
    changed_future = engine.tensor(
        [0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.4, 0.3, 90.0, -80.0, 70.0, -60.0],
        (1, 3, 4),
    )
    attention = MultiHeadSelfAttention(4, 2, engine=engine, seed=5)
    left = attention(first, is_causal=True).to_flat_list()
    right = attention(changed_future, is_causal=True).to_flat_list()
    assert left[:4] == pytest.approx(right[:4], abs=1e-12)


def test_attention_and_padding_masks_are_boolean_and_fail_closed():
    engine = TensorEngine(8_000_000)
    inputs = engine.tensor([0.1 * (i + 1) for i in range(24)], (1, 3, 8))
    attention = MultiHeadSelfAttention(8, 2, engine=engine, seed=9)
    mask = engine.tensor(
        [True, True, False, True, True, False, True, True, True],
        (3, 3), dtype=DType.BOOL,
    )
    padding = engine.tensor([False, False, True], (1, 3), dtype=DType.BOOL)
    result = attention(inputs, attention_mask=mask, key_padding_mask=padding)
    assert result.shape == inputs.shape
    all_hidden = engine.tensor([False] * 9, (3, 3), dtype=DType.BOOL)
    with pytest.raises(ValueError, match="every key"):
        attention(inputs, attention_mask=all_hidden)
    invalid = engine.tensor([1, 0, 1, 1, 1, 1, 1, 1, 1], (3, 3), dtype=DType.INT64)
    with pytest.raises(TypeError, match="BOOL"):
        attention(inputs, attention_mask=invalid)


def test_masked_attention_remains_differentiable():
    engine = TensorEngine(12_000_000)
    inputs = engine.tensor(
        [0.1 * (i + 1) for i in range(24)], (1, 3, 8), requires_grad=True,
    )
    mask = engine.tensor(
        [True, True, False, True, True, True, True, True, True],
        (3, 3), dtype=DType.BOOL,
    )
    attention = MultiHeadSelfAttention(8, 2, engine=engine, seed=17)
    output = attention(inputs, attention_mask=mask, is_causal=True)
    loss = sum(output)
    loss.backward()
    assert inputs.grad is not None


def test_transformer_encoder_integrates_dropout_and_eval_mode():
    engine = TensorEngine(16_000_000)
    inputs = engine.tensor([0.1 * (i + 1) for i in range(24)], (1, 3, 8))
    model = TransformerEncoder(
        1, 8, 2, engine=engine, seed=21, feedforward_dim=16, dropout=0.25,
    )
    trained = model(inputs).to_flat_list()
    model.eval()
    evaluated = model(inputs).to_flat_list()
    assert len(trained) == len(evaluated) == 24
    assert all(math.isfinite(value) for value in trained + evaluated)


def test_masked_attention_supports_graph_building_derivatives():
    from rid_v3.autograd import grad

    engine = TensorEngine(16_000_000)
    inputs = engine.tensor(
        [0.1 * (i + 1) for i in range(16)], (1, 2, 8), requires_grad=True,
    )
    mask = engine.tensor(
        [True, False, True, True], (2, 2), dtype=DType.BOOL,
    )
    attention = MultiHeadSelfAttention(8, 2, engine=engine, seed=27)
    loss = sum(attention(inputs, attention_mask=mask))
    first = grad(loss, inputs, create_graph=True)
    second = grad(sum(first), inputs, create_graph=True)
    assert first.shape == second.shape == inputs.shape
    assert all(math.isfinite(value) for value in first.to_flat_list() + second.to_flat_list())


def test_transformer_encoder_propagates_attention_masks():
    engine = TensorEngine(16_000_000)
    inputs = engine.tensor([0.1 * (i + 1) for i in range(24)], (1, 3, 8))
    mask = engine.tensor(
        [True, True, False, True, True, False, True, True, True],
        (3, 3), dtype=DType.BOOL,
    )
    padding = engine.tensor([False, False, True], (1, 3), dtype=DType.BOOL)
    model = TransformerEncoder(1, 8, 2, engine=engine, seed=33, feedforward_dim=16)
    output = model(
        inputs, attention_mask=mask, key_padding_mask=padding, is_causal=True,
    )
    assert output.shape == inputs.shape


def test_dropout_rejects_non_floating_inputs():
    engine = TensorEngine(1_000_000)
    integer = engine.tensor([1, 2, 3], (3,), dtype=DType.INT64)
    with pytest.raises(TypeError, match="floating-point"):
        Dropout(0.2, seed=1)(integer)
