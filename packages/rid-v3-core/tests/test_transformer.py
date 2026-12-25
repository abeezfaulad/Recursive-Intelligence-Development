import pytest
import math

from rid_v3 import DType, TensorEngine, sum, multiply
from rid_v3.transformer import (
    Embedding, LayerNorm, MultiHeadSelfAttention, Softmax, TransformerEncoder,
)


def test_softmax_is_normalized_on_last_axis():
    engine = TensorEngine(1_000_000)
    values = engine.tensor([1.0, 2.0, 3.0, -1.0, 0.0, 1.0], (2, 3))
    result = Softmax()(values)
    flat = result.to_flat_list()
    assert abs(sum(result, axis=-1).to_flat_list()[0] - 1.0) < 1e-12
    assert abs(sum(result, axis=-1).to_flat_list()[1] - 1.0) < 1e-12
    assert all(0.0 < value < 1.0 for value in flat)


def test_embedding_and_layer_norm_shapes_and_gradients():
    engine = TensorEngine(2_000_000)
    embedding = Embedding(16, 4, engine=engine, seed=7)
    ids = engine.tensor([1, 3, 5, 2], (2, 2), dtype=DType.INT64)
    embedded = embedding(ids)
    assert embedded.shape == (2, 2, 4)

    norm = LayerNorm(4, engine=engine)
    normalized = norm(embedded)
    assert normalized.shape == embedded.shape
    loss = sum(multiply(normalized, normalized))
    loss.backward()
    assert embedding.weight.grad is not None
    assert norm.weight.grad is not None
    assert norm.bias.grad is not None


def test_native_multihead_attention_and_encoder_backward():
    engine = TensorEngine(20_000_000)
    inputs = engine.tensor(
        [float(index + 1) / 10.0 for index in range(24)],
        (1, 3, 8), requires_grad=True,
    )
    attention = MultiHeadSelfAttention(8, 2, engine=engine, seed=11)
    attended = attention(inputs)
    assert attended.shape == inputs.shape
    assert all(math.isfinite(value) for value in attended.to_flat_list())

    encoder = TransformerEncoder(
        1, 8, 2, engine=engine, seed=23, feedforward_dim=16,
    )
    output = encoder(inputs)
    assert output.shape == inputs.shape
    loss = sum(multiply(output, output))
    loss.backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in encoder.parameters())



def test_native_transformer_decoder_cross_attention_and_backward():
    from rid_v3.transformer import (
        MultiHeadCrossAttention, TransformerDecoder, TransformerDecoderLayer,
    )

    engine = TensorEngine(40_000_000)
    target = engine.tensor(
        [float(index + 1) / 20.0 for index in range(24)],
        (1, 3, 8), requires_grad=True,
    )
    memory = engine.tensor(
        [float(index + 1) / 30.0 for index in range(32)],
        (1, 4, 8), requires_grad=True,
    )
    cross = MultiHeadCrossAttention(8, 2, engine=engine, seed=31)
    crossed = cross(target, memory)
    assert crossed.shape == target.shape
    assert all(math.isfinite(value) for value in crossed.to_flat_list())

    decoder = TransformerDecoder(
        2, 8, 2, engine=engine, seed=41, feedforward_dim=16,
    )
    output = decoder(target, memory)
    assert output.shape == target.shape
    loss = sum(multiply(output, output))
    loss.backward()
    assert target.grad is not None
    assert memory.grad is not None
    assert all(parameter.grad is not None for parameter in decoder.parameters())


def test_transformer_decoder_rejects_incompatible_memory_and_masks():
    from rid_v3.transformer import MultiHeadCrossAttention

    engine = TensorEngine(4_000_000)
    layer = MultiHeadCrossAttention(4, 2, engine=engine, seed=5)
    target = engine.tensor([0.1] * 8, (1, 2, 4))
    memory = engine.tensor([0.2] * 12, (1, 3, 4))
    with pytest.raises(ValueError, match="batch dimensions"):
        layer(target, engine.tensor([0.2] * 12, (2, 3, 4)))
    wrong_mask = engine.tensor([False, True], (1, 2), dtype=DType.BOOL)
    with pytest.raises(ValueError, match="memory_padding_mask"):
        layer(target, memory, memory_padding_mask=wrong_mask)
