import math

import pytest

from rid_v3 import DType, TensorEngine, add, batched_matmul, multiply, permute, reshape, sum
from rid_v3.autograd import grad, jvp
from rid_v3.nn import ReLU, Tanh
from rid_v3.transformer import (
    Embedding, LayerNorm, LogSoftmax, MultiHeadSelfAttention, Softmax,
    TransformerEncoder, TransformerEncoderLayer,
)


def _engine():
    return TensorEngine(20_000_000)


def _tensor(engine, values, shape, *, requires_grad=True, dtype=DType.FLOAT64):
    return engine.tensor(values, shape, requires_grad=requires_grad, dtype=dtype)


def _finite_difference(module, engine, values, tangent, shape, epsilon=1e-6):
    plus = _tensor(
        engine, [x + epsilon * v for x, v in zip(values, tangent, strict=True)],
        shape, requires_grad=False,
    )
    minus = _tensor(
        engine, [x - epsilon * v for x, v in zip(values, tangent, strict=True)],
        shape, requires_grad=False,
    )
    return [
        (a - b) / (2.0 * epsilon)
        for a, b in zip(module(plus).to_flat_list(), module(minus).to_flat_list(), strict=True)
    ]


def test_softmax_graph_jvp_matches_closed_form_and_finite_difference():
    engine = _engine()
    x = _tensor(engine, [0.2, -0.4, 1.1], (3,))
    tangent = _tensor(engine, [0.7, -0.2, 0.5], (3,))
    module = Softmax()
    output = module(x)
    directional = jvp(output, (x,), (tangent,), create_graph=True)
    probabilities = output.to_flat_list()
    weighted_tangent = math.fsum(
        p * v for p, v in zip(probabilities, tangent.to_flat_list(), strict=True)
    )
    expected = [
        p * (v - weighted_tangent)
        for p, v in zip(probabilities, tangent.to_flat_list(), strict=True)
    ]
    assert directional.to_flat_list() == pytest.approx(expected, rel=1e-9)
    numerical = _finite_difference(module, engine, [0.2, -0.4, 1.1], [0.7, -0.2, 0.5], (3,))
    assert directional.to_flat_list() == pytest.approx(numerical, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize(
    ("module", "values", "tangent", "expected"),
    [
        (Tanh(), [-0.4, 0.2, 0.8], [0.5, -1.2, 0.3],
         [0.5 * (1 - math.tanh(-0.4)**2),
          -1.2 * (1 - math.tanh(0.2)**2),
          0.3 * (1 - math.tanh(0.8)**2)]),
        (ReLU(), [-0.4, 0.2, 0.8], [0.5, -1.2, 0.3], [0.0, -1.2, 0.3]),
    ],
)
def test_activation_graph_jvp_analytical_finite_difference_and_reverse(module, values, tangent, expected):
    engine = _engine()
    x = _tensor(engine, values, (3,))
    v = _tensor(engine, tangent, (3,))
    y = module(x)
    dy = jvp(y, (x,), (v,), create_graph=True)
    assert dy.to_flat_list() == pytest.approx(expected, rel=1e-9)
    numerical = _finite_difference(module, engine, values, tangent, (3,))
    assert dy.to_flat_list() == pytest.approx(numerical, rel=1e-6, abs=1e-8)
    scalar = sum(y)
    reverse = grad(scalar, x, create_graph=True)
    expected_reverse = (
        [1.0 if value > 0.0 else 0.0 for value in values]
        if isinstance(module, ReLU)
        else [1 - math.tanh(value)**2 for value in values]
    )
    assert reverse.to_flat_list() == pytest.approx(expected_reverse, rel=1e-8)


def test_layer_norm_graph_jvp_finite_difference_and_mixed_mode():
    engine = _engine()
    module = LayerNorm(3, engine=engine, epsilon=1e-5)
    x_values = [0.2, -0.5, 1.3, 0.7, 0.1, -0.8]
    tangent_values = [0.3, -0.2, 0.9, -0.4, 0.6, 0.2]
    x = _tensor(engine, x_values, (2, 3))
    tangent = _tensor(engine, tangent_values, (2, 3))
    output = module(x)
    directional = jvp(output, (x,), (tangent,), create_graph=True)
    numerical = _finite_difference(module, engine, x_values, tangent_values, (2, 3))
    assert directional.to_flat_list() == pytest.approx(numerical, rel=2e-5, abs=2e-7)

    # Reverse-over-forward and forward-over-reverse on a smooth scalar probe.
    weights = _tensor(engine, [0.2, -0.7, 1.1, -0.3, 0.8, 0.4], (2, 3), requires_grad=False)
    scalar = sum(multiply(output, weights))
    reverse_gradient = grad(scalar, x, create_graph=True)
    forward_over_reverse = jvp(reverse_gradient, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in forward_over_reverse.to_flat_list())
    reverse_over_forward = grad(sum(multiply(directional, weights)), x, create_graph=True)
    assert all(math.isfinite(value) for value in reverse_over_forward.to_flat_list())


def test_embedding_graph_jvp_gathers_weight_tangent_and_reverse_gradient():
    engine = _engine()
    module = Embedding(5, 2, engine=engine, seed=19)
    ids = _tensor(engine, [1, 3, 1], (3,), requires_grad=False, dtype=DType.INT64)
    weight_tangent = _tensor(
        engine, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        (5, 2), requires_grad=True,
    )
    output = module(ids)
    directional = jvp(
        output, (module.weight.tensor,), (weight_tangent,), create_graph=True,
    )
    assert directional.to_flat_list() == pytest.approx(
        [0.3, 0.4, 0.7, 0.8, 0.3, 0.4]
    )
    scalar = sum(output)
    reverse = grad(scalar, module.weight.tensor, create_graph=True)
    assert reverse.to_flat_list() == pytest.approx(
        [0., 0., 2., 2., 0., 0., 1., 1., 0., 0.]
    )



def test_attention_intermediate_graph_jvps_remain_finite():
    engine = _engine()
    module = MultiHeadSelfAttention(2, 1, engine=engine, seed=31, dropout=0.0)
    module.eval()
    x = _tensor(engine, [0.2, -0.1, 0.4, 0.7, -0.3, 0.5], (1, 3, 2))
    tangent = _tensor(engine, [0.3, 0.2, -0.4, 0.1, 0.6, -0.2], (1, 3, 2))
    q = module.query(x)
    k = module.key(x)
    v = module.value(x)
    dq = jvp(q, (x,), (tangent,), create_graph=True)
    dk = jvp(k, (x,), (tangent,), create_graph=True)
    dv = jvp(v, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dq.to_flat_list())
    assert all(math.isfinite(value) for value in dk.to_flat_list())
    assert all(math.isfinite(value) for value in dv.to_flat_list())
    qh = permute(reshape(q, (1, 3, 1, 2)), (0, 2, 1, 3))
    kh = permute(reshape(k, (1, 3, 1, 2)), (0, 2, 1, 3))
    vh = permute(reshape(v, (1, 3, 1, 2)), (0, 2, 1, 3))
    scores = batched_matmul(qh, permute(kh, (0, 1, 3, 2)))
    dscores = jvp(scores, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dscores.to_flat_list())
    probabilities = module.softmax(scores)
    dprobabilities = jvp(probabilities, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dprobabilities.to_flat_list())
    attended = batched_matmul(probabilities, vh)
    dattended = jvp(attended, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dattended.to_flat_list())
    merged = reshape(permute(attended, (0, 2, 1, 3)), (1, 3, 2))
    dmerged = jvp(merged, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dmerged.to_flat_list())
    projected = module.output(merged)
    dprojected = jvp(projected, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in dprojected.to_flat_list())


def test_log_softmax_graph_jvp_is_stable_analytical_and_finite_difference():
    engine = _engine()
    module = LogSoftmax()
    values = [1000.2, 999.6, 1001.1]
    tangent_values = [0.7, -0.2, 0.5]
    x = _tensor(engine, values, (3,))
    tangent = _tensor(engine, tangent_values, (3,))
    output = module(x)
    directional = jvp(output, (x,), (tangent,), create_graph=True)
    probabilities = Softmax()(x).to_flat_list()
    weighted_tangent = math.fsum(
        p * v for p, v in zip(probabilities, tangent_values, strict=True)
    )
    expected = [v - weighted_tangent for v in tangent_values]
    assert all(math.isfinite(value) for value in output.to_flat_list())
    assert directional.to_flat_list() == pytest.approx(expected, rel=1e-9)
    numerical = _finite_difference(module, engine, values, tangent_values, (3,))
    assert directional.to_flat_list() == pytest.approx(numerical, rel=1e-6, abs=1e-8)


def test_attention_graph_jvp_masked_and_unmasked_paths_match_finite_difference():
    engine = _engine()
    module = MultiHeadSelfAttention(2, 1, engine=engine, seed=31, dropout=0.0)
    module.eval()
    values = [0.2, -0.1, 0.4, 0.7, -0.3, 0.5]
    tangent_values = [0.3, 0.2, -0.4, 0.1, 0.6, -0.2]
    x = _tensor(engine, values, (1, 3, 2))
    tangent = _tensor(engine, tangent_values, (1, 3, 2))
    for causal in (False, True):
        output = module(x, is_causal=causal)
        directional = jvp(output, (x,), (tangent,), create_graph=True)
        numerical = _finite_difference(
            lambda value: module(value, is_causal=causal),
            engine, values, tangent_values, (1, 3, 2),
        )
        assert directional.to_flat_list() == pytest.approx(numerical, rel=4e-5, abs=3e-7)
        assert all(math.isfinite(v) for v in directional.to_flat_list())


def test_transformer_encoder_layer_graph_jvp_and_reverse_mode():
    engine = _engine()
    layer = TransformerEncoderLayer(
        2, 1, engine=engine, seed=47, feedforward_dim=3, dropout=0.0,
    )
    layer.eval()
    values = [0.2, -0.1, 0.4, 0.7]
    tangent_values = [0.3, 0.2, -0.4, 0.1]
    x = _tensor(engine, values, (1, 2, 2))
    tangent = _tensor(engine, tangent_values, (1, 2, 2))
    output = layer(x)
    directional = jvp(output, (x,), (tangent,), create_graph=True)
    numerical = _finite_difference(layer, engine, values, tangent_values, (1, 2, 2))
    assert directional.to_flat_list() == pytest.approx(numerical, rel=8e-5, abs=5e-7)
    scalar = sum(output)
    reverse = grad(scalar, x, create_graph=True)
    assert all(math.isfinite(value) for value in reverse.to_flat_list())
    mixed = jvp(reverse, (x,), (tangent,), create_graph=True)
    assert all(math.isfinite(value) for value in mixed.to_flat_list())

def test_transformer_encoder_stack_graph_jvp_and_finite_difference():
    engine = _engine()
    encoder = TransformerEncoder(
        2, 2, 1, engine=engine, seed=59, feedforward_dim=3, dropout=0.0,
    )
    encoder.eval()
    values = [0.2, -0.1, 0.4, 0.7]
    tangent_values = [0.3, 0.2, -0.4, 0.1]
    x = _tensor(engine, values, (1, 2, 2))
    tangent = _tensor(engine, tangent_values, (1, 2, 2))
    output = encoder(x)
    directional = jvp(output, (x,), (tangent,), create_graph=True)
    numerical = _finite_difference(encoder, engine, values, tangent_values, (1, 2, 2))
    assert directional.to_flat_list() == pytest.approx(numerical, rel=1e-4, abs=1e-6)
    reverse = grad(sum(output), x, create_graph=True)
    assert all(math.isfinite(value) for value in reverse.to_flat_list())
