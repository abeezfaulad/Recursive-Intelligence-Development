"""Native CPU transformer building blocks for RID v3.

The implementation is composed entirely from RID Tensor operations. It is a
research reference implementation: no fused kernels, causal masks, distributed
execution, or accelerator backend are implied.
"""
from __future__ import annotations

import math

from .linalg import matmul as batched_matmul
from .nn import Linear, Module, Parameter, ReLU
from .ops import (
    add, divide, exp, gather, mean, multiply, permute, reshape, sqrt, subtract,
)
from .tensor import Tensor, TensorEngine


class Softmax(Module):
    """Numerically shifted softmax over the final tensor dimension."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank < 1:
            raise ValueError("Softmax requires a Tensor with rank at least one")
        if inputs.engine is None:
            raise ValueError("Softmax requires a TensorEngine-owned tensor")
        width = inputs.shape[-1]
        if width == 0:
            raise ValueError("Softmax cannot normalize an empty final dimension")
        rows = inputs.numel // width
        maxima = []
        for row in range(rows):
            start = row * width
            maxima.append(max(float(inputs._read_flat(start + col)) for col in range(width)))
        maximum = Tensor.from_flat(
            maxima, inputs.shape[:-1] + (1,), engine=inputs.engine, dtype=inputs.dtype,
        )
        shifted = subtract(inputs, maximum)
        exponentials = exp(shifted)
        denominator = _sum_last(exponentials)
        return divide(exponentials, denominator)


def _sum_last(value: Tensor) -> Tensor:
    from .ops import sum
    return sum(value, axis=-1, keepdims=True)


class LayerNorm(Module):
    """Layer normalization over the final feature dimension."""

    def __init__(
        self, normalized_shape: int, *, engine: TensorEngine,
        epsilon: float = 1e-5, dtype=None,
    ) -> None:
        super().__init__()
        from .dtype import DType
        if type(normalized_shape) is not int or normalized_shape <= 0:
            raise ValueError("normalized_shape must be a positive integer")
        if not isinstance(engine, TensorEngine):
            raise TypeError("engine must be a TensorEngine")
        if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be a positive finite number")
        selected_dtype = DType.FLOAT64 if dtype is None else DType(dtype)
        if selected_dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("LayerNorm parameters require a floating dtype")
        self.normalized_shape = normalized_shape
        self.epsilon = float(epsilon)
        self.weight = Parameter(engine.tensor(
            [1.0] * normalized_shape, (normalized_shape,), dtype=selected_dtype,
        ))
        self.bias = Parameter(engine.tensor(
            [0.0] * normalized_shape, (normalized_shape,), dtype=selected_dtype,
        ))
        self._engine = engine

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank < 1:
            raise ValueError("LayerNorm requires a Tensor with rank at least one")
        if inputs.engine is not self._engine:
            raise ValueError("LayerNorm input and parameters must share a TensorEngine")
        if inputs.shape[-1] != self.normalized_shape:
            raise ValueError("LayerNorm final dimension does not match normalized_shape")
        center = subtract(inputs, mean(inputs, axis=-1, keepdims=True))
        variance = mean(multiply(center, center), axis=-1, keepdims=True)
        epsilon = Tensor.from_flat([self.epsilon], (), engine=self._engine)
        scale = divide(
            Tensor.from_flat([1.0], (), engine=self._engine),
            sqrt(add(variance, epsilon)),
        )
        normalized = multiply(center, scale)
        return add(multiply(normalized, self.weight.tensor), self.bias.tensor)


class Embedding(Module):
    """Embedding lookup for integer token IDs stored in a RID Tensor."""

    def __init__(
        self, vocabulary_size: int, embedding_dim: int, *,
        engine: TensorEngine, seed: int, dtype=None,
    ) -> None:
        super().__init__()
        from .dtype import DType
        if type(vocabulary_size) is not int or vocabulary_size <= 0:
            raise ValueError("vocabulary_size must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not isinstance(engine, TensorEngine):
            raise TypeError("engine must be a TensorEngine")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        selected_dtype = DType.FLOAT64 if dtype is None else DType(dtype)
        if selected_dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("Embedding parameters require a floating dtype")
        import random
        generator = random.Random(seed)
        bound = 1.0 / math.sqrt(embedding_dim)
        values = [generator.uniform(-bound, bound)
                  for _ in range(vocabulary_size * embedding_dim)]
        self.weight = Parameter(engine.tensor(
            values, (vocabulary_size, embedding_dim), dtype=selected_dtype,
        ))
        self.vocabulary_size = vocabulary_size
        self.embedding_dim = embedding_dim
        self._engine = engine

    def forward(self, token_ids: Tensor) -> Tensor:
        from .dtype import DType
        if not isinstance(token_ids, Tensor) or token_ids.engine is not self._engine:
            raise ValueError("token IDs must be a Tensor on the embedding TensorEngine")
        if token_ids.dtype not in (DType.INT32, DType.INT64):
            raise TypeError("token IDs must use INT32 or INT64 dtype")
        indices = token_ids.to_flat_list()
        if any(index < 0 or index >= self.vocabulary_size for index in indices):
            raise IndexError("token ID is outside the embedding vocabulary")
        selected = gather(self.weight.tensor, indices, axis=0)
        return reshape(selected, token_ids.shape + (self.embedding_dim,))


class MultiHeadSelfAttention(Module):
    """Unmasked multi-head self-attention for (batch, sequence, features) input."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, dtype=None,
    ) -> None:
        super().__init__()
        if type(model_dim) is not int or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if type(heads) is not int or heads <= 0 or model_dim % heads:
            raise ValueError("heads must be positive and divide model_dim")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        self.model_dim = model_dim
        self.heads = heads
        self.head_dim = model_dim // heads
        self.query = Linear(model_dim, model_dim, engine=engine, seed=seed)
        self.key = Linear(model_dim, model_dim, engine=engine, seed=seed + 1)
        self.value = Linear(model_dim, model_dim, engine=engine, seed=seed + 2)
        self.output = Linear(model_dim, model_dim, engine=engine, seed=seed + 3)
        self.softmax = Softmax()

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank != 3:
            raise ValueError("self-attention expects shape (batch, sequence, features)")
        if inputs.shape[-1] != self.model_dim:
            raise ValueError("self-attention input feature dimension is incorrect")
        batch, sequence, _ = inputs.shape
        def split_heads(value):
            return permute(
                reshape(value, (batch, sequence, self.heads, self.head_dim)),
                (0, 2, 1, 3),
            )
        query = split_heads(self.query(inputs))
        key = split_heads(self.key(inputs))
        value = split_heads(self.value(inputs))
        scores = batched_matmul(query, permute(key, (0, 1, 3, 2)))
        scale = Tensor.from_flat([math.sqrt(self.head_dim)], (), engine=inputs.engine)
        probabilities = self.softmax(divide(scores, scale))
        attended = batched_matmul(probabilities, value)
        merged = reshape(permute(attended, (0, 2, 1, 3)),
                         (batch, sequence, self.model_dim))
        return self.output(merged)


class TransformerEncoderLayer(Module):
    """Post-norm encoder block with attention and a two-layer feed-forward path."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden = model_dim * 4 if feedforward_dim is None else feedforward_dim
        if type(hidden) is not int or hidden <= 0:
            raise ValueError("feedforward_dim must be a positive integer")
        self.attention = MultiHeadSelfAttention(
            model_dim, heads, engine=engine, seed=seed,
        )
        self.norm1 = LayerNorm(model_dim, engine=engine)
        self.feedforward = (
            Linear(model_dim, hidden, engine=engine, seed=seed + 4),
            ReLU(),
            Linear(hidden, model_dim, engine=engine, seed=seed + 5),
        )
        self.norm2 = LayerNorm(model_dim, engine=engine)

    def forward(self, inputs: Tensor) -> Tensor:
        attended = self.attention(inputs)
        first = self.norm1(add(inputs, attended))
        hidden = self.feedforward[0](first)
        hidden = self.feedforward[1](hidden)
        hidden = self.feedforward[2](hidden)
        return self.norm2(add(first, hidden))


class TransformerEncoder(Module):
    """A deterministic stack of native RID transformer encoder layers."""

    def __init__(
        self, layers: int, model_dim: int, heads: int, *,
        engine: TensorEngine, seed: int, feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers <= 0:
            raise ValueError("layers must be a positive integer")
        self.layers = tuple(
            TransformerEncoderLayer(
                model_dim, heads, engine=engine, seed=seed + 10 * index,
                feedforward_dim=feedforward_dim,
            )
            for index in range(layers)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        result = inputs
        for layer in self.layers:
            result = layer(result)
        return result


__all__ = (
    "Softmax", "LayerNorm", "Embedding", "MultiHeadSelfAttention",
    "TransformerEncoderLayer", "TransformerEncoder",
)
