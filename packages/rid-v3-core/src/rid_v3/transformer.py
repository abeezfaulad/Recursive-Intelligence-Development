"""Native CPU transformer building blocks for RID v3.

The implementation is composed entirely from RID Tensor operations. It is a
research reference implementation with explicit causal and padding masks; it
does not imply fused kernels, distributed execution, or TensorEngine accelerator
dispatch.
"""
from __future__ import annotations

import math
import random

from .autograd import record_operation
from .dtype import DType

from .linalg import matmul as batched_matmul
from .nn import Linear, Module, Parameter, ReLU
from .ops import (
    add, broadcast_to_view, divide, exp, gather, log, mean, multiply, permute,
    reshape, slice_view, sqrt, subtract,
)
from .tensor import Tensor, TensorEngine, _Float64Workspace


def _broadcast_mask_values(mask: Tensor, target_shape: tuple[int, ...], name: str):
    if not isinstance(mask, Tensor) or mask.dtype is not DType.BOOL:
        raise TypeError(f"{name} must be a BOOL Tensor")
    if mask.engine is None:
        raise ValueError(f"{name} must belong to a TensorEngine")
    if len(mask.shape) > len(target_shape):
        raise ValueError(f"{name} rank cannot exceed attention score rank")
    padded = (1,) * (len(target_shape) - mask.rank) + mask.shape
    for source, target in zip(padded, target_shape, strict=True):
        if source not in (1, target):
            raise ValueError(f"{name} shape is not broadcast-compatible with attention scores")
    result = []
    for flat in range(math.prod(target_shape)):
        remainder = flat
        coordinate = [0] * len(target_shape)
        for axis in range(len(target_shape) - 1, -1, -1):
            dimension = target_shape[axis]
            coordinate[axis] = remainder % dimension if dimension else 0
            remainder //= dimension if dimension else 1
        source_coordinate = tuple(
            0 if source == 1 else item
            for source, item in zip(padded, coordinate, strict=True)
        )
        source_flat = 0
        for dimension, item in zip(padded, source_coordinate, strict=True):
            source_flat = source_flat * dimension + item
        result.append(bool(mask._read_flat(source_flat)))
    return result


def _mask_attention_scores(scores: Tensor, allowed: list[bool]) -> Tensor:
    if len(allowed) != scores.numel:
        raise ValueError("attention mask element count does not match score tensor")
    if not all(allowed):
        width = scores.shape[-1]
        for row in range(scores.numel // width):
            if not any(allowed[row * width:(row + 1) * width]):
                raise ValueError("attention mask cannot hide every key in a query row")
        values = [
            float(scores._read_flat(index)) if allowed[index] else -math.inf
            for index in range(scores.numel)
        ]
        result = Tensor.from_flat(
            values, scores.shape, requires_grad=scores.requires_grad,
            engine=scores.engine, dtype=scores.dtype,
        )
        derivative_mask = Tensor.from_flat(
            (1.0 if item else 0.0 for item in allowed),
            scores.shape, engine=scores.engine, dtype=scores.dtype,
        )
        if result.requires_grad:
            def packed_vjp(upstream):
                return (_Float64Workspace.from_values(
                    scores.engine, scores.numel,
                    (upstream[index] if allowed[index] else 0.0
                     for index in range(scores.numel)),
                ),)

            def packed_jvp(tangents):
                tangent = tangents[0]
                return _Float64Workspace.from_values(
                    scores.engine, scores.numel,
                    (0.0 if tangent is None or not allowed[index]
                     else tangent[index] for index in range(scores.numel)),
                )

            record_operation(
                result, (scores,), packed_vjp, packed_jvp,
                differentiable_vjp=lambda upstream: (
                    multiply(upstream, derivative_mask),
                ),
                differentiable_jvp=lambda tangents: multiply(
                    Tensor.from_flat(
                        (0.0 for _ in range(scores.numel)), scores.shape,
                        engine=scores.engine, dtype=scores.dtype,
                    ) if tangents[0] is None else tangents[0],
                    derivative_mask,
                ),
            )
        return result
    return scores


class Dropout(Module):
    """Seeded inverted dropout; evaluation mode is an identity operation."""

    def __init__(self, probability: float = 0.5, *, seed: int = 0) -> None:
        super().__init__()
        if type(probability) not in (int, float) or not math.isfinite(probability):
            raise ValueError("dropout probability must be finite")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("dropout probability must be between zero and one")
        if type(seed) is not int:
            raise TypeError("dropout seed must be an integer")
        self.probability = float(probability)
        self._generator = random.Random(seed)

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.engine is None:
            raise TypeError("Dropout requires a TensorEngine-owned Tensor")
        if inputs.dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("Dropout requires a floating-point Tensor")
        if not self.training or self.probability == 0.0:
            return inputs
        if self.probability == 1.0:
            scale = [0.0] * inputs.numel
        else:
            keep_scale = 1.0 / (1.0 - self.probability)
            scale = [
                keep_scale if self._generator.random() >= self.probability else 0.0
                for _ in range(inputs.numel)
            ]
        mask = Tensor.from_flat(
            scale, inputs.shape, engine=inputs.engine, dtype=inputs.dtype,
        )
        return multiply(inputs, mask)


class PositionalEncoding(Module):
    """Deterministic sinusoidal positional encoding for (batch, sequence, features)."""

    def __init__(
        self, max_length: int, model_dim: int, *, engine: TensorEngine,
        dtype: DType = DType.FLOAT64,
    ) -> None:
        super().__init__()
        if type(max_length) is not int or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        if type(model_dim) is not int or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if not isinstance(engine, TensorEngine):
            raise TypeError("engine must be a TensorEngine")
        selected_dtype = DType(dtype)
        if selected_dtype not in (DType.FLOAT32, DType.FLOAT64):
            raise TypeError("positional encoding requires a floating dtype")
        values = []
        for position in range(max_length):
            for feature in range(model_dim):
                exponent = 2 * (feature // 2) / model_dim
                angle = position / (10000.0 ** exponent)
                values.append(math.sin(angle) if feature % 2 == 0 else math.cos(angle))
        self.encoding = engine.tensor(
            values, (1, max_length, model_dim), dtype=selected_dtype,
        )
        self.max_length = max_length
        self.model_dim = model_dim
        self._engine = engine

    def forward(self, inputs: Tensor, *, start_position: int = 0) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank != 3:
            raise ValueError("PositionalEncoding expects (batch, sequence, features)")
        if inputs.engine is not self._engine:
            raise ValueError("PositionalEncoding input must share its TensorEngine")
        if inputs.shape[-1] != self.model_dim:
            raise ValueError("input feature dimension does not match model_dim")
        if type(start_position) is not int or start_position < 0:
            raise ValueError("start_position must be a non-negative integer")
        end = start_position + inputs.shape[1]
        if end > self.max_length:
            raise ValueError("sequence exceeds configured max_length")
        positions = slice_view(self.encoding, (slice(None), slice(start_position, end), slice(None)))
        return add(inputs, broadcast_to_view(positions, inputs.shape))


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


class LogSoftmax(Module):
    """Numerically stable log-softmax over the final tensor dimension."""

    def forward(self, inputs: Tensor) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank < 1:
            raise ValueError("LogSoftmax requires a Tensor with rank at least one")
        if inputs.engine is None:
            raise ValueError("LogSoftmax requires a TensorEngine-owned tensor")
        width = inputs.shape[-1]
        if width == 0:
            raise ValueError("LogSoftmax cannot normalize an empty final dimension")
        rows = inputs.numel // width
        maxima = [
            max(float(inputs._read_flat(row * width + column)) for column in range(width))
            for row in range(rows)
        ]
        maximum = Tensor.from_flat(
            maxima, inputs.shape[:-1] + (1,), engine=inputs.engine, dtype=inputs.dtype,
        )
        shifted = subtract(inputs, maximum)
        log_normalizer = log(_sum_last(exp(shifted)))
        return subtract(shifted, log_normalizer)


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
    """Masked or causal multi-head self-attention for batched sequences."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, dtype=None, dropout: float = 0.0,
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
        self.attention_dropout = Dropout(dropout, seed=seed + 4)

    def forward(
        self, inputs: Tensor, *, attention_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None, is_causal: bool = False,
    ) -> Tensor:
        if not isinstance(inputs, Tensor) or inputs.rank != 3:
            raise ValueError("self-attention expects shape (batch, sequence, features)")
        if inputs.shape[-1] != self.model_dim:
            raise ValueError("self-attention input feature dimension is incorrect")
        if type(is_causal) is not bool:
            raise TypeError("is_causal must be a boolean")
        batch, sequence, _ = inputs.shape
        if batch <= 0 or sequence <= 0:
            raise ValueError("self-attention requires non-empty batch and sequence dimensions")
        def split_heads(value):
            return permute(
                reshape(value, (batch, sequence, self.heads, self.head_dim)),
                (0, 2, 1, 3),
            )
        query = split_heads(self.query(inputs))
        key = split_heads(self.key(inputs))
        value = split_heads(self.value(inputs))
        scores = batched_matmul(query, permute(key, (0, 1, 3, 2)))
        allowed = [True] * scores.numel
        score_shape = scores.shape
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor):
                raise TypeError("attention_mask must be a BOOL Tensor")
            if attention_mask.engine is not inputs.engine:
                raise ValueError("attention_mask must share the input TensorEngine")
            mask_values = _broadcast_mask_values(
                attention_mask, score_shape, "attention_mask",
            )
            allowed = [left and right for left, right in zip(allowed, mask_values, strict=True)]
        if key_padding_mask is not None:
            if not isinstance(key_padding_mask, Tensor):
                raise TypeError("key_padding_mask must be a BOOL Tensor")
            if key_padding_mask.engine is not inputs.engine:
                raise ValueError("key_padding_mask must share the input TensorEngine")
            if key_padding_mask.shape != (batch, sequence):
                raise ValueError("key_padding_mask must have shape (batch, sequence)")
            if key_padding_mask.dtype is not DType.BOOL:
                raise TypeError("key_padding_mask must use BOOL dtype")
            for batch_index in range(batch):
                for head_index in range(self.heads):
                    for query_index in range(sequence):
                        row = ((batch_index * self.heads + head_index) * sequence + query_index) * sequence
                        for key_index in range(sequence):
                            if bool(key_padding_mask._read_flat(batch_index * sequence + key_index)):
                                allowed[row + key_index] = False
        if is_causal:
            for batch_index in range(batch):
                for head_index in range(self.heads):
                    for query_index in range(sequence):
                        row = ((batch_index * self.heads + head_index) * sequence + query_index) * sequence
                        for key_index in range(query_index + 1, sequence):
                            allowed[row + key_index] = False
        scores = _mask_attention_scores(scores, allowed)
        scale = Tensor.from_flat([math.sqrt(self.head_dim)], (), engine=inputs.engine)
        probabilities = self.softmax(divide(scores, scale))
        probabilities = self.attention_dropout(probabilities)
        attended = batched_matmul(probabilities, value)
        merged = reshape(permute(attended, (0, 2, 1, 3)),
                         (batch, sequence, self.model_dim))
        return self.output(merged)


class TransformerEncoderLayer(Module):
    """Post-norm encoder block with attention and a two-layer feed-forward path."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, feedforward_dim: int | None = None, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = model_dim * 4 if feedforward_dim is None else feedforward_dim
        if type(hidden) is not int or hidden <= 0:
            raise ValueError("feedforward_dim must be a positive integer")
        self.attention = MultiHeadSelfAttention(
            model_dim, heads, engine=engine, seed=seed, dropout=dropout,
        )
        self.norm1 = LayerNorm(model_dim, engine=engine)
        self.residual_dropout1 = Dropout(dropout, seed=seed + 6)
        self.residual_dropout2 = Dropout(dropout, seed=seed + 7)
        self.feedforward = (
            Linear(model_dim, hidden, engine=engine, seed=seed + 4),
            ReLU(),
            Linear(hidden, model_dim, engine=engine, seed=seed + 5),
        )
        self.norm2 = LayerNorm(model_dim, engine=engine)

    def forward(
        self, inputs: Tensor, *, attention_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None, is_causal: bool = False,
    ) -> Tensor:
        attended = self.attention(
            inputs, attention_mask=attention_mask,
            key_padding_mask=key_padding_mask, is_causal=is_causal,
        )
        first = self.norm1(add(inputs, self.residual_dropout1(attended)))
        hidden = self.feedforward[0](first)
        hidden = self.feedforward[1](hidden)
        hidden = self.feedforward[2](hidden)
        return self.norm2(add(first, self.residual_dropout2(hidden)))


class TransformerEncoder(Module):
    """A deterministic stack of native RID transformer encoder layers."""

    def __init__(
        self, layers: int, model_dim: int, heads: int, *,
        engine: TensorEngine, seed: int, feedforward_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers <= 0:
            raise ValueError("layers must be a positive integer")
        self.layers = tuple(
            TransformerEncoderLayer(
                model_dim, heads, engine=engine, seed=seed + 10 * index,
                feedforward_dim=feedforward_dim, dropout=dropout,
            )
            for index in range(layers)
        )

    def forward(
        self, inputs: Tensor, *, attention_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None, is_causal: bool = False,
    ) -> Tensor:
        result = inputs
        for layer in self.layers:
            result = layer(
                result, attention_mask=attention_mask,
                key_padding_mask=key_padding_mask, is_causal=is_causal,
            )
        return result


class MultiHeadCrossAttention(Module):
    """Native multi-head attention from decoder queries to encoder memory."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if type(model_dim) is not int or model_dim <= 0:
            raise ValueError("model_dim must be a positive integer")
        if type(heads) is not int or heads <= 0 or model_dim % heads:
            raise ValueError("heads must be positive and divide model_dim")
        self.model_dim, self.heads = model_dim, heads
        self.head_dim = model_dim // heads
        self.query = Linear(model_dim, model_dim, engine=engine, seed=seed)
        self.key = Linear(model_dim, model_dim, engine=engine, seed=seed + 1)
        self.value = Linear(model_dim, model_dim, engine=engine, seed=seed + 2)
        self.output = Linear(model_dim, model_dim, engine=engine, seed=seed + 3)
        self.softmax = Softmax()
        self.dropout = Dropout(dropout, seed=seed + 4)
        self._engine = engine

    def forward(
        self, inputs: Tensor, memory: Tensor, *,
        attention_mask: Tensor | None = None,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:
        if not isinstance(inputs, Tensor) or not isinstance(memory, Tensor):
            raise TypeError("cross-attention inputs and memory must be Tensors")
        if inputs.rank != 3 or memory.rank != 3:
            raise ValueError("cross-attention expects batched rank-three tensors")
        if inputs.engine is not self._engine or memory.engine is not self._engine:
            raise ValueError("cross-attention tensors must share its TensorEngine")
        if inputs.shape[0] != memory.shape[0]:
            raise ValueError("query and memory batch dimensions must match")
        if inputs.shape[-1] != self.model_dim or memory.shape[-1] != self.model_dim:
            raise ValueError("query and memory feature dimensions must equal model_dim")
        batch, target_length, _ = inputs.shape
        memory_length = memory.shape[1]
        if batch <= 0 or target_length <= 0 or memory_length <= 0:
            raise ValueError("cross-attention requires non-empty batch and sequence dimensions")

        def split_heads(value, length):
            return permute(
                reshape(value, (batch, length, self.heads, self.head_dim)),
                (0, 2, 1, 3),
            )

        query = split_heads(self.query(inputs), target_length)
        key = split_heads(self.key(memory), memory_length)
        value = split_heads(self.value(memory), memory_length)
        scores = batched_matmul(query, permute(key, (0, 1, 3, 2)))
        allowed = [True] * scores.numel
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor):
                raise TypeError("attention_mask must be a BOOL Tensor")
            if attention_mask.engine is not self._engine:
                raise ValueError("attention_mask must share the input TensorEngine")
            mask_values = _broadcast_mask_values(
                attention_mask, scores.shape, "attention_mask",
            )
            allowed = [
                left and right
                for left, right in zip(allowed, mask_values, strict=True)
            ]
        if memory_padding_mask is not None:
            if not isinstance(memory_padding_mask, Tensor):
                raise TypeError("memory_padding_mask must be a BOOL Tensor")
            if memory_padding_mask.engine is not self._engine:
                raise ValueError("memory_padding_mask must share the input TensorEngine")
            if memory_padding_mask.dtype is not DType.BOOL:
                raise TypeError("memory_padding_mask must use BOOL dtype")
            if memory_padding_mask.shape != (batch, memory_length):
                raise ValueError("memory_padding_mask must have shape (batch, memory_length)")
            for batch_index in range(batch):
                for head_index in range(self.heads):
                    for query_index in range(target_length):
                        row = (
                            (batch_index * self.heads + head_index)
                            * target_length + query_index
                        ) * memory_length
                        for key_index in range(memory_length):
                            if bool(memory_padding_mask._read_flat(
                                batch_index * memory_length + key_index
                            )):
                                allowed[row + key_index] = False
        scores = _mask_attention_scores(scores, allowed)
        scale = Tensor.from_flat(
            [math.sqrt(self.head_dim)], (), engine=self._engine,
        )
        probabilities = self.dropout(self.softmax(divide(scores, scale)))
        attended = batched_matmul(probabilities, value)
        merged = reshape(
            permute(attended, (0, 2, 1, 3)),
            (batch, target_length, self.model_dim),
        )
        return self.output(merged)


class TransformerDecoderLayer(Module):
    """Post-norm decoder block with causal self-attention and encoder cross-attention."""

    def __init__(
        self, model_dim: int, heads: int, *, engine: TensorEngine,
        seed: int, feedforward_dim: int | None = None, dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = model_dim * 4 if feedforward_dim is None else feedforward_dim
        if type(hidden) is not int or hidden <= 0:
            raise ValueError("feedforward_dim must be a positive integer")
        self.self_attention = MultiHeadSelfAttention(
            model_dim, heads, engine=engine, seed=seed, dropout=dropout,
        )
        self.cross_attention = MultiHeadCrossAttention(
            model_dim, heads, engine=engine, seed=seed + 10, dropout=dropout,
        )
        self.norm1 = LayerNorm(model_dim, engine=engine)
        self.norm2 = LayerNorm(model_dim, engine=engine)
        self.norm3 = LayerNorm(model_dim, engine=engine)
        self.dropout1 = Dropout(dropout, seed=seed + 20)
        self.dropout2 = Dropout(dropout, seed=seed + 21)
        self.dropout3 = Dropout(dropout, seed=seed + 22)
        self.feedforward = (
            Linear(model_dim, hidden, engine=engine, seed=seed + 30),
            ReLU(),
            Linear(hidden, model_dim, engine=engine, seed=seed + 31),
        )

    def forward(
        self, inputs: Tensor, memory: Tensor, *,
        target_mask: Tensor | None = None,
        target_padding_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:
        attended = self.self_attention(
            inputs, attention_mask=target_mask,
            key_padding_mask=target_padding_mask, is_causal=True,
        )
        first = self.norm1(add(inputs, self.dropout1(attended)))
        crossed = self.cross_attention(
            first, memory, attention_mask=memory_mask,
            memory_padding_mask=memory_padding_mask,
        )
        second = self.norm2(add(first, self.dropout2(crossed)))
        hidden = self.feedforward[0](second)
        hidden = self.feedforward[1](hidden)
        hidden = self.feedforward[2](hidden)
        return self.norm3(add(second, self.dropout3(hidden)))


class TransformerDecoder(Module):
    """Deterministic stack of native causal decoder/cross-attention layers."""

    def __init__(
        self, layers: int, model_dim: int, heads: int, *,
        engine: TensorEngine, seed: int, feedforward_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers <= 0:
            raise ValueError("layers must be a positive integer")
        self.layers = tuple(
            TransformerDecoderLayer(
                model_dim, heads, engine=engine, seed=seed + 100 * index,
                feedforward_dim=feedforward_dim, dropout=dropout,
            )
            for index in range(layers)
        )

    def forward(
        self, inputs: Tensor, memory: Tensor, *,
        target_mask: Tensor | None = None,
        target_padding_mask: Tensor | None = None,
        memory_mask: Tensor | None = None,
        memory_padding_mask: Tensor | None = None,
    ) -> Tensor:
        result = inputs
        for layer in self.layers:
            result = layer(
                result, memory, target_mask=target_mask,
                target_padding_mask=target_padding_mask,
                memory_mask=memory_mask,
                memory_padding_mask=memory_padding_mask,
            )
        return result



__all__ = (
    "Dropout", "PositionalEncoding", "Softmax", "LogSoftmax", "LayerNorm", "Embedding", "MultiHeadSelfAttention",
    "TransformerEncoderLayer", "TransformerEncoder",
    "MultiHeadCrossAttention", "TransformerDecoderLayer", "TransformerDecoder",
)
