"""Backend-independent, immutable snapshots of RID MLP parameters."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import struct
from typing import Literal


@dataclass(frozen=True)
class ParameterTensor:
    """A dense floating-point tensor represented by shape, dtype, and raw bytes."""

    shape: tuple[int, ...]
    dtype: Literal["float32", "float64"]
    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.shape, tuple) or not self.shape or any(
            not isinstance(size, int) or isinstance(size, bool) or size < 1
            for size in self.shape
        ):
            raise ValueError("parameter shape must contain positive dimensions")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("parameter dtype must be float32 or float64")
        itemsize = 4 if self.dtype == "float32" else 8
        expected = itemsize
        for size in self.shape:
            expected *= size
        if not isinstance(self.data, bytes) or len(self.data) != expected:
            raise ValueError("parameter data length does not match shape and dtype")

        # Model parameters must be finite before they can enter either backend.
        # The snapshot format stores native-endian float32/float64 byte records,
        # matching NumPy's and PyTorch's current export_state implementations.
        scalar_format = "=f" if self.dtype == "float32" else "=d"
        if any(
            not math.isfinite(value[0])
            for value in struct.iter_unpack(scalar_format, self.data)
        ):
            raise ValueError("parameter data must contain only finite values")


@dataclass(frozen=True)
class LayerState:
    """Canonical dense layer parameters: weight (in, out), bias (1, out)."""

    weight: ParameterTensor
    bias: ParameterTensor

    def __post_init__(self) -> None:
        if len(self.weight.shape) != 2 or len(self.bias.shape) != 2:
            raise ValueError("dense layer weights and biases must be rank two")
        if self.bias.shape != (1, self.weight.shape[1]):
            raise ValueError("bias shape must be (1, output_width)")


@dataclass(frozen=True)
class ModelState:
    """Portable parameter snapshot independent of NumPy or PyTorch."""

    input_dim: int
    output_dim: int
    hidden_dims: tuple[int, ...]
    task: str
    layers: tuple[LayerState, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported model-state schema version")
        if not isinstance(self.hidden_dims, tuple) or not isinstance(self.layers, tuple):
            raise TypeError("hidden_dims and layers must be immutable tuples")
        if self.input_dim < 1 or self.output_dim < 1:
            raise ValueError("model dimensions must be positive")
        if self.task not in {"classification", "regression"}:
            raise ValueError("invalid model task")
        if any(width < 1 for width in self.hidden_dims):
            raise ValueError("hidden dimensions must be positive")
        dimensions = (self.input_dim, *self.hidden_dims, self.output_dim)
        if len(self.layers) != len(dimensions) - 1:
            raise ValueError("model-state layer count does not match architecture")
        for index, layer in enumerate(self.layers):
            expected = (dimensions[index], dimensions[index + 1])
            if layer.weight.shape != expected:
                raise ValueError(f"layer {index} weight shape does not match architecture")
            if layer.bias.shape != (1, dimensions[index + 1]):
                raise ValueError(f"layer {index} bias shape does not match architecture")

    @property
    def fingerprint(self) -> str:
        """SHA-256 over canonical architecture metadata and parameter bytes."""
        metadata = {
            "schema_version": self.schema_version,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_dims": self.hidden_dims,
            "task": self.task,
            "layers": [
                {
                    "weight_shape": layer.weight.shape,
                    "weight_dtype": layer.weight.dtype,
                    "bias_shape": layer.bias.shape,
                    "bias_dtype": layer.bias.dtype,
                }
                for layer in self.layers
            ],
        }
        digest = sha256(json.dumps(metadata, sort_keys=True).encode("utf-8"))
        for layer in self.layers:
            digest.update(layer.weight.data)
            digest.update(layer.bias.data)
        return digest.hexdigest()


__all__ = ["LayerState", "ModelState", "ParameterTensor"]
