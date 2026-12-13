"""Initial immutable RID v3 CPU tensor descriptor prototype.

Research-only: this module is not part of the RIDPy 2.0.0 public API.
The first contract supports dense, contiguous, owning float64 tensors only.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from enum import Enum

from prototypes.rid_v3.storage_comparison import ArrayStorage


def _normalize_shape(shape: Iterable[int]) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)):
        raise TypeError("shape must be an iterable of integer dimensions")
    try:
        dimensions = tuple(shape)
    except TypeError as exc:
        raise TypeError("shape must be an iterable of integer dimensions") from exc

    for dimension in dimensions:
        if type(dimension) is not int:
            raise TypeError("shape dimensions must be integers, not booleans")
        if dimension < 0:
            raise ValueError("shape dimensions must be non-negative")
    return dimensions


def _element_count(shape: tuple[int, ...]) -> int:
    if not shape:
        return 1
    if any(dimension == 0 for dimension in shape):
        return 0

    count = 1
    for dimension in shape:
        if count > sys.maxsize // dimension:
            raise OverflowError("tensor element count exceeds platform index limit")
        count *= dimension
    return count


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if any(dimension == 0 for dimension in shape):
        return (0,) * len(shape)
    strides = [0] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= shape[axis]
    return tuple(strides)


class DType(str, Enum):
    """RID-owned dtype identifiers supported by the first prototype."""

    FLOAT64 = "float64"


class Tensor:
    """Immutable metadata and privately owned contiguous float64 storage."""

    __slots__ = ("_storage", "_shape", "_strides", "_numel")

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("use Tensor.from_flat() to construct an owning tensor")

    def __setattr__(self, _name: str, _value: object) -> None:
        raise AttributeError("Tensor metadata is immutable")

    @classmethod
    def from_flat(cls, values: Iterable[float], shape: Iterable[int]) -> Tensor:
        """Copy flat values into a new owning tensor with the given shape."""
        normalized_shape = _normalize_shape(shape)
        expected = _element_count(normalized_shape)
        storage = ArrayStorage(values)
        if len(storage) != expected:
            raise ValueError(
                f"shape {normalized_shape} requires {expected} values; "
                f"received {len(storage)}"
            )

        tensor = object.__new__(cls)
        object.__setattr__(tensor, "_storage", storage)
        object.__setattr__(tensor, "_shape", normalized_shape)
        object.__setattr__(tensor, "_strides", _contiguous_strides(normalized_shape))
        object.__setattr__(tensor, "_numel", expected)
        return tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def rank(self) -> int:
        return len(self._shape)

    @property
    def numel(self) -> int:
        return self._numel

    @property
    def dtype(self) -> DType:
        return DType.FLOAT64

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def storage_offset(self) -> int:
        return 0

    def at(self, *indices: int) -> float:
        """Read one element using a checked row-major multi-index."""
        if len(indices) != self.rank:
            raise IndexError(
                f"expected {self.rank} indices for rank-{self.rank} tensor; "
                f"received {len(indices)}"
            )

        offset = self.storage_offset
        for axis, (index, dimension, stride) in enumerate(
            zip(indices, self._shape, self._strides, strict=True)
        ):
            if type(index) is not int:
                raise TypeError(f"index at axis {axis} must be an integer")
            if index < 0 or index >= dimension:
                raise IndexError(
                    f"index {index} is out of bounds for axis {axis} "
                    f"with size {dimension}"
                )
            offset += index * stride
        return self._storage.read(offset)

    def item(self) -> float:
        """Return the value of a rank-zero scalar tensor."""
        if self.rank != 0:
            raise ValueError("item() is only valid for a scalar tensor")
        return self._storage.read(0)

    def to_flat_list(self) -> list[float]:
        """Return a detached Python list in logical row-major order."""
        return self._storage.to_list()

    def copy(self) -> Tensor:
        """Create an independent owning tensor with identical metadata/values."""
        return type(self).from_flat(self.to_flat_list(), self._shape)

    def __len__(self) -> int:
        if self.rank == 0:
            raise TypeError("len() of a scalar tensor is undefined")
        return self._shape[0]

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self._shape!r}, dtype='float64', "
            f"device='cpu', numel={self._numel})"
        )
