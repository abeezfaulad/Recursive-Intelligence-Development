"""Private packed float64 storage for the RID v3 CPU runtime."""
from __future__ import annotations

import array
import sys
from collections.abc import Iterable

def _validate_index(index: int, length: int) -> None:
    if type(index) is not int:
        raise TypeError("storage index must be an integer")
    if index < 0 or index >= length:
        raise IndexError("storage index out of range")


class ArrayStorage:
    """Native-endian C double array; width is checked at construction."""

    def __init__(self, values: Iterable[float]) -> None:
        # Validate the numeric representation before allocating the payload.
        info = sys.float_info
        if (
            array.array("d").itemsize != 8
            or info.radix != 2
            or info.mant_dig != 53
            or info.max_exp != 1024
            or info.min_exp != -1021
        ):
            raise RuntimeError(
                "array('d') and Python float do not satisfy the "
                "required binary64 representation on this platform"
            )
        self._values = array.array("d", (float(value) for value in values))

    def __len__(self) -> int:
        return len(self._values)

    def read(self, index: int) -> float:
        _validate_index(index, len(self))
        return self._values[index]

    def write(self, index: int, value: float) -> None:
        _validate_index(index, len(self))
        self._values[index] = float(value)

    def to_list(self) -> list[float]:
        return self._values.tolist()

    @property
    def memory_bytes(self) -> int:
        return sys.getsizeof(self._values)

