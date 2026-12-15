"""Compare standard-library CPU storage candidates for RID v3.

This is a research harness, not a production tensor implementation. It uses
only the Python standard library and deliberately implements a tiny common
interface so the candidates can be checked under equivalent workloads.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import platform
import statistics
import struct
import sys
import time
from pathlib import Path
from collections.abc import Callable, Iterable, Sized
from typing import Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prototypes.rid_v3.dtype import (
    DType, _coerce_scalar_with_info, coerce_scalar, dtype_info,
    validate_storage_abi,
)


def _validate_index(index: int, length: int) -> None:
    if type(index) is not int:
        raise TypeError("storage index must be an integer")
    if index < 0 or index >= length:
        raise IndexError("storage index out of range")


class Float64Storage(Protocol):
    """Minimal interface used by the storage comparison."""

    def __len__(self) -> int: ...

    def read(self, index: int) -> bool | int | float: ...

    def write(self, index: int, value: bool | int | float) -> None: ...

    def to_list(self) -> list[bool | int | float]: ...

    @property
    def memory_bytes(self) -> int: ...


class ListStorage:
    """Object-reference baseline; not assumed to be a packed numeric format."""

    def __init__(self, values: Iterable[float]) -> None:
        self._values = [float(value) for value in values]

    def __len__(self) -> int:
        return len(self._values)

    def read(self, index: int) -> float:
        _validate_index(index, len(self))
        return self._values[index]

    def write(self, index: int, value: float) -> None:
        _validate_index(index, len(self))
        self._values[index] = float(value)

    def to_list(self) -> list[float]:
        return self._values.copy()

    @property
    def memory_bytes(self) -> int:
        return sys.getsizeof(self._values) + sum(
            sys.getsizeof(value) for value in self._values
        )


class ArrayStorage:
    """Packed native-endian storage selected by the RID scalar dtype contract."""

    def __init__(self, values: Iterable[float], *, dtype: DType | str = DType.FLOAT64) -> None:
        validate_storage_abi()
        self._dtype_info = dtype_info(dtype)
        self._dtype = self._dtype_info.dtype
        self._values = array.array(
            self._dtype_info.array_typecode,
            (_coerce_scalar_with_info(value, self._dtype_info, index=index)
             for index, value in enumerate(values)),
        )

    def __len__(self) -> int:
        return len(self._values)

    def read(self, index: int) -> float:
        _validate_index(index, len(self))
        value = self._values[index]
        return bool(value) if self._dtype is DType.BOOL else value

    def write(self, index: int, value: float) -> None:
        _validate_index(index, len(self))
        self._values[index] = _coerce_scalar_with_info(
            value, self._dtype_info, index=index
        )

    def to_list(self) -> list[float]:
        values = self._values.tolist()
        return [bool(value) for value in values] if self._dtype is DType.BOOL else values

    @property
    def memory_bytes(self) -> int:
        return len(self._values) * self._dtype_info.itemsize


class ByteBufferStorage:
    """Explicit little-endian IEEE-754 binary64 storage."""

    _ITEM = struct.Struct("<d")

    def __init__(self, values: Iterable[float]) -> None:
        if isinstance(values, Sized):
            count = len(values)
            source = iter(values)
        else:
            materialized = list(values)
            count = len(materialized)
            source = iter(materialized)

        self._buffer = bytearray(count * self._ITEM.size)
        packed = 0
        for index, value in enumerate(source):
            if index >= count:
                raise ValueError("input iterable changed length during storage")
            self._ITEM.pack_into(
                self._buffer, index * self._ITEM.size, float(value)
            )
            packed += 1
        if packed != count:
            raise ValueError("input iterable changed length during storage")

    def __len__(self) -> int:
        return len(self._buffer) // self._ITEM.size

    def read(self, index: int) -> float:
        self._check_index(index)
        return self._ITEM.unpack_from(
            self._buffer, index * self._ITEM.size
        )[0]

    def write(self, index: int, value: float) -> None:
        self._check_index(index)
        self._ITEM.pack_into(
            self._buffer, index * self._ITEM.size, float(value)
        )

    def _check_index(self, index: int) -> None:
        _validate_index(index, len(self))

    def to_list(self) -> list[float]:
        return [
            self._ITEM.unpack_from(
                self._buffer, index * self._ITEM.size
            )[0]
            for index in range(len(self))
        ]

    @property
    def memory_bytes(self) -> int:
        return sys.getsizeof(self._buffer)


CANDIDATES = {
    "list": ListStorage,
    "array": ArrayStorage,
    "bytebuffer": ByteBufferStorage,
}


def _add_into(
    left: Float64Storage, right: Float64Storage, output: Float64Storage
) -> None:
    if len(left) != len(right) or len(left) != len(output):
        raise ValueError("storage lengths must match")
    for index in range(len(left)):
        output.write(index, left.read(index) + right.read(index))


def _matmul_into(
    left: Float64Storage,
    right: Float64Storage,
    output: Float64Storage,
    dimension: int,
) -> None:
    expected = dimension * dimension
    if len(left) != expected or len(right) != expected or len(output) != expected:
        raise ValueError("matrix storage lengths do not match dimension")
    for row in range(dimension):
        for column in range(dimension):
            total = 0.0
            for inner in range(dimension):
                total += left.read(row * dimension + inner) * right.read(
                    inner * dimension + column
                )
            output.write(row * dimension + column, total)


def _measure(
    operation: Callable[[], object], *, warmups: int, repetitions: int
) -> dict[str, float]:
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - start)
    return {
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
    }


def run_comparison(
    sizes: tuple[int, ...] = (1_000, 10_000, 100_000),
    *,
    warmups: int = 2,
    repetitions: int = 7,
) -> dict[str, object]:
    """Run reproducible allocation, sequential-read, and addition workloads."""
    if warmups < 0 or repetitions < 1:
        raise ValueError("warmups must be >= 0 and repetitions must be >= 1")
    if any(not isinstance(size, int) or size < 0 for size in sizes):
        raise ValueError("sizes must be non-negative integers")

    report: dict[str, object] = {
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "byteorder": sys.byteorder,
            "dtype": "IEEE-754 binary64 where candidate supports it",
            "warmups": warmups,
            "repetitions": repetitions,
        },
        "results": [],
    }
    rows: list[dict[str, object]] = []

    for size in sizes:
        values = [float(index % 97) / 7.0 for index in range(size)]
        right_values = [float(index % 53) / 11.0 for index in range(size)]
        for name, storage_type in CANDIDATES.items():
            allocation = _measure(
                lambda: storage_type(values),
                warmups=warmups,
                repetitions=repetitions,
            )
            left = storage_type(values)
            right = storage_type(right_values)
            output = storage_type([0.0] * size)
            sequential_read = _measure(
                lambda: sum(left.read(i) for i in range(len(left))),
                warmups=warmups,
                repetitions=repetitions,
            )
            addition = _measure(
                lambda: _add_into(left, right, output),
                warmups=warmups,
                repetitions=repetitions,
            )
            matrix_dimension = min(32, max(1, math.isqrt(max(size, 1))))
            matrix_values = [
                float(index % 17) / 13.0
                for index in range(matrix_dimension * matrix_dimension)
            ]
            matrix_left = storage_type(matrix_values)
            matrix_right = storage_type(reversed(matrix_values))
            matrix_output = storage_type(
                [0.0] * (matrix_dimension * matrix_dimension)
            )
            matrix_multiply = _measure(
                lambda: _matmul_into(
                    matrix_left, matrix_right, matrix_output, matrix_dimension
                ),
                warmups=warmups,
                repetitions=repetitions,
            )
            rows.append(
                {
                    "size": size,
                    "candidate": name,
                    "memory_bytes": left.memory_bytes,
                    "allocation": allocation,
                    "sequential_read": sequential_read,
                    "elementwise_add": addition,
                    "matrix_dimension": matrix_dimension,
                    "matrix_multiply": matrix_multiply,
                }
            )
    report["results"] = rows
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=(1_000, 10_000, 100_000),
        help="element counts to benchmark",
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    print(
        json.dumps(
            run_comparison(
                tuple(args.sizes),
                warmups=args.warmups,
                repetitions=args.repetitions,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
