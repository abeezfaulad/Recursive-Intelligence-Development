"""Reproducible microbenchmarks for RID v3 CPU tensor kernels.

Compares the production contiguous fast path with an independent scalar
reference loop. Results are measurements, not performance guarantees.
Run: python -m benchmarks.rid_v3.benchmark_cpu_kernels --sizes 4096 65536
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.kernels import execute_binary, execute_unary
from prototypes.rid_v3.ops import dot, matmul, sum as tensor_sum
from prototypes.rid_v3.tensor import Tensor


def _measure(function, *, warmups: int, repetitions: int) -> dict[str, float]:
    for _ in range(warmups):
        function()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return {
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
    }


def run(sizes=(4096, 65536), *, warmups=2, repetitions=7):
    if warmups < 0 or repetitions < 1:
        raise ValueError("warmups must be >= 0 and repetitions must be >= 1")
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError("sizes must be non-negative integers")

    report = {
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "warmups": warmups,
            "repetitions": repetitions,
            "backend": "rid-cpu-reference",
        },
        "results": [],
    }
    for size in sizes:
        left_values = [float(index % 101) / 17.0 for index in range(size)]
        right_values = [float(index % 67) / 13.0 for index in range(size)]
        left = Tensor.from_flat(left_values, (size,), dtype=DType.FLOAT64)
        right = Tensor.from_flat(right_values, (size,), dtype=DType.FLOAT64)

        def dispatched_add():
            return list(execute_binary(left, right, lambda a, b: a + b))

        def scalar_add_reference():
            return [
                left._read_flat(index) + right._read_flat(index)
                for index in range(size)
            ]

        expected = scalar_add_reference()
        actual = dispatched_add()
        if actual != expected:
            raise AssertionError("contiguous kernel output differs from scalar reference")

        def dispatched_unary():
            return list(execute_unary(left, lambda value: value * value))

        def scalar_unary_reference():
            return [left._read_flat(index) * left._read_flat(index) for index in range(size)]

        if dispatched_unary() != scalar_unary_reference():
            raise AssertionError("unary kernel output differs from scalar reference")

        def dispatched_sum():
            return tensor_sum(left).item()

        def scalar_sum_reference():
            total = 0.0
            for value in left_values:
                total += value
            return total

        if dispatched_sum() != scalar_sum_reference():
            raise AssertionError("sum kernel output differs from scalar reference")

        def dispatched_dot():
            return dot(left, right).item()

        def scalar_dot_reference():
            total = 0.0
            for a, b in zip(left_values, right_values, strict=True):
                total += a * b
            return total

        if dispatched_dot() != scalar_dot_reference():
            raise AssertionError("dot kernel output differs from scalar reference")

        report["results"].append({
            "elements": size,
            "dtype": "float64",
            "contiguous_binary_dispatch": _measure(
                dispatched_add, warmups=warmups, repetitions=repetitions
            ),
            "binary_scalar_reference": _measure(
                scalar_add_reference, warmups=warmups, repetitions=repetitions
            ),
            "contiguous_unary_dispatch": _measure(
                dispatched_unary, warmups=warmups, repetitions=repetitions
            ),
            "unary_scalar_reference": _measure(
                scalar_unary_reference, warmups=warmups, repetitions=repetitions
            ),
            "contiguous_sum_dispatch": _measure(
                dispatched_sum, warmups=warmups, repetitions=repetitions
            ),
            "sum_scalar_reference": _measure(
                scalar_sum_reference, warmups=warmups, repetitions=repetitions
            ),
            "contiguous_dot_dispatch": _measure(
                dispatched_dot, warmups=warmups, repetitions=repetitions
            ),
            "dot_scalar_reference": _measure(
                scalar_dot_reference, warmups=warmups, repetitions=repetitions
            ),
        })
    # Small square matrix cases exercise the contiguous rank-two contraction path.
    # Kept separate from vector sizes so benchmark input scale remains explicit.
    for dimension in (8, 16, 32):
        left_values = [
            float((row * 7 + column * 3) % 19) / 11.0
            for row in range(dimension)
            for column in range(dimension)
        ]
        right_values = [
            float((row * 5 + column * 2) % 23) / 13.0
            for row in range(dimension)
            for column in range(dimension)
        ]
        left_matrix = Tensor.from_flat(
            left_values, (dimension, dimension), dtype=DType.FLOAT64
        )
        right_matrix = Tensor.from_flat(
            right_values, (dimension, dimension), dtype=DType.FLOAT64
        )

        def dispatched_matmul():
            return matmul(left_matrix, right_matrix).to_flat_list()

        def scalar_matmul_reference():
            output = []
            for row in range(dimension):
                for column in range(dimension):
                    total = 0.0
                    for inner in range(dimension):
                        total += (
                            left_values[row * dimension + inner]
                            * right_values[inner * dimension + column]
                        )
                    output.append(total)
            return output

        expected = scalar_matmul_reference()
        actual = dispatched_matmul()
        if actual != expected:
            raise AssertionError(
                f"{dimension}x{dimension} matmul differs from scalar reference"
            )
        report["results"].append({
            "matrix_dimension": dimension,
            "dtype": "float64",
            "contiguous_matmul_dispatch": _measure(
                dispatched_matmul, warmups=warmups, repetitions=repetitions
            ),
            "matmul_scalar_reference": _measure(
                scalar_matmul_reference, warmups=warmups, repetitions=repetitions
            ),
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=(4096, 65536))
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(
        run(tuple(args.sizes), warmups=args.warmups, repetitions=args.repetitions),
        indent=2, sort_keys=True,
    ))


if __name__ == "__main__":
    main()
