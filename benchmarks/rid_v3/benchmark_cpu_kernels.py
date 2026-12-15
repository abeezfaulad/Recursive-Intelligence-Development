"""Reproducible microbenchmarks for RID v3 CPU tensor kernels.

Compares the production contiguous fast path with an independent scalar
reference loop. Results are measurements, not performance guarantees.
Run: python -m benchmarks.rid_v3.benchmark_cpu_kernels --sizes 4096 65536
"""
from __future__ import annotations

import argparse
import array
import cProfile
import gc
import json
import platform
import pstats
import statistics
import tracemalloc
import sys
import time

from prototypes.rid_v3.dtype import DType, _coerce_scalar_with_info, dtype_info
from prototypes.rid_v3.kernels import execute_binary, execute_unary
from prototypes.rid_v3.ops import dot, matmul, sum as tensor_sum
from prototypes.rid_v3.tensor import Tensor
from prototypes.rid_v3.storage_comparison import ArrayStorage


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


def _profile(function, *, iterations=25, limit=15):
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(iterations):
        function()
    profiler.disable()
    stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumulative")
    entries = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:limit]
    return {
        "iterations": iterations,
        "top_cumulative": [
            {
                "function": f"{key[0]}:{key[1]}({key[2]})",
                "calls": value[1],
                "total_seconds": value[2],
                "cumulative_seconds": value[3],
            }
            for key, value in entries
        ],
    }


def _allocation_profile(function):
    """Measure one isolated stage's traced Python allocation footprint."""
    gc.collect()
    tracemalloc.start()
    try:
        function()
        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        return {
            "current_bytes_after_call": current_bytes,
            "peak_bytes_during_call": peak_bytes,
        }
    finally:
        tracemalloc.stop()


def _profile_matmul_stages(left, right, rows, inner, columns):
    """Separate kernel iteration, typed output construction, and list export."""
    from prototypes.rid_v3.kernels import execute_matmul

    def consume_kernel_generator():
        for _ in execute_matmul(left, right, rows, inner, columns):
            pass

    def materialize_tensor():
        return Tensor.from_flat(
            execute_matmul(left, right, rows, inner, columns),
            (rows, columns),
            dtype=DType.FLOAT64,
        )

    materialized = materialize_tensor()

    def export_detached_list():
        return materialized.to_flat_list()

    return {
        "kernel_generator_only": {
            "profile": _profile(consume_kernel_generator),
            "allocation": _allocation_profile(consume_kernel_generator),
        },
        "typed_tensor_materialization": {
            "profile": _profile(materialize_tensor),
            "allocation": _allocation_profile(materialize_tensor),
        },
        "detached_list_export": {
            "profile": _profile(export_detached_list),
            "allocation": _allocation_profile(export_detached_list),
        },
        "ownership_note": (
            "Tensor.from_flat consumes the iterator into one independently owned "
            "typed storage allocation; list export is a separate detached copy."
        ),
    }


def _profile_output_storage_strategies(count=65536, *, warmups=2, repetitions=7):
    """Compare construction strategies without changing Tensor ownership."""
    dtype = DType.FLOAT64
    info = dtype_info(dtype)
    typecode = info.array_typecode

    def source():
        return (float((index * 7) % 101) / 13.0 for index in range(count))

    def production_generator_to_storage():
        return ArrayStorage(source(), dtype=dtype)

    def staged_list_to_storage():
        staged = list(source())
        return ArrayStorage(staged, dtype=dtype)

    def preallocated_buffer_experiment():
        # Experimental raw buffer only: this is NOT adopted by Tensor/ArrayStorage.
        buffer = array.array(typecode, [0.0]) * count
        for index, value in enumerate(source()):
            buffer[index] = _coerce_scalar_with_info(value, info, index=index)
        return buffer

    expected = production_generator_to_storage().to_list()
    candidates = {
        "production_generator_to_typed_storage": production_generator_to_storage,
        "intermediate_list_then_typed_storage": staged_list_to_storage,
        "preallocated_raw_buffer_experiment": preallocated_buffer_experiment,
    }
    results = {}
    for name, build in candidates.items():
        actual = build()
        values = actual.to_list() if isinstance(actual, ArrayStorage) else actual.tolist()
        if values != expected:
            raise AssertionError(f"{name} changed typed output values")
        results[name] = {
            "timing": _measure(build, warmups=warmups, repetitions=repetitions),
            "allocation": _allocation_profile(build),
            "profile": _profile(build, iterations=5, limit=10),
        }
    return {
        "elements": count,
        "dtype": dtype.value,
        "results": results,
        "interpretation": (
            "The raw-buffer candidate is exploratory only. Adopting it would require "
            "a private storage-adoption constructor that also preserves allocation "
            "reservation, ownership, rollback, and view-lifetime invariants."
        ),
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
            for value in (left._read_flat(index) for index in range(size)):
                total += value
            return total

        if dispatched_sum() != scalar_sum_reference():
            raise AssertionError("sum kernel output differs from scalar reference")

        def dispatched_dot():
            return dot(left, right).item()

        def scalar_dot_reference():
            total = 0.0
            for index in range(size):
                a, b = left._read_flat(index), right._read_flat(index)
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
                            left_matrix._read_flat(row * dimension + inner)
                            * right_matrix._read_flat(inner * dimension + column)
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
    # Profile the largest contraction separately; profiler overhead is not
    # included in the benchmark medians above.
    left_values = [
        float((row * 7 + column * 3) % 19) / 11.0
        for row in range(32) for column in range(32)
    ]
    right_values = [
        float((row * 5 + column * 2) % 23) / 13.0
        for row in range(32) for column in range(32)
    ]
    left_matrix = Tensor.from_flat(left_values, (32, 32), dtype=DType.FLOAT64)
    right_matrix = Tensor.from_flat(right_values, (32, 32), dtype=DType.FLOAT64)

    def dispatched_profile_target():
        return matmul(left_matrix, right_matrix).to_flat_list()

    def scalar_profile_target():
        output = []
        for row in range(32):
            for column in range(32):
                total = 0.0
                for inner in range(32):
                    total += (
                        left_matrix._read_flat(row * 32 + inner)
                        * right_matrix._read_flat(inner * 32 + column)
                    )
                output.append(total)
        return output

    report["profile"] = {
        "target": "32x32 float64 matmul",
        "dispatched": _profile(dispatched_profile_target),
        "logical_scalar_reference": _profile(scalar_profile_target),
        "stages": _profile_matmul_stages(
            left_matrix, right_matrix, 32, 32, 32
        ),
        "output_storage_strategies": _profile_output_storage_strategies(
            warmups=warmups, repetitions=repetitions
        ),
    }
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
