"""Focused RID v3 batched-matmul baseline benchmark.

Measures the public RID operation against an independent scalar oracle.
Includes ordinary batches and broadcasted left-hand batches. This is a
measurement tool, not an optimization or a performance guarantee.

Run:
    python -m benchmarks.rid_v3.benchmark_batched_matmul
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time

from prototypes.rid_v3.dtype import DType
from prototypes.rid_v3.linalg import matmul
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


def _values(count: int, modulus: int, scale: float) -> list[float]:
    return [float((index * 7 + 3) % modulus) / scale for index in range(count)]


def _scalar_reference(
    left: Tensor,
    right: Tensor,
    *,
    batch: int,
    left_batch: int,
    rows: int,
    inner: int,
    columns: int,
) -> list[float]:
    """Independent ordered scalar oracle for (B,M,K) @ (B,K,N)."""
    output = []
    for batch_index in range(batch):
        source_batch = 0 if left_batch == 1 else batch_index
        for row in range(rows):
            for column in range(columns):
                total = 0.0
                for reduction_index in range(inner):
                    left_index = (
                        (source_batch * rows + row) * inner + reduction_index
                    )
                    right_index = (
                        (batch_index * inner + reduction_index) * columns
                        + column
                    )
                    total += (
                        left._read_flat(left_index)
                        * right._read_flat(right_index)
                    )
                output.append(total)
    return output


def run(*, warmups: int = 2, repetitions: int = 7) -> dict[str, object]:
    if warmups < 0 or repetitions < 1:
        raise ValueError("warmups must be >= 0 and repetitions must be >= 1")

    cases = (
        # batch, left_batch, rows, inner, columns
        (2, 2, 8, 8, 8),
        (4, 4, 16, 16, 16),
        (8, 1, 16, 16, 16),
        (2, 2, 32, 16, 24),
        # Cross the contiguous-kernel column tile boundary.
        (2, 2, 8, 16, 257),
    )
    report: dict[str, object] = {
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "backend": "rid-cpu-reference",
            "warmups": warmups,
            "repetitions": repetitions,
        },
        "results": [],
    }

    results = []
    for batch, left_batch, rows, inner, columns in cases:
        left_shape = (left_batch, rows, inner)
        right_shape = (batch, inner, columns)
        left = Tensor.from_flat(
            _values(left_batch * rows * inner, 29, 17.0),
            left_shape,
            dtype=DType.FLOAT64,
        )
        right = Tensor.from_flat(
            _values(batch * inner * columns, 31, 19.0),
            right_shape,
            dtype=DType.FLOAT64,
        )

        def dispatched():
            return matmul(left, right).to_flat_list()

        def scalar():
            return _scalar_reference(
                left,
                right,
                batch=batch,
                left_batch=left_batch,
                rows=rows,
                inner=inner,
                columns=columns,
            )

        expected = scalar()
        actual = dispatched()
        if actual != expected:
            raise AssertionError(
                "batched matmul differs from scalar reference for "
                f"batch={batch}, left_batch={left_batch}, "
                f"shape=({rows},{inner})@({inner},{columns})"
            )

        results.append({
            "batch": batch,
            "left_batch": left_batch,
            "matrix_shape": [rows, inner, columns],
            "output_elements": batch * rows * columns,
            "correctness": "exact_match",
            "rid_batched_matmul": _measure(
                dispatched, warmups=warmups, repetitions=repetitions
            ),
            "scalar_reference": _measure(
                scalar, warmups=warmups, repetitions=repetitions
            ),
        })

    report["results"] = results
    report["interpretation"] = (
        "Timings include public operation dispatch and output materialization. "
        "They are local baselines for comparing future RID-owned kernel changes; "
        "they are not isolated kernel timings or cross-machine guarantees."
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(
        run(warmups=args.warmups, repetitions=args.repetitions),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
