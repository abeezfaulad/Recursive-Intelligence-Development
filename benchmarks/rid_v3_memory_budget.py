"""Reproducible peak engine-managed payload measurements for RID v3.

Run from the repository root:
    python -m benchmarks.rid_v3_memory_budget --elements 100000 --iterations 5
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns
from typing import Callable

from prototypes.rid_v3.ops import add, multiply, sum
from prototypes.rid_v3.tensor import TensorEngine


def _storage_trial(elements: int, limit_bytes: int) -> dict[str, int]:
    engine = TensorEngine(limit_bytes)
    tensor = engine.tensor((1.0 for _ in range(elements)), (elements,))
    snapshot = engine.memory_snapshot()
    result = dict(snapshot)
    del tensor
    del engine
    gc.collect()
    return result


def _forward_trial(elements: int, limit_bytes: int) -> dict[str, int]:
    engine = TensorEngine(limit_bytes)
    left = engine.tensor((1.0 for _ in range(elements)), (elements,))
    right = engine.tensor((2.0 for _ in range(elements)), (elements,))
    product = multiply(left, right)
    shifted = add(product, left)
    total = sum(shifted)
    snapshot = engine.memory_snapshot()
    result = dict(snapshot)
    del total, shifted, product, right, left, engine
    gc.collect()
    return result


def _backward_trial(elements: int, limit_bytes: int) -> dict[str, int]:
    engine = TensorEngine(limit_bytes)
    variable = engine.tensor(
        (1.0 for _ in range(elements)), (elements,), requires_grad=True
    )
    squared = multiply(variable, variable)
    loss = sum(squared)
    loss.backward()
    snapshot = engine.memory_snapshot()
    result = dict(snapshot)
    del loss, squared, variable, engine
    gc.collect()
    return result


def _measure(
    trial: Callable[[int, int], dict[str, int]],
    *,
    elements: int,
    limit_bytes: int,
    iterations: int,
) -> dict[str, int]:
    peaks: list[int] = []
    durations_ns: list[int] = []
    last_snapshot: dict[str, int] = {}
    for _ in range(iterations):
        start = perf_counter_ns()
        last_snapshot = trial(elements, limit_bytes)
        durations_ns.append(perf_counter_ns() - start)
        peaks.append(last_snapshot["peak_reserved_bytes"])

    return {
        "peak_reserved_bytes_min": min(peaks),
        "peak_reserved_bytes_median": int(statistics.median(peaks)),
        "peak_reserved_bytes_max": max(peaks),
        "median_duration_ns": int(statistics.median(durations_ns)),
        "final_persistent_bytes": last_snapshot["persistent"],
        "final_autodiff_bytes": last_snapshot["autodiff"],
        "final_temporary_bytes": last_snapshot["temporary"],
        "final_pending_bytes": last_snapshot["pending"],
        "final_total_reserved_bytes": last_snapshot["total"],
    }


def run_benchmark(
    *,
    elements: int = 100_000,
    iterations: int = 5,
    memory_limit_mib: int = 256,
) -> dict[str, object]:
    for name, value, minimum in (
        ("elements", elements, 1),
        ("iterations", iterations, 1),
        ("memory_limit_mib", memory_limit_mib, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    limit_bytes = memory_limit_mib * 1024 * 1024
    workloads = {
        "persistent_storage": _storage_trial,
        "forward_operations": _forward_trial,
        "forward_and_backward": _backward_trial,
    }
    results = {
        name: _measure(
            trial,
            elements=elements,
            limit_bytes=limit_bytes,
            iterations=iterations,
        )
        for name, trial in workloads.items()
    }
    return {
        "benchmark": "rid-v3-engine-managed-memory-high-water",
        "environment": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "configuration": {
            "elements": elements,
            "dtype": "float64",
            "iterations": iterations,
            "memory_limit_bytes": limit_bytes,
        },
        "measurement_scope": (
            "logical payload bytes reserved by RID MemoryBudget; excludes Python "
            "object overhead, allocator metadata/capacity and process RSS"
        ),
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=100_000)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--memory-limit-mib", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = run_benchmark(
        elements=args.elements,
        iterations=args.iterations,
        memory_limit_mib=args.memory_limit_mib,
    )
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
