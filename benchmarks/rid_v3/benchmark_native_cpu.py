"""Compare the optional native CPU matmul backend with the scalar reference."""
from __future__ import annotations

import argparse
import json
import math
import time

from rid_v3 import TensorEngine, matmul
from rid_v3.kernels import enable_native_backend, use_backend


def _measure(operation, warmups: int, repetitions: int) -> tuple[float, list[float]]:
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - started)
    return sorted(samples)[len(samples) // 2], samples


def run(sizes: list[int], warmups: int, repetitions: int) -> dict[str, object]:
    try:
        enable_native_backend(select=False)
    except RuntimeError as exc:
        return {"available": False, "reason": str(exc), "results": []}

    results = []
    for size in sizes:
        engine = TensorEngine(max(64 * 1024 * 1024, size * size * 32))
        left = engine.tensor(
            ((row * 7 + column * 3) % 29 / 29.0
             for row in range(size) for column in range(size)),
            (size, size),
        )
        right = engine.tensor(
            ((row * 5 + column * 11) % 31 / 31.0
             for row in range(size) for column in range(size)),
            (size, size),
        )
        with use_backend("reference"):
            expected = matmul(left, right).to_flat_list()
            reference_median, reference_samples = _measure(
                lambda: matmul(left, right), warmups, repetitions,
            )
        with use_backend("native"):
            actual = matmul(left, right).to_flat_list()
            native_median, native_samples = _measure(
                lambda: matmul(left, right), warmups, repetitions,
            )
        if len(expected) != len(actual) or not all(
            math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)
            for a, b in zip(expected, actual, strict=True)
        ):
            raise AssertionError(f"native/reference mismatch for matrix size {size}")
        results.append({
            "size": size,
            "reference_median_seconds": reference_median,
            "native_median_seconds": native_median,
            "speedup": reference_median / native_median if native_median else None,
            "reference_samples_seconds": reference_samples,
            "native_samples_seconds": native_samples,
            "numerical_parity": True,
        })
    return {"available": True, "backend": "rid-cpu-native-c", "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--require-native", action="store_true",
        help="fail instead of reporting an unavailable optional extension",
    )
    args = parser.parse_args()
    if any(size <= 0 for size in args.sizes):
        parser.error("sizes must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions positive")
    report = run(args.sizes, args.warmups, args.repetitions)
    print(json.dumps(report, indent=2))
    if args.require_native and not report["available"]:
        raise SystemExit("native CPU extension is required for this qualification run")


if __name__ == "__main__":
    main()
