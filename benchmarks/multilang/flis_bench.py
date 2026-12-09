#!/usr/bin/env python3
"""Reproducible Python timing harness for the shared finite-set FLIS kernel."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rid.core import compute_flis  # noqa: E402


def build_case(n: int):
    interventions = [f"v{index:03d}" for index in range(n)]
    losses = {}
    for mask in range(1 << n):
        selected = [index for index in range(n) if mask & (1 << index)]
        coalition = frozenset(interventions[index] for index in selected)
        singleton_gain = sum(3 * index + 1 for index in selected)
        pair_cost = sum(
            (left + right) % 5
            for position, left in enumerate(selected)
            for right in selected[position + 1 :]
        )
        losses[coalition] = 1_000_000.0 - singleton_gain + pair_cost
    return losses, interventions


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-n", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_n <= 20 or args.iterations < 3 or args.warmups < 0:
        parser.error("require 1 <= max-n <= 20, iterations >= 3, warmups >= 0")

    sizes = [n for n in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20) if n <= args.max_n]
    cases = []
    for n in sizes:
        losses, interventions = build_case(n)
        for _ in range(args.warmups):
            compute_flis(losses, interventions)
        samples = []
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            compute_flis(losses, interventions)
            samples.append((time.perf_counter_ns() - start) / 1_000.0)
        cases.append({
            "interventions": n,
            "coalitions": 1 << n,
            "median_us": statistics.median(samples),
            "p95_us": percentile95(samples),
            "iterations": args.iterations,
        })

    report = {
        "benchmark": "rid-finite-set-flis-v2",
        "language": "python",
        "runtime": platform.python_version(),
        "implementation": "ridpy source checkout",
        "os": platform.platform(),
        "machine": platform.machine(),
        "warmups": args.warmups,
        "cases": cases,
        "timed_region": "compute_flis on prebuilt complete coalition-loss mapping",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
