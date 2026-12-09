"""Descriptive microbenchmark for RID's module-integration overhead.

Compares a direct RIDFramework validated run with the full RIDPipeline path
(SDPE registration/review plus the same SFS, ASSE and LKR work). CKEE is
measured separately because scenario comparison is an optional side path,
not part of candidate acceptance. Results are environment-specific and are
not a performance claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from rid.ckee import ScenarioOutcome, compare_scenarios
from rid.core.evaluation import Candidate
from rid.engine import RIDFramework
from rid.pipeline import RIDPipeline
from rid.sdpe import Hypothesis


SAMPLES = {
    "future_gains": [0.80, 0.84, 0.82, 0.83],
    "old_task_damages": [0.00, 0.01, 0.00, 0.01],
}


def _evaluate(_candidate):
    return SAMPLES


def _direct_engine_run():
    framework = RIDFramework({"revision": 0}, retention_budget=0.1)
    candidate = Candidate("bench-candidate", "integration benchmark")
    return framework.evaluate_and_apply_validated(
        [candidate], _evaluate, _evaluate
    )


def _full_pipeline_run():
    pipeline = RIDPipeline({"revision": 0})
    pipeline.register_proposal(
        Candidate("bench-candidate", "integration benchmark"),
        Hypothesis("bench-hypothesis", "candidate improves future-task utility"),
        ["fixture:benchmark", "protocol:paired-evaluation"],
    )
    pipeline.review_hypothesis(
        "bench-hypothesis", accepted=True, note="benchmark-only review fixture"
    )
    return pipeline.run_validated(_evaluate, _evaluate)


def _measure(callable_, *, warmup: int, iterations: int):
    for _ in range(warmup):
        callable_()
    observations = []
    for _ in range(iterations):
        start = perf_counter_ns()
        callable_()
        observations.append(perf_counter_ns() - start)
    ordered = sorted(observations)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "median_ns": int(median(observations)),
        "p95_ns": int(p95),
    }


def run_benchmark(*, warmup: int = 20, iterations: int = 200):
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    direct = _measure(_direct_engine_run, warmup=warmup, iterations=iterations)
    pipeline = _measure(_full_pipeline_run, warmup=warmup, iterations=iterations)
    ckee = _measure(
        lambda: compare_scenarios(
            ScenarioOutcome("base", "baseline", 0.25, True),
            ScenarioOutcome("alt", "alternative", 0.31, False),
        ),
        warmup=warmup,
        iterations=iterations,
    )
    delta = pipeline["median_ns"] - direct["median_ns"]
    overhead_pct = (
        (delta / direct["median_ns"]) * 100
        if direct["median_ns"] > 0 else None
    )
    return {
        "benchmark": "rid-five-module-integration-overhead",
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "direct_validated_engine": direct,
        "full_five_module_pipeline": pipeline,
        "pipeline_incremental_median_ns": delta,
        "pipeline_incremental_overhead_percent": overhead_pct,
        "ckee_descriptive_comparison": ckee,
        "interpretation": (
            "descriptive microbenchmark only; no fixed performance threshold "
            "and no scientific or superiority claim"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = run_benchmark(warmup=args.warmup, iterations=args.iterations)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
