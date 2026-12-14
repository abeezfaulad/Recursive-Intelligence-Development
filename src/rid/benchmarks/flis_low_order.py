"""Benchmark cached exact low-order FLIS against the full 2**d reference.

The objective is a deterministic synthetic multilinear improvement function
with interactions through order three. Timings are machine-dependent; the
coalition-evaluation counts are exact and do not establish model-level speedups.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

from rid.core.flis import compute_flis, compute_low_order_flis
from rid.benchmarks.flis_decision_quality import audit_flis_decision_quality


def _objective_coefficients(dimension: int):
    singleton = {i: 0.13 * (i + 1) for i in range(dimension)}
    pairs = {
        (i, j): 0.007 * (i + 1) * (j + 2)
        for i, j in itertools.combinations(range(dimension), 2)
    }
    triples = {
        (i, j, k): 0.0003 * (i + 1) * (j + 1) * (k + 1)
        for i, j, k in itertools.combinations(range(dimension), 3)
    }
    return singleton, pairs, triples


def _loss_for_coalition(coalition, baseline, singleton, pairs, triples):
    active = frozenset(coalition)
    improvement_terms = [singleton[index] for index in active]
    improvement_terms.extend(
        value for (left, right), value in pairs.items()
        if left in active and right in active
    )
    improvement_terms.extend(
        value for (left, middle, right), value in triples.items()
        if left in active and middle in active and right in active
    )
    return baseline - math.fsum(improvement_terms)


def run_low_order_case(dimension: int, *, max_order: int = 3) -> dict:
    """Compare shared-corner low-order evaluation with all-coalition FLIS."""
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if isinstance(max_order, bool) or not isinstance(max_order, int) or not 1 <= max_order <= 3:
        raise ValueError("max_order must be an integer in [1, 3]")

    items = tuple(range(dimension))
    baseline = 50.0
    singleton, pairs, triples = _objective_coefficients(dimension)

    def evaluate(coalition):
        return _loss_for_coalition(coalition, baseline, singleton, pairs, triples)

    low_start = time.perf_counter()
    low = compute_low_order_flis(evaluate, items, max_order=max_order)
    low_seconds = time.perf_counter() - low_start

    full_start = time.perf_counter()
    full_losses = {
        frozenset(members): evaluate(frozenset(members))
        for size in range(dimension + 1)
        for members in itertools.combinations(items, size)
    }
    full = compute_flis(full_losses, items)
    full_seconds = time.perf_counter() - full_start

    differences = [
        abs(full.interactions[coalition] - estimate)
        for coalition, estimate in low.interactions.items()
    ]
    maximum_difference = max(differences, default=0.0)
    full_corners = 1 << dimension
    ratio = full_corners / low.coalition_evaluations
    exact_low_order_scores = {
        coalition: full.interactions[coalition]
        for coalition in low.interactions
    }
    decision_quality = audit_flis_decision_quality(
        exact_low_order_scores,
        low.interactions,
        exact_evaluations=full_corners,
        estimated_evaluations=low.coalition_evaluations,
    )

    return {
        "interventions": dimension,
        "max_order": low.max_order,
        "low_order_interactions": len(low.interactions),
        "low_order_coalition_evaluations": low.coalition_evaluations,
        "full_exact_coalition_evaluations": full_corners,
        "full_to_low_order_evaluation_ratio": ratio,
        "low_order_wall_seconds": low_seconds,
        "full_exact_wall_seconds": full_seconds,
        "measured_wall_speedup": (
            full_seconds / low_seconds if low_seconds > 0.0 else None
        ),
        "max_abs_interaction_difference": maximum_difference,
        "low_order_interactions_checked": len(differences),
        "low_order_candidate_count": decision_quality.candidate_count,
        "low_order_rank_correlation": decision_quality.spearman_rank_correlation,
        "low_order_top_candidate_agreement": decision_quality.top_candidate_agreement,
        "low_order_selection_regret": decision_quality.selection_regret,
        "low_order_estimated_to_exact_call_ratio": (
            decision_quality.estimated_to_exact_call_ratio
        ),
    }


def run_low_order_scaling(
    max_interventions: int = 12,
    *,
    max_order: int = 3,
) -> list[dict]:
    if isinstance(max_interventions, bool) or not isinstance(max_interventions, int):
        raise ValueError("max_interventions must be an integer")
    if not 1 <= max_interventions <= 16:
        raise ValueError("max_interventions must be in [1, 16]")
    return [
        run_low_order_case(dimension, max_order=max_order)
        for dimension in range(1, max_interventions + 1)
    ]


def write_low_order_results(rows, output_dir):
    if not rows:
        raise ValueError("rows must not be empty")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "rid_flis_low_order_scaling.csv"
    json_path = output / "rid_flis_low_order_scaling.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps(
            {
                "status": "synthetic_exact_low_order_algorithmic_scaling",
                "warning": (
                    "Coalition counts are exact for the implemented algorithms. "
                    "Wall-clock timings depend on hardware and the synthetic loss "
                    "evaluator; they do not establish a model-level speedup or "
                    "validate approximate FLIS certificates."
                ),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return csv_path, json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-interventions", type=int, default=12)
    parser.add_argument("--max-order", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output-dir", default="benchmark-results")
    args = parser.parse_args(argv)

    rows = run_low_order_scaling(
        args.max_interventions,
        max_order=args.max_order,
    )
    paths = write_low_order_results(rows, args.output_dir)
    print(
        "d | order | low-order corners | full corners | ratio | "
        "low seconds | full seconds | max dividend diff"
    )
    for row in rows:
        print(
            f"{row['interventions']} | {row['max_order']} | "
            f"{row['low_order_coalition_evaluations']} | "
            f"{row['full_exact_coalition_evaluations']} | "
            f"{row['full_to_low_order_evaluation_ratio']:.3f} | "
            f"{row['low_order_wall_seconds']:.6f} | "
            f"{row['full_exact_wall_seconds']:.6f} | "
            f"{row['max_abs_interaction_difference']:.3g}"
        )
    print("Artifacts:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
