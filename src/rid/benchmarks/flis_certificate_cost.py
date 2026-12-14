"""Measure derivative and certificate construction costs for synthetic FLIS.

This benchmark uses a declared smooth multilinear polynomial whose Boolean
corners define the exact finite coalition table. Its derivative bounds are
analytic for this constructed objective only. Timing is machine-dependent and
does not establish a learned-model certificate or model-level speedup.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import time

from rid.core.flis import compute_flis, compute_low_order_flis
from rid.core.flis_approx import (
    FullFaceThirdDerivativeCertificate,
    approximate_flis_from_loss_derivatives,
)


def _build_objective(dimension: int):
    """Create a C-infinity polynomial of degree at most three.

    L(x) = b + g'x + 1/2 x'Hx + sum_{i<j<k} c_ijk x_i x_j x_k.
    """
    baseline = 40.0
    gradient = tuple(0.11 + 0.01 * i for i in range(dimension))
    hessian = tuple(
        tuple(
            0.18 + 0.005 * i if i == j
            else 0.015 / (1 + abs(i - j))
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    cubic = {
        triple: 0.0002 * (triple[0] + 1) * (triple[1] + 2) * (triple[2] + 1)
        for triple in combinations(range(dimension), 3)
    }
    return baseline, gradient, hessian, cubic


def _loss_for_coalition(coalition, baseline, gradient, hessian, cubic):
    active = frozenset(coalition)
    linear = math.fsum(gradient[i] for i in active)
    quadratic = 0.5 * math.fsum(
        hessian[i][j]
        for i in active
        for j in active
    )
    third = math.fsum(
        coefficient
        for triple, coefficient in cubic.items()
        if set(triple).issubset(active)
    )
    result = baseline + linear + quadratic + third
    if not math.isfinite(result):
        raise ValueError("synthetic objective loss exceeds finite numeric range")
    return result


def _build_baseline_derivatives(dimension: int):
    """Construct exact analytical gradient/Hessian arrays for L at zero."""
    gradient = tuple(0.11 + 0.01 * i for i in range(dimension))
    hessian = tuple(
        tuple(
            0.18 + 0.005 * i if i == j
            else 0.015 / (1 + abs(i - j))
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    return gradient, hessian


def _build_global_m3_certificate(cubic_coefficients) -> float:
    """Use the Frobenius norm of D3 L as an operator-norm upper bound.

    Each distinct mixed third partial c_ijk appears in six tensor positions.
    The polynomial has no repeated-coordinate third partials.
    """
    squared_frobenius = 6.0 * math.fsum(
        coefficient * coefficient for coefficient in cubic_coefficients.values()
    )
    result = math.sqrt(squared_frobenius)
    if not math.isfinite(result):
        raise ValueError("synthetic M3 certificate exceeds finite range")
    return result


def _build_local_certificates(dimension: int, cubic_coefficients):
    """Build complete local certificates for every requested interaction."""
    coordinatewise = {
        (index, index, index): 0.0
        for index in range(dimension)
    }
    for left, right in combinations(range(dimension), 2):
        coordinatewise[(left, left, right)] = 0.0
        coordinatewise[(left, right, right)] = 0.0
    for triple, coefficient in cubic_coefficients.items():
        coordinatewise[triple] = abs(coefficient)

    full_face = []
    candidate_partials_considered = 0
    for order in range(4, dimension + 1):
        for face in combinations(range(dimension), order):
            triples = tuple(combinations(face, 3))
            candidate_partials_considered += len(triples)
            # Select the tightest analytic coordinate-partial supremum on
            # this complete face. The derivative is constant for this cubic.
            selected = min(triples, key=lambda triple: abs(cubic_coefficients[triple]))
            full_face.append(
                FullFaceThirdDerivativeCertificate(
                    derivative_multi_index=selected,
                    face_coordinates=face,
                    bound=abs(cubic_coefficients[selected]),
                    norm="absolute_coordinate_partial",
                    proof_method="analytic_polynomial_coefficients",
                    provenance="constructed smooth multilinear benchmark",
                    verification_state="caller_asserted",
                )
            )
    return coordinatewise, tuple(full_face), candidate_partials_considered


def _all_nonempty_subsets(dimension: int):
    return tuple(
        subset
        for order in range(1, dimension + 1)
        for subset in combinations(range(dimension), order)
    )


def run_certificate_cost_case(dimension: int) -> dict:
    """Measure global versus face-local P2 certificates plus exact references."""
    if isinstance(dimension, bool) or not isinstance(dimension, int) or not 1 <= dimension <= 10:
        raise ValueError("dimension must be an integer in [1, 10]")

    baseline, objective_gradient, objective_hessian, cubic = _build_objective(dimension)

    derivative_start = time.perf_counter()
    gradient, hessian = _build_baseline_derivatives(dimension)
    derivative_seconds = time.perf_counter() - derivative_start

    m3_start = time.perf_counter()
    global_m3 = _build_global_m3_certificate(cubic)
    m3_seconds = time.perf_counter() - m3_start

    local_start = time.perf_counter()
    coordinatewise, full_face_certificates, partial_candidates = (
        _build_local_certificates(dimension, cubic)
    )
    local_certificate_seconds = time.perf_counter() - local_start

    requested = _all_nonempty_subsets(dimension)
    full_face_requested = sum(1 for subset in requested if len(subset) >= 4)

    def evaluate(coalition):
        return _loss_for_coalition(coalition, baseline, objective_gradient, objective_hessian, cubic)

    low_start = time.perf_counter()
    low_order = compute_low_order_flis(evaluate, tuple(range(dimension)), max_order=3)
    low_seconds = time.perf_counter() - low_start

    full_start = time.perf_counter()
    losses = {
        frozenset(members): evaluate(frozenset(members))
        for order in range(dimension + 1)
        for members in combinations(range(dimension), order)
    }
    exact = compute_flis(losses, tuple(range(dimension)))
    full_seconds = time.perf_counter() - full_start

    global_start = time.perf_counter()
    global_result = approximate_flis_from_loss_derivatives(
        gradient,
        hessian,
        third_derivative_bound=global_m3,
        subsets=requested,
    )
    global_processing_seconds = time.perf_counter() - global_start

    face_start = time.perf_counter()
    face_result = approximate_flis_from_loss_derivatives(
        gradient,
        hessian,
        third_derivative_bound=global_m3,
        subsets=requested,
        coordinatewise_third_derivative_bounds=coordinatewise,
        full_face_third_derivative_certificates=full_face_certificates,
    )
    face_processing_seconds = time.perf_counter() - face_start

    global_bounds = []
    face_bounds = []
    per_order = {}
    all_within_bounds = True
    for subset in requested:
        key = frozenset(subset)
        actual = exact.interactions[key]
        global_estimate = global_result.interactions[key]
        face_estimate = face_result.interactions[key]
        global_bound = global_result.absolute_error_bounds[key]
        face_bound = face_result.absolute_error_bounds[key]
        global_error = abs(actual - global_estimate)
        face_error = abs(actual - face_estimate)
        if global_error > global_bound + 1e-12 or face_error > face_bound + 1e-12:
            all_within_bounds = False
        global_bounds.append(global_bound)
        face_bounds.append(face_bound)
        order = len(subset)
        bucket = per_order.setdefault(order, {"count": 0, "global_bound_sum": 0.0, "face_bound_sum": 0.0})
        bucket["count"] += 1
        bucket["global_bound_sum"] += global_bound
        bucket["face_bound_sum"] += face_bound

    per_order_summary = {
        str(order): {
            "interaction_count": values["count"],
            "mean_global_bound": values["global_bound_sum"] / values["count"],
            "mean_face_bound": values["face_bound_sum"] / values["count"],
        }
        for order, values in per_order.items()
    }

    low_order_corner_count = low_order.coalition_evaluations
    full_corner_count = 1 << dimension
    mean_global = math.fsum(global_bounds) / len(global_bounds)
    mean_face = math.fsum(face_bounds) / len(face_bounds)

    return {
        "interventions": dimension,
        "requested_interaction_count": len(requested),
        "baseline_gradient_entries": len(gradient),
        "baseline_hessian_entries": dimension * dimension,
        "distinct_nonzero_third_partials": len(cubic),
        "third_tensor_nonzero_ordered_entries": 6 * len(cubic),
        "global_m3_frobenius_certificate": global_m3,
        "full_face_certificate_count": len(full_face_certificates),
        "full_face_partial_candidates_considered": partial_candidates,
        "global_m3_is_analytically_valid_for_constructed_objective": True,
        "derivative_construction_seconds": derivative_seconds,
        "global_m3_certificate_construction_seconds": m3_seconds,
        "full_face_certificate_construction_seconds": local_certificate_seconds,
        "global_p2_processing_seconds": global_processing_seconds,
        "face_local_p2_processing_seconds": face_processing_seconds,
        "low_order_exact_coalition_evaluations": low_order_corner_count,
        "full_exact_coalition_evaluations": full_corner_count,
        "low_order_exact_seconds": low_seconds,
        "full_exact_seconds": full_seconds,
        "low_order_to_full_call_ratio": low_order_corner_count / full_corner_count,
        "mean_global_error_bound": mean_global,
        "mean_face_certified_error_bound": mean_face,
        "mean_face_to_global_bound_ratio": (
            mean_face / mean_global if mean_global > 0.0 else 0.0
        ),
        "max_global_error_bound": max(global_bounds, default=0.0),
        "max_face_certified_error_bound": max(face_bounds, default=0.0),
        "all_exact_interactions_within_both_reported_bounds": all_within_bounds,
        "bound_summary_by_order": per_order_summary,
    }


def run_certificate_cost_scaling(max_interventions: int = 8) -> list[dict]:
    if isinstance(max_interventions, bool) or not isinstance(max_interventions, int):
        raise ValueError("max_interventions must be an integer")
    if not 1 <= max_interventions <= 10:
        raise ValueError("max_interventions must be in [1, 10]")
    return [
        run_certificate_cost_case(dimension)
        for dimension in range(1, max_interventions + 1)
    ]


def write_results(rows, output_dir):
    if not rows:
        raise ValueError("rows must not be empty")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "rid_flis_certificate_cost.csv"
    json_path = output / "rid_flis_certificate_cost.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                key for key, value in rows[0].items()
                if not isinstance(value, dict)
            ],
        )
        writer.writeheader()
        writer.writerows([
            {key: value for key, value in row.items() if not isinstance(value, dict)}
            for row in rows
        ])
    json_path.write_text(
        json.dumps(
            {
                "status": "synthetic_analytic_certificate_cost_audit",
                "warning": (
                    "This benchmark uses a constructed smooth polynomial with "
                    "analytically known derivatives and suprema. Wall-clock "
                    "timings are machine-dependent and only characterize this "
                    "implementation and objective. They do not certify learned "
                    "models or establish transfer or real-model cost savings."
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
    parser.add_argument("--max-interventions", type=int, default=8)
    parser.add_argument("--output-dir", default="benchmark-results")
    args = parser.parse_args(argv)
    rows = run_certificate_cost_scaling(args.max_interventions)
    paths = write_results(rows, args.output_dir)
    print(
        "d | global M3 seconds | full-face certificate seconds | "
        "global P2 seconds | face P2 seconds | low-order/full corners"
    )
    for row in rows:
        print(
            f"{row['interventions']} | "
            f"{row['global_m3_certificate_construction_seconds']:.6g} | "
            f"{row['full_face_certificate_construction_seconds']:.6g} | "
            f"{row['global_p2_processing_seconds']:.6g} | "
            f"{row['face_local_p2_processing_seconds']:.6g} | "
            f"{row['low_order_exact_coalition_evaluations']}/"
            f"{row['full_exact_coalition_evaluations']}"
        )
    print("Artifacts:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
