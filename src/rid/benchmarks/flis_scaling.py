"""Exact-versus-Hessian FLIS scaling and approximation audit.

The benchmark uses a deterministic polynomial loss with known derivatives.
It reports exact coalition evaluations (2**k), wall-clock runtime, and both
global and face-local certified error bounds. All derivative bounds are
analytically valid for this constructed objective only; real models must
supply independently justified bounds over the relevant full faces.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

from rid.core.flis import compute_flis
from rid.core.flis_approx import (
    _interaction_error_bound,
    approximate_flis_from_loss_derivatives,
)


def _objective_parameters(dimension: int):
    gradient = tuple(0.15 + 0.01 * index for index in range(dimension))
    hessian = tuple(
        tuple(
            (0.2 + 0.01 * i) if i == j else (0.03 / (1 + abs(i - j)))
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    cubic = 0.002
    return gradient, hessian, cubic


def _loss_for_mask(mask, gradient, hessian, cubic):
    values = tuple(1.0 if index in mask else 0.0 for index in range(len(gradient)))
    linear = sum(gradient[i] * values[i] for i in range(len(values)))
    quadratic = 0.5 * sum(
        values[i] * hessian[i][j] * values[j]
        for i in range(len(values)) for j in range(len(values))
    )
    third = cubic * sum(
        values[i] * values[j] * values[k]
        for i, j, k in itertools.combinations(range(len(values)), 3)
    )
    return linear + quadratic + third


def run_scaling_case(dimension: int) -> dict:
    """Compare exact Möbius interactions with certified Hessian approximations."""
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    gradient, hessian, cubic = _objective_parameters(dimension)
    identifiers = tuple(f"i{index}" for index in range(dimension))
    losses = {}
    start = time.perf_counter()
    for size in range(dimension + 1):
        for members in itertools.combinations(identifiers, size):
            indices = frozenset(int(item[1:]) for item in members)
            losses[frozenset(members)] = _loss_for_mask(
                indices, gradient, hessian, cubic
            )
    exact = compute_flis(losses, identifiers)
    elapsed = time.perf_counter() - start

    requested = [
        subset
        for order in range(1, min(3, dimension) + 1)
        for subset in itertools.combinations(range(dimension), order)
    ]
    # D^3 L has 6 * C(d,3) nonzero entries, each equal to cubic.
    # Its Frobenius norm is a valid upper bound on the trilinear operator norm.
    third_derivative_bound = (
        math.sqrt(6 * math.comb(dimension, 3)) * abs(cubic)
        if dimension >= 3 else 0.0
    )
    global_approximate = approximate_flis_from_loss_derivatives(
        gradient,
        hessian,
        third_derivative_bound=third_derivative_bound,
        subsets=requested,
    )
    # The constructed objective has no repeated-coordinate third partials,
    # and each distinct-coordinate third partial is exactly cubic.
    # These are face-uniform analytic bounds, not sampled derivative estimates.
    coordinatewise_bounds = {
        (index, index, index): 0.0 for index in range(dimension)
    }
    for left, right in itertools.combinations(range(dimension), 2):
        coordinatewise_bounds[(left, left, right)] = 0.0
        coordinatewise_bounds[(left, right, right)] = 0.0
    for triple in itertools.combinations(range(dimension), 3):
        coordinatewise_bounds[triple] = abs(cubic)

    approximate = approximate_flis_from_loss_derivatives(
        gradient,
        hessian,
        third_derivative_bound=third_derivative_bound,
        subsets=requested,
        coordinatewise_third_derivative_bounds=coordinatewise_bounds,
    )
    errors = []
    bounds = []
    global_taylor_bounds = []
    direct_ftc_bounds = []
    for subset, estimate in approximate.interactions.items():
        named = frozenset(identifiers[index] for index in subset)
        error = abs(exact.interactions[named] - estimate)
        local_bound = approximate.absolute_error_bounds[subset]
        direct_ftc_bound = global_approximate.absolute_error_bounds[subset]
        # Keep the older Taylor-sum metric stable for historical comparisons.
        # The approximation API now separately selects the tighter direct-FTC
        # certificate for orders >= 3.
        global_taylor_bound = _interaction_error_bound(
            len(subset), third_derivative_bound
        )
        # Verify each requested interaction against all reported certificates.
        if error > local_bound + 1e-12:
            raise AssertionError(
                f"interaction {sorted(subset)} exceeded its face-local analytic bound"
            )
        if error > global_taylor_bound + 1e-12:
            raise AssertionError(
                f"interaction {sorted(subset)} exceeded its legacy global Taylor bound"
            )
        if error > direct_ftc_bound + 1e-12:
            raise AssertionError(
                f"interaction {sorted(subset)} exceeded its direct-FTC global bound"
            )
        errors.append(error)
        bounds.append(local_bound)
        global_taylor_bounds.append(global_taylor_bound)
        direct_ftc_bounds.append(direct_ftc_bound)

    maximum_error = max(errors, default=0.0)
    maximum_bound = max(bounds, default=0.0)
    maximum_global_taylor_bound = max(global_taylor_bounds, default=0.0)
    maximum_direct_ftc_bound = max(direct_ftc_bounds, default=0.0)
    return {
        "interventions": dimension,
        "coalition_evaluations": 2 ** dimension,
        "exact_wall_seconds": elapsed,
        "requested_approximation_interactions": len(requested),
        "max_abs_error": maximum_error,
        "max_certified_error_bound": maximum_bound,
        "max_global_certified_error_bound": maximum_global_taylor_bound,
        "max_direct_ftc_certified_error_bound": maximum_direct_ftc_bound,
        "certified_interactions_checked": len(errors),
    }


def run_scaling(max_interventions: int = 12) -> list[dict]:
    if isinstance(max_interventions, bool) or not isinstance(max_interventions, int):
        raise ValueError("max_interventions must be an integer")
    if not 1 <= max_interventions <= 16:
        raise ValueError("max_interventions must be in [1, 16]")
    return [run_scaling_case(k) for k in range(1, max_interventions + 1)]


def write_results(rows, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "rid_flis_scaling.csv"
    json_path = output / "rid_flis_scaling.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps({
        "status": "synthetic_algorithmic_scaling",
        "warning": (
            "Timing is machine-dependent. Taylor, direct-FTC, and face-local derivative "
            "bounds are valid for this constructed objective only, not arbitrary learned models. "
            "The legacy Taylor field is retained for historical comparison."
        ),
        "results": rows,
    }, indent=2), encoding="utf-8")
    return csv_path, json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-interventions", type=int, default=12)
    parser.add_argument("--output-dir", default="benchmark-results")
    args = parser.parse_args(argv)
    rows = run_scaling(args.max_interventions)
    paths = write_results(rows, args.output_dir)
    print("k | exact coalitions | exact seconds | max error | local bound | legacy Taylor | direct FTC")
    for row in rows:
        print(
            f"{row['interventions']} | {row['coalition_evaluations']} | "
            f"{row['exact_wall_seconds']:.6f} | {row['max_abs_error']:.6g} | "
            f"{row['max_certified_error_bound']:.6g} | "
            f"{row['max_global_certified_error_bound']:.6g} | "
            f"{row['max_direct_ftc_certified_error_bound']:.6g}"
        )
    print("Artifacts:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
