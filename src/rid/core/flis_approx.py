"""Conditional second-order Taylor approximation to finite-set FLIS interactions.

The deterministic intervals are valid only if the caller-supplied uniform
third-derivative and derivative-estimation bounds are valid on their stated
domains. This module checks arithmetic consistency, not the truth of those
mathematical assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import comb, fsum, isfinite, nextafter, inf
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class FLISApproximation:
    """Second-order FLIS estimates and conditional deterministic error bounds.

    Keys are non-empty frozensets of zero-based intervention coordinates.
    interval(subset) returns the interval implied by the caller-supplied
    derivative bounds. The interval is mathematically valid only when every
    supplied bound is valid over its stated domain. The implementation cannot
    certify that assumption. These are deterministic, not statistical, bounds.
    """

    dimension: int
    interactions: Mapping[frozenset[int], float]
    absolute_error_bounds: Mapping[frozenset[int], float]
    third_derivative_bound: float
    taylor_order: int = 2
    bound_methods: Mapping[frozenset[int], str] = field(default_factory=dict)
    face_local_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    gradient_error_bounds: tuple[float, ...] = ()
    hessian_error_bounds: tuple[tuple[float, ...], ...] = ()

    def interval(self, subset: Iterable[int]) -> tuple[float, float]:
        """Return the conditional estimate ± remainder-bound interval."""
        key = frozenset(subset)
        if key not in self.interactions:
            raise KeyError(f"interaction {sorted(key)!r} was not requested")
        estimate = _finite_float(self.interactions[key], "FLIS interaction estimate")
        error = _finite_float(self.absolute_error_bounds[key], "FLIS interaction error bound")
        if error < 0:
            raise ValueError("FLIS interaction error bound must be non-negative")
        lower_raw, upper_raw = estimate - error, estimate + error
        if not isfinite(lower_raw) or not isfinite(upper_raw):
            raise ValueError("FLIS interval exceeds finite numeric range")
        # Enclose the rounded endpoint arithmetic outwards by one representable step.
        return nextafter(lower_raw, -inf), nextafter(upper_raw, inf)


def _up(value: float) -> float:
    """Round a finite non-negative floating result one representable step upward."""
    if value == 0.0:
        return 0.0
    if not isfinite(value) or value < 0.0:
        raise ValueError("outward-rounded bound exceeds finite numeric range")
    result = nextafter(value, inf)
    if not isfinite(result):
        raise ValueError("outward-rounded bound exceeds finite numeric range")
    return result


def _add_up(left: float, right: float) -> float:
    return _up(left + right)


def _finite_float(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _normalize_derivatives(
    loss_gradient: Sequence[float],
    loss_hessian: Sequence[Sequence[float]],
    symmetry_tolerance: float,
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    gradient = tuple(_finite_float(value, "loss_gradient entry") for value in loss_gradient)
    dimension = len(gradient)
    if dimension == 0:
        raise ValueError("at least one intervention coordinate is required")

    rows = tuple(tuple(row) for row in loss_hessian)
    if len(rows) != dimension or any(len(row) != dimension for row in rows):
        raise ValueError("loss_hessian must be a square matrix matching loss_gradient")

    hessian = tuple(
        tuple(_finite_float(value, "loss_hessian entry") for value in row)
        for row in rows
    )
    tolerance = _finite_float(symmetry_tolerance, "symmetry_tolerance")
    if tolerance < 0:
        raise ValueError("symmetry_tolerance must be non-negative")

    for i in range(dimension):
        for j in range(i + 1, dimension):
            if abs(hessian[i][j] - hessian[j][i]) > tolerance:
                raise ValueError("loss_hessian must be symmetric within symmetry_tolerance")

    # Remove harmless floating-point asymmetry after validating it.
    symmetric = tuple(
        tuple(hessian[i][j] / 2.0 + hessian[j][i] / 2.0 for j in range(dimension))
        for i in range(dimension)
    )
    return gradient, symmetric


def _normalize_subsets(
    subsets: Iterable[Iterable[int]] | None,
    dimension: int,
) -> tuple[frozenset[int], ...]:
    if subsets is None:
        return tuple(
            frozenset(group)
            for order in (1, 2)
            for group in combinations(range(dimension), order)
        )

    normalized: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    for raw_subset in subsets:
        members = tuple(raw_subset)
        if not members:
            raise ValueError("requested interactions must be non-empty")
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in members
        ):
            raise ValueError("intervention indices must be integers")
        subset = frozenset(members)
        if len(subset) != len(members):
            raise ValueError("requested interaction contains duplicate indices")
        if any(index < 0 or index >= dimension for index in subset):
            raise ValueError("requested interaction contains an out-of-range index")
        if subset in seen:
            raise ValueError("requested interactions must be unique")
        seen.add(subset)
        normalized.append(subset)
    return tuple(normalized)


def _interaction_error_bound(order: int, third_derivative_bound: float) -> float:
    """Bound the alternating sum of Taylor remainders at all subset corners."""
    if third_derivative_bound == 0.0:
        return 0.0
    try:
        terms = [
            _up(_up(float(comb(order, size))) * _up(size ** 1.5))
            for size in range(1, order + 1)
        ]
        corner_norm_sum = _up(fsum(terms))
        bound = _up(third_derivative_bound * _up(corner_norm_sum / 6.0))
    except OverflowError as exc:
        raise ValueError("requested interaction order exceeds finite bound range") from exc
    if not isfinite(bound):
        raise ValueError("requested interaction order exceeds finite bound range")
    return bound


def _normalize_coordinatewise_third_derivative_bounds(
    bounds: Mapping[tuple[int, int, int], float] | None,
    dimension: int,
) -> Mapping[tuple[int, int, int], float]:
    """Normalize caller-supplied coordinatewise third-partial bounds.

    A key is a multiset of three intervention indices. Its value must bound
    the absolute mixed partial uniformly on the face spanned by those indices.
    """
    if bounds is None:
        return MappingProxyType({})
    normalized: dict[tuple[int, int, int], float] = {}
    for raw_key, raw_value in bounds.items():
        try:
            members = tuple(raw_key)
        except TypeError as exc:
            raise ValueError(
                "coordinatewise derivative keys must contain three indices"
            ) from exc
        if len(members) != 3:
            raise ValueError("coordinatewise derivative keys must contain three indices")
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in members
        ):
            raise ValueError("coordinatewise derivative indices must be integers")
        if any(index < 0 or index >= dimension for index in members):
            raise ValueError("coordinatewise derivative index is out of range")
        key = tuple(sorted(members))
        if key in normalized:
            raise ValueError("coordinatewise derivative keys contain duplicates")
        value = _finite_float(raw_value, "coordinatewise third-derivative bound")
        if value < 0:
            raise ValueError("coordinatewise third-derivative bounds must be non-negative")
        normalized[key] = value
    return MappingProxyType(normalized)


def _local_interaction_error_bound(
    members: tuple[int, ...],
    bounds: Mapping[tuple[int, int, int], float],
) -> float | None:
    """Return a conditional face-local bound when partial bounds are supplied."""
    if len(members) == 1:
        value = bounds.get((members[0],) * 3)
        return None if value is None else _up(value / 6.0)
    if len(members) == 2:
        left, right = members
        first = bounds.get((left, left, right))
        second = bounds.get((left, right, right))
        if first is None or second is None:
            return None
        return _add_up(_up(first / 2.0), _up(second / 2.0))
    if len(members) == 3:
        value = bounds.get(members)
        return None if value is None else _up(value)
    return None


def approximate_flis_from_loss_derivatives(
    loss_gradient: Sequence[float],
    loss_hessian: Sequence[Sequence[float]],
    *,
    third_derivative_bound: float,
    subsets: Iterable[Iterable[int]] | None = None,
    symmetry_tolerance: float = 1e-8,
    coordinatewise_third_derivative_bounds: Mapping[tuple[int, int, int], float] | None = None,
    gradient_error_bounds: Sequence[float] | None = None,
    hessian_error_bounds: Sequence[Sequence[float]] | None = None,
) -> FLISApproximation:
    """Approximate loss-based FLIS interactions with a conditional Taylor bound.

    Derivatives are evaluated at the no-intervention baseline x=0. Each
    intervention is represented by a binary coordinate x_i in {0, 1}.
    third_derivative_bound must be a valid upper bound M3 on the operator
    norm of D^3 L(x), uniformly for every x in [0, 1]^dimension.

    The second-order Taylor polynomial gives the following improvement
    interactions (where improvement is baseline loss minus coalition loss):

    * singleton {i}: -gradient[i] - 0.5 * hessian[i][i]
    * pair {i,j}: -hessian[i][j]
    * order three or higher: 0

    For a requested subset B of size k, the absolute truncation error is at
    most (M3/6) * sum_{m=1}^k binom(k,m) * m^(3/2). This follows by applying
    the multivariate Taylor remainder bound at every Boolean corner 1_S,
    S subseteq B, and summing the absolute Mobius coefficients. The bound is
    deterministic and can be conservative.

    For singleton, pair, and third-order interactions, callers may additionally
    supply coordinatewise_third_derivative_bounds. Each key is a sorted
    three-index multiset (for example (i,i,j)); its value must bound the
    absolute corresponding third partial uniformly over the entire face
    spanned by those coordinates. When all partial bounds needed for an
    interaction are present, the face-local certificate is compared with the
    global certificate and used only when it is no looser:
      singleton {i}: M_iii / 6
      pair {i,j}: (M_iij + M_ijj) / 2
      triple {i,j,k}: M_ijk
    Missing or looser local bounds fall back to the global Taylor certificate.
    Orders four and above always use the global certificate.

    Optional gradient_error_bounds and hessian_error_bounds are deterministic
    absolute error bounds for the supplied derivative estimates. They are
    propagated into singleton and pair interaction bounds. If omitted, the
    caller is asserting exact derivatives. Bounds must themselves be justified.

    Floating-point bounds are rounded outward conservatively; this is not a
    proof that caller-supplied derivative or third-derivative bounds are true.
    The caller must justify all such bounds over their full domains.
    """
    gradient, hessian = _normalize_derivatives(
        loss_gradient, loss_hessian, symmetry_tolerance
    )
    dimension = len(gradient)
    gradient_errors = tuple(
        0.0 for _ in range(dimension)
    ) if gradient_error_bounds is None else tuple(
        _finite_float(value, "gradient_error_bounds entry") for value in gradient_error_bounds
    )
    if len(gradient_errors) != dimension or any(value < 0 for value in gradient_errors):
        raise ValueError("gradient_error_bounds must match dimension and be non-negative")
    if hessian_error_bounds is None:
        hessian_errors = tuple(tuple(0.0 for _ in range(dimension)) for _ in range(dimension))
    else:
        raw_hessian_errors = tuple(tuple(row) for row in hessian_error_bounds)
        if len(raw_hessian_errors) != dimension or any(len(row) != dimension for row in raw_hessian_errors):
            raise ValueError("hessian_error_bounds must be a square matrix matching loss_gradient")
        hessian_errors = tuple(tuple(_finite_float(value, "hessian_error_bounds entry") for value in row) for row in raw_hessian_errors)
        if any(value < 0 for row in hessian_errors for value in row):
            raise ValueError("hessian_error_bounds entries must be non-negative")
    for i in range(dimension):
        for j in range(dimension):
            if abs(hessian_errors[i][j] - hessian_errors[j][i]) > 1e-12:
                raise ValueError("hessian_error_bounds must be symmetric")
    m3 = _finite_float(third_derivative_bound, "third_derivative_bound")
    if m3 < 0:
        raise ValueError("third_derivative_bound must be non-negative")

    requested = _normalize_subsets(subsets, dimension)
    local_bounds = _normalize_coordinatewise_third_derivative_bounds(
        coordinatewise_third_derivative_bounds, dimension
    )
    estimates: dict[frozenset[int], float] = {}
    bounds: dict[frozenset[int], float] = {}
    bound_methods: dict[frozenset[int], str] = {}
    face_local_error_bounds: dict[frozenset[int], float] = {}

    for subset in requested:
        members = tuple(sorted(subset))
        if len(members) == 1:
            index = members[0]
            estimate = -gradient[index] - 0.5 * hessian[index][index]
        elif len(members) == 2:
            left, right = members
            estimate = -hessian[left][right]
        else:
            estimate = 0.0

        estimate = _finite_float(estimate, "FLIS interaction estimate")
        estimates[subset] = estimate
        global_bound = _interaction_error_bound(len(subset), m3)
        local_bound = _local_interaction_error_bound(members, local_bounds)
        if local_bound is not None:
            face_local_error_bounds[subset] = local_bound
        if local_bound is not None and local_bound <= global_bound:
            truncation_bound = local_bound
            bound_methods[subset] = "face_local_third_partial"
        else:
            truncation_bound = global_bound
            bound_methods[subset] = "global_operator_norm_taylor"
        if len(members) == 1:
            i = members[0]
            derivative_uncertainty = _add_up(gradient_errors[i], _up(0.5 * hessian_errors[i][i]))
        elif len(members) == 2:
            i, j = members
            derivative_uncertainty = hessian_errors[i][j]
        else:
            derivative_uncertainty = 0.0
        bounds[subset] = _add_up(truncation_bound, derivative_uncertainty)

    return FLISApproximation(
        dimension=dimension,
        interactions=MappingProxyType(estimates),
        absolute_error_bounds=MappingProxyType(bounds),
        third_derivative_bound=m3,
        bound_methods=MappingProxyType(bound_methods),
        face_local_error_bounds=MappingProxyType(face_local_error_bounds),
        gradient_error_bounds=gradient_errors,
        hessian_error_bounds=hessian_errors,
    )


__all__ = ["FLISApproximation", "approximate_flis_from_loss_derivatives"]
