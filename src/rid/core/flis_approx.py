"""Conditional second-order Taylor approximation to finite-set FLIS interactions.

Derivative inputs refer to a declared continuous extension L of the finite
coalition-loss table. It must satisfy L(1_C) = L(C) at every Boolean coalition
corner. The extension is not unique and is never inferred by this module.

The deterministic intervals are valid only if the caller-supplied uniform
third-derivative and derivative-estimation bounds are valid on their stated
domains. This module checks arithmetic consistency, not the truth of those
mathematical assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from itertools import combinations
from math import comb, fsum, isfinite, ldexp, nextafter, inf
from numbers import Real
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class FullFaceThirdDerivativeCertificate:
    """Caller-supplied bound on one distinct-coordinate third partial.

    The bound applies to the complete face with free coordinates listed in
    face_coordinates: each ranges over [0, 1], and all other coordinates are
    fixed at zero. The derivative multi-index contains three distinct
    coordinates within that face.

    verification_state is caller-provided provenance metadata. The library
    validates structure and arithmetic, not the truth of the supremum or
    the independence of any review.
    """

    derivative_multi_index: tuple[int, int, int]
    face_coordinates: tuple[int, ...]
    bound: float
    norm: str
    proof_method: str
    provenance: str
    verification_state: str

    def __post_init__(self) -> None:
        derivative = tuple(self.derivative_multi_index)
        face = tuple(self.face_coordinates)
        if len(derivative) != 3 or len(set(derivative)) != 3:
            raise ValueError("derivative_multi_index must contain three distinct coordinates")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in derivative):
            raise ValueError("derivative_multi_index must contain non-negative integer coordinates")
        if not face or len(set(face)) != len(face):
            raise ValueError("face_coordinates must be a non-empty sequence of unique coordinates")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in face):
            raise ValueError("face_coordinates must contain non-negative integer coordinates")
        if not set(derivative).issubset(face):
            raise ValueError("derivative_multi_index must be contained in face_coordinates")
        if self.norm != "absolute_coordinate_partial":
            raise ValueError("norm must be 'absolute_coordinate_partial'")
        for name, value in (("proof_method", self.proof_method), ("provenance", self.provenance)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.verification_state, str) or self.verification_state not in {"caller_asserted", "independently_reviewed"}:
            raise ValueError("verification_state must be caller_asserted or independently_reviewed")
        numeric_bound = _finite_float(self.bound, "full-face third-derivative bound")
        if numeric_bound < 0:
            raise ValueError("full-face third-derivative bound must be non-negative")
        object.__setattr__(self, "derivative_multi_index", tuple(sorted(derivative)))
        object.__setattr__(self, "face_coordinates", tuple(sorted(face)))
        object.__setattr__(self, "bound", numeric_bound)



@dataclass(frozen=True)
class FLISRegularityCertificate:
    """Explicit treatment of a non-C3 objective on a complete intervention face.

    certified_smoothing means derivative inputs and C3 certificates refer to
    a smoothed objective, while objective_sup_error_bound bounds its uniform
    absolute difference from the original objective on the declared face.
    activation_region_partition and nonsmooth_theorem instead provide direct
    per-interaction remainder bounds for the original objective. The
    activation-partition route must state how all boundaries are handled.

    Proof, provenance, and review fields are caller-supplied metadata. RID
    validates structure and arithmetic but cannot authenticate any proof
    or review.
    """

    route: str
    face_coordinates: tuple[int, ...]
    proof_method: str
    provenance: str
    verification_state: str
    objective_sup_error_bound: float | None = None
    interaction_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    boundary_handling: str | None = None

    def __post_init__(self) -> None:
        valid_routes = {
            "certified_smoothing",
            "activation_region_partition",
            "nonsmooth_theorem",
        }
        if not isinstance(self.route, str) or self.route not in valid_routes:
            raise ValueError("unsupported FLIS regularity route")
        try:
            face = tuple(self.face_coordinates)
        except TypeError as exc:
            raise ValueError("face_coordinates must be an iterable of indices") from exc
        if not face or len(set(face)) != len(face):
            raise ValueError("face_coordinates must be non-empty and unique")
        if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in face):
            raise ValueError("face_coordinates must contain non-negative integer indices")
        for name, value in (("proof_method", self.proof_method), ("provenance", self.provenance)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.verification_state, str) or self.verification_state not in {"caller_asserted", "independently_reviewed"}:
            raise ValueError("verification_state must be caller_asserted or independently_reviewed")
        if not isinstance(self.interaction_error_bounds, Mapping):
            raise ValueError("interaction_error_bounds must be a mapping")
        normalized_bounds: dict[frozenset[int], float] = {}
        for raw_subset, raw_bound in self.interaction_error_bounds.items():
            try:
                members = tuple(raw_subset)
            except TypeError as exc:
                raise ValueError("interaction_error_bounds keys must be subsets") from exc
            if not members or any(
                isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in members
            ):
                raise ValueError("interaction_error_bounds keys must be non-empty integer subsets")
            subset = frozenset(members)
            if len(subset) != len(members) or not subset.issubset(face):
                raise ValueError("interaction_error_bounds subsets must be unique and inside the declared face")
            bound = _finite_float(raw_bound, "nonsmooth interaction remainder")
            if bound < 0:
                raise ValueError("nonsmooth interaction remainder must be non-negative")
            if subset in normalized_bounds:
                raise ValueError("interaction_error_bounds contains duplicate normalized subsets")
            normalized_bounds[subset] = bound
        if self.route == "certified_smoothing":
            if self.objective_sup_error_bound is None:
                raise ValueError("certified_smoothing requires objective_sup_error_bound")
            epsilon = _finite_float(self.objective_sup_error_bound, "objective_sup_error_bound")
            if epsilon < 0:
                raise ValueError("objective_sup_error_bound must be non-negative")
            if normalized_bounds:
                raise ValueError("certified_smoothing cannot also supply direct interaction_error_bounds")
            if self.boundary_handling is not None:
                raise ValueError("boundary_handling applies only to activation-region partitioning")
            object.__setattr__(self, "objective_sup_error_bound", epsilon)
        else:
            if self.objective_sup_error_bound is not None:
                raise ValueError("direct nonsmooth routes cannot set objective_sup_error_bound")
            if not normalized_bounds:
                raise ValueError("direct nonsmooth routes require interaction_error_bounds")
            if self.route == "activation_region_partition":
                if not isinstance(self.boundary_handling, str) or not self.boundary_handling.strip():
                    raise ValueError("activation-region partitioning requires explicit boundary_handling")
            elif self.boundary_handling is not None:
                raise ValueError("boundary_handling is reserved for activation-region partitioning")
        object.__setattr__(self, "face_coordinates", tuple(sorted(face)))
        object.__setattr__(self, "interaction_error_bounds", MappingProxyType(normalized_bounds))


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
    third_derivative_bound: float | None
    taylor_order: int = 2
    bound_methods: Mapping[frozenset[int], str] = field(default_factory=dict)
    face_local_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    full_face_certificates: Mapping[frozenset[int], FullFaceThirdDerivativeCertificate] = field(default_factory=dict)
    regularity_certificate: FLISRegularityCertificate | None = None
    regularity_approximation_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    truncation_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    derivative_estimation_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    measurement_error_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    sampling_uncertainty_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    sampling_confidence_level: float | None = None
    sampling_method: str | None = None
    sampling_provenance: str | None = None
    distribution_shift_allowances: Mapping[frozenset[int], float] = field(default_factory=dict)
    floating_point_enclosure_bounds: Mapping[frozenset[int], float] = field(default_factory=dict)
    baseline_loss_gradient: tuple[float, ...] = ()
    baseline_loss_hessian: tuple[tuple[float, ...], ...] = ()
    gradient_error_bounds: tuple[float, ...] = ()
    hessian_error_bounds: tuple[tuple[float, ...], ...] = ()

    def interval(self, subset: Iterable[int]) -> tuple[float, float]:
        """Return the deterministic interval, excluding statistical sampling uncertainty."""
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


    def sampling_interval(self, subset: Iterable[int]) -> tuple[float, float]:
        """Return an interval with the declared sampling radius added.

        The result's sampling_confidence_level, sampling_method, and
        sampling_provenance describe the caller-supplied statistical radius.
        Coverage is conditional on that external procedure being valid.
        """
        key = frozenset(subset)
        if self.sampling_confidence_level is None:
            raise ValueError("no sampling uncertainty procedure was supplied")
        try:
            confidence = _finite_float(
                self.sampling_confidence_level, "sampling_confidence_level"
            )
        except ValueError as exc:
            raise ValueError(
                "sampling confidence, method, and provenance must be valid"
            ) from exc
        if (
            not 0.0 < confidence < 1.0
            or not isinstance(self.sampling_method, str)
            or not self.sampling_method.strip()
            or not isinstance(self.sampling_provenance, str)
            or not self.sampling_provenance.strip()
        ):
            raise ValueError("sampling confidence, method, and provenance must be valid")
        if key not in self.interactions:
            raise KeyError(f"interaction {sorted(key)!r} was not requested")
        if key not in self.sampling_uncertainty_bounds:
            raise KeyError(f"no sampling uncertainty bound was supplied for {sorted(key)!r}")
        estimate = _finite_float(self.interactions[key], "FLIS interaction estimate")
        deterministic = _finite_float(self.absolute_error_bounds[key], "FLIS deterministic error bound")
        sampling = _finite_float(self.sampling_uncertainty_bounds[key], "sampling uncertainty bound")
        if deterministic < 0 or sampling < 0:
            raise ValueError("interval radii must be non-negative")
        radius = _fraction_to_float_up(
            Fraction.from_float(deterministic) + Fraction.from_float(sampling),
            "sampling interval radius",
        )
        lower_raw, upper_raw = estimate - radius, estimate + radius
        if not isfinite(lower_raw) or not isfinite(upper_raw):
            raise ValueError("sampling interval exceeds finite numeric range")
        return nextafter(lower_raw, -inf), nextafter(upper_raw, inf)


def _fraction_to_float_up(value: Fraction, name: str) -> float:
    """Convert an exact non-negative fraction to the least safe binary64 upper bound."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} exceeds finite binary64 range") from exc
    if not isfinite(result):
        raise ValueError(f"{name} exceeds finite binary64 range")
    if Fraction.from_float(result) < value:
        result = nextafter(result, inf)
    if not isfinite(result):
        raise ValueError(f"{name} exceeds finite binary64 range")
    return result


def _estimate_rounding_error(
    members: tuple[int, ...],
    estimate: float,
    gradient: Sequence[float],
    hessian: Sequence[Sequence[float]],
) -> Fraction:
    """Exact absolute rounding error of the second-order binary64 estimate."""
    if len(members) == 1:
        index = members[0]
        exact = (
            -Fraction.from_float(gradient[index])
            - Fraction.from_float(hessian[index][index]) / 2
        )
    elif len(members) == 2:
        left, right = members
        exact = -Fraction.from_float(hessian[left][right])
    else:
        exact = Fraction(0)
    return abs(Fraction.from_float(estimate) - exact)


def _compose_error_components(
    members: tuple[int, ...],
    estimate: float,
    truncation: float,
    derivative_estimation: float,
    measurement: float,
    distribution_shift: float,
    regularity_approximation: float,
    gradient: Sequence[float],
    hessian: Sequence[Sequence[float]],
) -> tuple[float, float]:
    """Compose deterministic components and report numerical enclosure slack.

    Component bounds are treated as exact binary64 upper bounds. The aggregate
    is rounded upward from their exact rational sum plus the exact rounding
    error in the interaction estimate. The second result bounds the aggregate's
    excess over the four displayed deterministic components.
    """
    component_sum = sum(
        (
            Fraction.from_float(truncation),
            Fraction.from_float(derivative_estimation),
            Fraction.from_float(measurement),
            Fraction.from_float(distribution_shift),
            Fraction.from_float(regularity_approximation),
        ),
        Fraction(0),
    )
    estimate_error = _estimate_rounding_error(members, estimate, gradient, hessian)
    unrounded_total = component_sum + estimate_error
    first_total = _fraction_to_float_up(
        unrounded_total,
        "aggregate deterministic error bound",
    )
    aggregation_rounding = Fraction.from_float(first_total) - unrounded_total
    floating_point = _fraction_to_float_up(
        estimate_error + aggregation_rounding,
        "floating-point enclosure bound",
    )
    total = _fraction_to_float_up(
        component_sum + Fraction.from_float(floating_point),
        "aggregate deterministic error bound",
    )
    return total, floating_point


def _normalize_requested_component_bounds(
    bounds: Mapping[Iterable[int], float] | None,
    requested: Sequence[frozenset[int]],
    dimension: int,
    name: str,
    *,
    default_zero: bool,
) -> Mapping[frozenset[int], float]:
    normalized = {subset: 0.0 for subset in requested} if default_zero else {}
    if bounds is None:
        return MappingProxyType(normalized)
    seen: set[frozenset[int]] = set()
    requested_set = set(requested)
    for raw_subset, raw_value in bounds.items():
        try:
            members = tuple(raw_subset)
        except TypeError as exc:
            raise ValueError(f"{name} keys must be intervention subsets") from exc
        if not members:
            raise ValueError(f"{name} keys must be non-empty intervention subsets")
        if any(isinstance(i, bool) or not isinstance(i, int) for i in members):
            raise ValueError(f"{name} subset indices must be integers")
        subset = frozenset(members)
        if len(subset) != len(members):
            raise ValueError(f"{name} subset contains duplicate indices")
        if any(i < 0 or i >= dimension for i in subset):
            raise ValueError(f"{name} subset contains an out-of-range index")
        if subset not in requested_set:
            raise ValueError(f"{name} contains an interaction that was not requested")
        if subset in seen:
            raise ValueError(f"{name} contains duplicate interaction keys")
        seen.add(subset)
        value = _finite_float(raw_value, f"{name} value")
        if value < 0:
            raise ValueError(f"{name} values must be non-negative")
        normalized[subset] = value
    return MappingProxyType(normalized)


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


def _mul_up(left: float, right: float) -> float:
    """Multiply non-negative finite bounds with outward rounding.

    A positive exact product can underflow to binary64 zero. Preserve a
    positive upper bound in that case instead of treating it as exact zero.
    """
    if (
        not isfinite(left)
        or not isfinite(right)
        or left < 0.0
        or right < 0.0
    ):
        raise ValueError("outward-rounded multiplication requires finite non-negative operands")
    if left == 0.0 or right == 0.0:
        return 0.0
    product = left * right
    if product == 0.0:
        return nextafter(0.0, inf)
    return _up(product)


def _div_up(numerator: float, denominator: float) -> float:
    """Divide non-negative bounds with outward rounding, preserving underflow."""
    if (
        not isfinite(numerator)
        or not isfinite(denominator)
        or numerator < 0.0
        or denominator <= 0.0
    ):
        raise ValueError("outward-rounded division requires a finite non-negative numerator and positive denominator")
    if numerator == 0.0:
        return 0.0
    quotient = numerator / denominator
    if quotient == 0.0:
        return nextafter(0.0, inf)
    return _up(quotient)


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
        bound = _mul_up(third_derivative_bound, _div_up(corner_norm_sum, 6.0))
    except OverflowError as exc:
        raise ValueError("requested interaction order exceeds finite bound range") from exc
    if not isfinite(bound):
        raise ValueError("requested interaction order exceeds finite bound range")
    return bound


def _direct_ftc_interaction_error_bound(order: int, third_derivative_bound: float) -> float:
    """Bound an order-k interaction by 2**(k-3) * M3 for k >= 3.

    M3 must bound the trilinear operator norm of D^3 L on the complete
    target intervention face (the full cube is a valid, stronger domain).
    The power-of-two scaling is exact in binary arithmetic when representable;
    one upward step makes the computed product a conservative binary64 bound.
    """
    if order < 3:
        raise ValueError("the direct FTC interaction bound requires order >= 3")
    if third_derivative_bound == 0.0 or order == 3:
        return third_derivative_bound
    try:
        scaled = ldexp(third_derivative_bound, order - 3)
    except OverflowError as exc:
        raise ValueError("requested direct FTC bound exceeds finite numeric range") from exc
    if not isfinite(scaled):
        raise ValueError("requested direct FTC bound exceeds finite numeric range")
    return _up(scaled)


def _global_interaction_error_certificate(
    order: int,
    third_derivative_bound: float,
) -> tuple[float, str]:
    """Choose the tighter valid global certificate available for an order."""
    if order < 3:
        return _interaction_error_bound(order, third_derivative_bound), "global_operator_norm_taylor"
    direct = _direct_ftc_interaction_error_bound(order, third_derivative_bound)
    try:
        taylor = _interaction_error_bound(order, third_derivative_bound)
    except ValueError:
        # A non-representable, looser Taylor fallback cannot improve the
        # finite direct-FTC certificate.
        return direct, "global_operator_norm_direct_ftc"
    if direct <= taylor:
        return direct, "global_operator_norm_direct_ftc"
    return taylor, "global_operator_norm_taylor"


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


def _normalize_full_face_third_derivative_certificates(
    certificates: Iterable[FullFaceThirdDerivativeCertificate] | None,
    dimension: int,
) -> tuple[FullFaceThirdDerivativeCertificate, ...]:
    if certificates is None:
        return ()
    normalized: list[FullFaceThirdDerivativeCertificate] = []
    for certificate in certificates:
        if not isinstance(certificate, FullFaceThirdDerivativeCertificate):
            raise ValueError("full-face certificates must be FullFaceThirdDerivativeCertificate records")
        if any(index >= dimension for index in certificate.face_coordinates):
            raise ValueError("full-face certificate contains an out-of-range coordinate")
        normalized.append(certificate)
    return tuple(normalized)


def _best_full_face_certificate(
    members: tuple[int, ...],
    certificates: Sequence[FullFaceThirdDerivativeCertificate],
) -> tuple[float, FullFaceThirdDerivativeCertificate] | None:
    target = frozenset(members)
    candidates: list[tuple[float, tuple[Any, ...], FullFaceThirdDerivativeCertificate]] = []
    for certificate in certificates:
        derivative = frozenset(certificate.derivative_multi_index)
        face = frozenset(certificate.face_coordinates)
        if not target.issubset(face) or not derivative.issubset(target):
            continue
        error_bound = _direct_ftc_interaction_error_bound(len(members), certificate.bound)
        stable_order = (
            len(certificate.face_coordinates),
            certificate.face_coordinates,
            certificate.derivative_multi_index,
            certificate.proof_method,
            certificate.provenance,
            certificate.verification_state,
        )
        candidates.append((error_bound, stable_order, certificate))
    if not candidates:
        return None
    selected = min(candidates, key=lambda candidate: (candidate[0], candidate[1]))
    return selected[0], selected[2]



def _normalize_regularity_certificate(
    certificate: FLISRegularityCertificate | None,
    requested: Sequence[frozenset[int]],
    dimension: int,
) -> FLISRegularityCertificate | None:
    if certificate is None:
        return None
    if not isinstance(certificate, FLISRegularityCertificate):
        raise ValueError("regularity_certificate must be an FLISRegularityCertificate")
    if any(index >= dimension for index in certificate.face_coordinates):
        raise ValueError("regularity certificate contains an out-of-range coordinate")
    face = frozenset(certificate.face_coordinates)
    if any(not subset.issubset(face) for subset in requested):
        raise ValueError("regularity certificate face must contain every requested interaction")
    if certificate.route != "certified_smoothing":
        supplied = set(certificate.interaction_error_bounds)
        required = set(requested)
        if supplied != required:
            missing = sorted(tuple(sorted(item)) for item in required - supplied)
            extra = sorted(tuple(sorted(item)) for item in supplied - required)
            raise ValueError(
                f"nonsmooth interaction remainder coverage mismatch; missing={missing}, extra={extra}"
            )
    return certificate


def _regularity_smoothing_error_bound(
    order: int,
    objective_sup_error_bound: float,
) -> float:
    """Use |Delta_B(L-L_smooth)| <= 2**|B| * sup_face |L-L_smooth|."""
    if objective_sup_error_bound == 0.0:
        return 0.0
    try:
        scaled = ldexp(objective_sup_error_bound, order)
    except OverflowError as exc:
        raise ValueError("smoothing mismatch bound exceeds finite numeric range") from exc
    if not isfinite(scaled):
        raise ValueError("smoothing mismatch bound exceeds finite numeric range")
    return _up(scaled)


def _local_interaction_error_bound(
    members: tuple[int, ...],
    bounds: Mapping[tuple[int, int, int], float],
) -> float | None:
    """Return a conditional face-local bound when partial bounds are supplied."""
    if len(members) == 1:
        value = bounds.get((members[0],) * 3)
        return None if value is None else _div_up(value, 6.0)
    if len(members) == 2:
        left, right = members
        first = bounds.get((left, left, right))
        second = bounds.get((left, right, right))
        if first is None or second is None:
            return None
        return _add_up(_div_up(first, 2.0), _div_up(second, 2.0))
    if len(members) == 3:
        value = bounds.get(members)
        return None if value is None else _up(value)
    return None


def approximate_flis_from_loss_derivatives(
    loss_gradient: Sequence[float],
    loss_hessian: Sequence[Sequence[float]],
    *,
    third_derivative_bound: float | None,
    subsets: Iterable[Iterable[int]] | None = None,
    symmetry_tolerance: float = 1e-8,
    coordinatewise_third_derivative_bounds: Mapping[tuple[int, int, int], float] | None = None,
    full_face_third_derivative_certificates: Iterable[FullFaceThirdDerivativeCertificate] | None = None,
    regularity_certificate: FLISRegularityCertificate | None = None,
    measurement_error_bounds: Mapping[Iterable[int], float] | None = None,
    sampling_uncertainty_bounds: Mapping[Iterable[int], float] | None = None,
    sampling_confidence_level: float | None = None,
    sampling_method: str | None = None,
    sampling_provenance: str | None = None,
    distribution_shift_allowances: Mapping[Iterable[int], float] | None = None,
    gradient_error_bounds: Sequence[float] | None = None,
    hessian_error_bounds: Sequence[Sequence[float]] | None = None,
) -> FLISApproximation:
    """Approximate loss-based FLIS interactions with a conditional Taylor bound.

    Derivatives are evaluated at the no-intervention baseline x=0. Each
    intervention is represented by a binary coordinate x_i in {0, 1}. The
    derivative arrays must belong to a declared continuous extension
    L:[0,1]^d -> R of the finite coalition-loss table. The extension must match
    every coalition corner: L(1_C) = L(C) for every coalition C. Matching only
    the baseline or selected corners is insufficient. The library does not
    construct or infer this extension; its choice is a caller responsibility.

    When supplied, third_derivative_bound must be a valid upper bound M3 on
    the operator norm of D^3 L(x), uniformly on the full intervention cube.
    When omitted (None), every requested subset must have an applicable
    face-local certificate; the routine then fails closed for any uncovered
    interaction and never silently falls back to a global estimate.

    The second-order Taylor polynomial gives the following improvement
    interactions (where improvement is baseline loss minus coalition loss):

    * singleton {i}: -gradient[i] - 0.5 * hessian[i][i]
    * pair {i,j}: -hessian[i][j]
    * order three or higher: 0

    For singleton and pair interactions, the global operator-norm Taylor
    remainder is (M3/6) * sum_{m=1}^k binom(k,m) * m^(3/2).

    For every requested interaction of order k >= 3, the implementation also
    applies a direct fundamental-theorem-of-calculus (FTC) bound
    2^(k-3) * M3. It integrates a third mixed partial over three coordinates
    and applies the remaining k-3 Boolean finite-difference operators, each
    of sup-norm at most 2. M3 must bound the third-derivative operator norm
    over the complete target face; a full-cube bound satisfies this condition.
    The tighter representable global certificate is used.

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
    Missing or looser local bounds use a global certificate only when M3 is
    supplied. With M3=None, every requested interaction must be covered by
    an applicable local certificate or the function raises ValueError.
    For order three and above, callers may instead provide typed
    full_face_third_derivative_certificates. Each record bounds one distinct
    third mixed partial over its declared complete face. A record applies to
    target B only when its face contains every coordinate in B and its
    derivative multi-index is a subset of B. The corresponding direct-FTC
    bound is 2^(|B|-3) times the partial bound. Smaller-face records are never
    extrapolated to larger target coalitions.

    Optional gradient_error_bounds and hessian_error_bounds are deterministic
    absolute error bounds for the supplied derivative estimates. They are
    propagated into singleton and pair interaction bounds. If omitted, the
    caller is asserting exact derivative inputs.

    measurement_error_bounds and distribution_shift_allowances are optional
    deterministic absolute radii keyed by requested interaction. They are
    included in the deterministic interval only under the caller's stated
    assumptions. sampling_uncertainty_bounds are statistical radii kept
    separate from that deterministic interval. They require a confidence
    level, method, and provenance; sampling_interval() adds the radius to the
    deterministic interval, with coverage conditional on the external method.

    A FLISRegularityCertificate makes nonsmooth assumptions explicit.
    certified_smoothing requires all supplied derivatives and C3 certificates
    to refer to the smoothed objective, and adds 2^k times the uniform
    objective-gap bound for each order-k interaction. activation_region_partition
    and nonsmooth_theorem require direct per-interaction remainder bounds over
    the complete target face; the partition route also requires an explicit
    boundary-handling declaration. Direct nonsmooth routes cannot be mixed
    with C3 M3/local derivative certificates in this API path.

    Result objects expose truncation, derivative-estimation, measurement,
    distribution-shift, regularity-approximation, sampling, and floating-point
    components separately. absolute_error_bounds aggregates the deterministic
    components only; it does not include statistical sampling uncertainty.
    Floating-point enclosure covers rounding of the interaction estimate and
    aggregate composition; derivative-computation error must be included in
    the derivative-estimation bounds. Bound truth and sampling coverage remain
    caller obligations.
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
    m3 = (
        None
        if third_derivative_bound is None
        else _finite_float(third_derivative_bound, "third_derivative_bound")
    )
    if m3 is not None and m3 < 0:
        raise ValueError("third_derivative_bound must be non-negative")

    requested = _normalize_subsets(subsets, dimension)
    measurement_bounds = _normalize_requested_component_bounds(
        measurement_error_bounds, requested, dimension, "measurement_error_bounds",
        default_zero=True,
    )
    distribution_bounds = _normalize_requested_component_bounds(
        distribution_shift_allowances, requested, dimension, "distribution_shift_allowances",
        default_zero=True,
    )
    sampling_bounds = _normalize_requested_component_bounds(
        sampling_uncertainty_bounds, requested, dimension, "sampling_uncertainty_bounds",
        default_zero=False,
    )
    if sampling_bounds:
        sampling_level = _finite_float(sampling_confidence_level, "sampling_confidence_level")
        if not 0.0 < sampling_level < 1.0:
            raise ValueError("sampling_confidence_level must lie strictly between zero and one")
        if not isinstance(sampling_method, str) or not sampling_method.strip():
            raise ValueError("sampling_method must be a non-empty string when sampling bounds are supplied")
        if not isinstance(sampling_provenance, str) or not sampling_provenance.strip():
            raise ValueError("sampling_provenance must be a non-empty string when sampling bounds are supplied")
    else:
        if sampling_confidence_level is not None or sampling_method is not None or sampling_provenance is not None:
            raise ValueError("sampling metadata requires at least one sampling_uncertainty_bound")
        sampling_level = None
    local_bounds = _normalize_coordinatewise_third_derivative_bounds(
        coordinatewise_third_derivative_bounds, dimension
    )
    full_face_certificates = _normalize_full_face_third_derivative_certificates(
        full_face_third_derivative_certificates, dimension
    )
    regularity = _normalize_regularity_certificate(
        regularity_certificate, requested, dimension
    )
    direct_nonsmooth_route = (
        regularity is not None
        and regularity.route in {"activation_region_partition", "nonsmooth_theorem"}
    )
    if direct_nonsmooth_route and (
        m3 is not None or local_bounds or full_face_certificates
    ):
        raise ValueError(
            "direct nonsmooth remainder routes cannot be mixed with C3 derivative certificates"
        )
    estimates: dict[frozenset[int], float] = {}
    bounds: dict[frozenset[int], float] = {}
    bound_methods: dict[frozenset[int], str] = {}
    face_local_error_bounds: dict[frozenset[int], float] = {}
    selected_full_face_certificates: dict[frozenset[int], FullFaceThirdDerivativeCertificate] = {}
    truncation_errors: dict[frozenset[int], float] = {}
    derivative_estimation_errors: dict[frozenset[int], float] = {}
    floating_point_enclosures: dict[frozenset[int], float] = {}
    regularity_error_bounds: dict[frozenset[int], float] = {}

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
        global_candidate = (
            _global_interaction_error_certificate(len(subset), m3)
            if m3 is not None else None
        )
        local_bound = _local_interaction_error_bound(members, local_bounds)
        if local_bound is not None:
            face_local_error_bounds[subset] = local_bound
        full_face_candidate = (
            _best_full_face_certificate(members, full_face_certificates)
            if len(members) >= 3 else None
        )
        regularity_error = 0.0
        if regularity is not None and regularity.route == "certified_smoothing":
            regularity_error = _regularity_smoothing_error_bound(
                len(subset), regularity.objective_sup_error_bound
            )
        if direct_nonsmooth_route:
            truncation_bound = 0.0
            selected_method = f"regularity_{regularity.route}"
            selected_certificate = None
            regularity_error = regularity.interaction_error_bounds[subset]
        else:
            candidates: list[tuple[float, str, FullFaceThirdDerivativeCertificate | None]] = []
            if local_bound is not None:
                candidates.append((local_bound, "face_local_third_partial", None))
            if full_face_candidate is not None:
                candidates.append((
                    full_face_candidate[0],
                    "full_face_coordinate_partial_direct_ftc",
                    full_face_candidate[1],
                ))
            if global_candidate is not None:
                candidates.append((global_candidate[0], global_candidate[1], None))
            if not candidates:
                raise ValueError(
                    "third_derivative_bound=None requires a valid local certificate "
                    f"for every requested interaction; missing {sorted(subset)}"
                )
            truncation_bound, selected_method, selected_certificate = min(
                candidates, key=lambda candidate: candidate[0]
            )
        bound_methods[subset] = selected_method
        if selected_certificate is not None:
            selected_full_face_certificates[subset] = selected_certificate
        regularity_error_bounds[subset] = regularity_error
        if len(members) == 1:
            i = members[0]
            derivative_uncertainty = _add_up(gradient_errors[i], _mul_up(0.5, hessian_errors[i][i]))
        elif len(members) == 2:
            i, j = members
            derivative_uncertainty = hessian_errors[i][j]
        else:
            derivative_uncertainty = 0.0
        truncation_errors[subset] = truncation_bound
        derivative_estimation_errors[subset] = derivative_uncertainty
        total_bound, floating_point_bound = _compose_error_components(
            members,
            estimate,
            truncation_bound,
            derivative_uncertainty,
            measurement_bounds[subset],
            distribution_bounds[subset],
            regularity_error_bounds[subset],
            gradient,
            hessian,
        )
        bounds[subset] = total_bound
        floating_point_enclosures[subset] = floating_point_bound

    return FLISApproximation(
        dimension=dimension,
        interactions=MappingProxyType(estimates),
        absolute_error_bounds=MappingProxyType(bounds),
        third_derivative_bound=m3,
        bound_methods=MappingProxyType(bound_methods),
        face_local_error_bounds=MappingProxyType(face_local_error_bounds),
        full_face_certificates=MappingProxyType(selected_full_face_certificates),
        regularity_certificate=regularity,
        regularity_approximation_error_bounds=MappingProxyType(regularity_error_bounds),
        truncation_error_bounds=MappingProxyType(truncation_errors),
        derivative_estimation_error_bounds=MappingProxyType(derivative_estimation_errors),
        measurement_error_bounds=measurement_bounds,
        sampling_uncertainty_bounds=sampling_bounds,
        sampling_confidence_level=sampling_level,
        sampling_method=sampling_method,
        sampling_provenance=sampling_provenance,
        distribution_shift_allowances=distribution_bounds,
        floating_point_enclosure_bounds=MappingProxyType(floating_point_enclosures),
        baseline_loss_gradient=gradient,
        baseline_loss_hessian=hessian,
        gradient_error_bounds=gradient_errors,
        hessian_error_bounds=hessian_errors,
    )


def binary_logistic_affine_third_derivative_bound(
    intervention_design: Sequence[Sequence[float]],
) -> float:
    """Return a global third-derivative operator-norm bound for affine-logit
    binary logistic loss.

    The supported loss is the mean binary cross-entropy
    mean(softplus(b_r + a_r @ x) - y_r * (b_r + a_r @ x)), where intervention
    coordinates x affect each logit affinely and the input rows are the
    corresponding coefficient vectors a_r. The bound is uniform for every
    x in R^d (therefore also for the unit intervention cube), and is
    independent of offsets b_r and labels y_r in [0, 1].

    For p = sigmoid(z), the scalar third derivative coefficient obeys
    abs(p(1-p)(1-2p)) <= 1/(6*sqrt(3)) < 1/10. Hence
    ||D^3 L(x)||_op <= sum_r ||a_r||_2^3/(10*m). Replacing each Euclidean
    norm by the larger L1 norm gives the conservative certificate
    sum_r ||a_r||_1^3/(10*m).

    Input floats are treated as their exact binary64 values. Positive sums,
    products, and division are evaluated with Decimal ROUND_CEILING; the final
    binary64 conversion is rounded one representable step upward. This avoids
    under-reporting the mathematical upper bound through ordinary float
    rounding. It does not certify derivatives of losses outside this
    specifically stated affine-logit binary-logistic family.

    Raises:
        ValueError: if the matrix is empty, ragged, non-real, boolean, or
            contains non-finite values, or if the bound cannot be represented
            as a finite binary64 number.
    """
    try:
        rows = tuple(tuple(row) for row in intervention_design)
    except TypeError as exc:
        raise ValueError("intervention_design must be a non-empty rectangular matrix") from exc
    if not rows or not rows[0]:
        raise ValueError("intervention_design must have at least one row and one column")
    dimension = len(rows[0])
    normalized: list[tuple[float, ...]] = []
    for row_index, row in enumerate(rows):
        if len(row) != dimension:
            raise ValueError("intervention_design must be rectangular")
        values: list[float] = []
        for column_index, raw_value in enumerate(row):
            if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
                raise ValueError(
                    f"intervention_design[{row_index}][{column_index}] must be a real number"
                )
            try:
                value = float(raw_value)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"intervention_design[{row_index}][{column_index}] must be finite"
                ) from exc
            if not isfinite(value):
                raise ValueError(
                    f"intervention_design[{row_index}][{column_index}] must be finite"
                )
            values.append(value)
        normalized.append(tuple(values))

    # Decimal.from_float is exact for binary64 inputs. Ceiling rounding is used
    # after every positive operation, so the result cannot understate
    # sum_r ||a_r||_1^3 / (10*m).
    try:
        with localcontext() as context:
            context.prec = 100
            context.rounding = ROUND_CEILING
            total = Decimal(0)
            for row in normalized:
                l1_norm = sum(
                    (Decimal.from_float(abs(value)) for value in row),
                    Decimal(0),
                )
                total += l1_norm * l1_norm * l1_norm
            decimal_bound = total / Decimal(10 * len(normalized))
        if decimal_bound == 0:
            return 0.0
        rounded = float(decimal_bound)
        if not isfinite(rounded):
            raise ValueError("logistic third-derivative bound exceeds finite binary64 range")
        # Decimal.from_float is exact. Keep the nearest float if it is already
        # an upper bound; otherwise advance exactly one representable step.
        if Decimal.from_float(rounded) >= decimal_bound:
            return rounded
        upper = nextafter(rounded, inf)
        if not isfinite(upper):
            raise ValueError("logistic third-derivative bound exceeds finite binary64 range")
        return upper
    except (ArithmeticError, OverflowError) as exc:
        raise ValueError("logistic third-derivative bound exceeds finite binary64 range") from exc


__all__ = [
    "FLISApproximation",
    "FullFaceThirdDerivativeCertificate",
    "approximate_flis_from_loss_derivatives",
    "binary_logistic_affine_third_derivative_bound",
]
