"""Outward-rounded certificate for the M4 ridge minimizer-stability bound.

The certificate applies to the *already materialized, already centered* float
matrices supplied by the caller. It does not certify graph encoding,
centering error relative to an ideal real-valued pipeline, data provenance,
or the scientific validity of the shared-support protocol.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from math import isfinite
from numbers import Real
from typing import Sequence


_PRECISION = 80


def _sqrt_upper(value: Decimal) -> Decimal:
    """Return a certified upper bound for sqrt(value).

    Decimal.sqrt() is correctly rounded using ROUND_HALF_EVEN, regardless of
    the active context's rounding mode. Therefore a CEILING context alone is
    insufficient. Compare the rounded root's square exactly at twice the
    working precision and step to the next representable Decimal when it
    rounded below the true root.
    """
    if value < 0:
        raise ValueError("square-root input must be non-negative")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        root = value.sqrt()
        with localcontext() as exact:
            exact.prec = 2 * _PRECISION + 8
            exact.rounding = ROUND_HALF_EVEN
            square = root * root
        if square < value:
            root = root.next_plus(context=ctx)
        return +root


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real values")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real values") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must contain finite real values")
    # Decimal.from_float preserves the exact binary floating-point input.
    return Decimal.from_float(number)


def _matrix(values: Sequence[Sequence[float]], name: str):
    try:
        rows = tuple(tuple(_decimal(item, name) for item in row) for row in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-empty rectangular matrix") from exc
    if not rows or not rows[0]:
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


def _upper_norm(values):
    """Frobenius norm upper bound, evaluated with directed upward rounding."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        total = Decimal(0)
        for row in values:
            for item in row:
                total = total + item * item
        return _sqrt_upper(total)


def _upper_vector_norm(values):
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        total = Decimal(0)
        for item in values:
            total = total + item * item
        return _sqrt_upper(total)



def _fraction_upper(value: Fraction) -> Decimal:
    """Convert an exact rational to a Decimal upper bound."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        return +(Decimal(value.numerator) / Decimal(value.denominator))


def certify_ridge_solver_residual(
    features: Sequence[Sequence[float]],
    centered_targets: Sequence[float],
    coefficients: Sequence[float],
    *,
    alpha: float,
) -> dict[str, str | bool]:
    """Bound distance from a computed ridge vector to its exact minimizer.

    The gradient residual is evaluated as an exact rational over the binary
    floating-point inputs and computed coefficients. Strong convexity then
    gives ||w_hat-w*|| <= ||grad F(w_hat)|| / lambda.
    """
    z = _matrix(features, "features")
    y = tuple(_decimal(item, "centered_targets") for item in centered_targets)
    if len(y) != len(z):
        raise ValueError("centered target count must match feature rows")
    w = tuple(_decimal(item, "coefficients") for item in coefficients)
    if len(w) != len(z[0]):
        raise ValueError("coefficient count must match feature width")
    alpha_d = _decimal(alpha, "alpha")
    if alpha_d <= 0:
        raise ValueError("alpha must be strictly positive")

    zq = tuple(tuple(Fraction(item) for item in row) for row in z)
    yq = tuple(Fraction(item) for item in y)
    wq = tuple(Fraction(item) for item in w)
    n = len(zq)
    lambda_q = Fraction(alpha_d) / n
    gradient = []
    for column in range(len(wq)):
        residual_dot = Fraction(0)
        for row_index, row in enumerate(zq):
            residual = sum(
                (row[j] * wq[j] for j in range(len(wq))), Fraction(0)
            ) - yq[row_index]
            residual_dot += row[column] * residual
        gradient.append(residual_dot / n + lambda_q * wq[column])
    squared_norm = sum((item * item for item in gradient), Fraction(0))
    residual_norm_upper = _sqrt_upper(_fraction_upper(squared_norm))

    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_FLOOR
        lambda_lower = +(alpha_d / Decimal(n))
    if lambda_lower <= 0:
        raise ValueError("regularization lower bound underflowed; solver residual unavailable")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        coefficient_error_upper = +(residual_norm_upper / lambda_lower)
    return {
        "certified": True,
        "gradient_residual_norm_upper": str(residual_norm_upper),
        "solver_coefficient_error_upper": str(coefficient_error_upper),
        "lambda_lower_bound": str(lambda_lower),
        "residual_arithmetic": "exact rational over represented binary-float inputs",
    }


def add_decimal_upper_bounds(*values: str) -> str:
    """Add non-negative decimal upper bounds with upward rounding."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        total = Decimal(0)
        for value in values:
            bound = Decimal(value)
            if not bound.is_finite() or bound < 0:
                raise ValueError("upper bounds must be finite and non-negative")
            total += bound
        return str(+total)


def certify_ridge_minimizer_stability(
    continuous_features: Sequence[Sequence[float]],
    reference_features: Sequence[Sequence[float]],
    shared_centered_targets: Sequence[float],
    *,
    alpha: float,
) -> dict[str, str | bool | int]:
    """Certify the M4 §4.5 bound for two fixed, centered ridge design matrices.

    The implemented ridge objective is sum squared error + alpha*||w||².
    M4 uses ||Zw-y||²/(2s) + lambda*||w||²/2, hence lambda=alpha/s.

    The minimizer norm is not caller-assumed: strong convexity gives
    ||w_reference*|| <= ||Z_reference||_2 ||y||_2 / (s*lambda).
    Frobenius norms conservatively upper-bound spectral norms. Decimal
    arithmetic uses directed rounding; returned bounds are decimal strings
    so conversion to binary float cannot silently round a certificate down.
    """
    zc = _matrix(continuous_features, "continuous_features")
    zd = _matrix(reference_features, "reference_features")
    if len(zc) != len(zd) or len(zc[0]) != len(zd[0]):
        raise ValueError("paired feature matrices must have identical dimensions")
    s, p = len(zc), len(zc[0])
    try:
        y = tuple(_decimal(item, "shared_centered_targets") for item in shared_centered_targets)
    except TypeError as exc:
        raise ValueError("shared_centered_targets must be a non-empty vector") from exc
    if len(y) != s:
        raise ValueError("target count must equal the paired support row count")
    alpha_d = _decimal(alpha, "alpha")
    if alpha_d <= 0:
        raise ValueError("alpha must be strictly positive")

    with localcontext() as ctx:
        ctx.prec = _PRECISION
        ctx.rounding = ROUND_CEILING
        b_c = _upper_norm(zc)
        b_d = _upper_norm(zd)
        b = max(b_c, b_d)
        delta_rows = tuple(
            tuple(max(a - b_, b_ - a) for a, b_ in zip(row_c, row_d))
            for row_c, row_d in zip(zc, zd)
        )
        delta = _upper_norm(delta_rows)
        y_norm = _upper_vector_norm(y)

        # A downward-rounded positive lower bound is safe in denominators.
        with localcontext() as lower:
            lower.prec = _PRECISION
            lower.rounding = ROUND_FLOOR
            lambda_lower = +(alpha_d / Decimal(s))
        if lambda_lower <= 0:
            raise ValueError("regularization lower bound underflowed; certificate unavailable")

        w_bound = +(b_d * y_norm / Decimal(s) / lambda_lower)
        epsilon = +(delta / Decimal(s) * (Decimal(2) * b * w_bound + y_norm))
        stability = +(epsilon / lambda_lower)

        return {
            "certificate": "RID-M4-RIDGE-MINIMIZER-1",
            "certified": True,
            "support_count": s,
            "feature_count": p,
            "alpha_exact_float_input": str(alpha_d),
            "lambda_lower_bound": str(lambda_lower),
            "continuous_feature_frobenius_upper": str(b_c),
            "reference_feature_frobenius_upper": str(b_d),
            "paired_feature_difference_frobenius_upper": str(delta),
            "shared_target_norm_upper": str(y_norm),
            "reference_minimizer_norm_upper": str(w_bound),
            "gradient_perturbation_upper": str(epsilon),
            "coefficient_distance_upper": str(stability),
            "norm_basis": "Frobenius upper-bounds spectral norm",
            "rounding": f"Decimal precision {_PRECISION}; upward bounds and downward lambda",
        }
