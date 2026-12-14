
import pytest
from decimal import Decimal
from math import sqrt

from rid.adapt import RidgeFewShotRegressor

from rid.core.ridge_certificate import (
    _sqrt_upper,
    _upper_vector_norm,
    certify_ridge_minimizer_stability,
    certify_ridge_solver_residual,
)


def test_certificate_covers_small_exact_ridge_pair():
    zc = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    zd = ((1.1, 0.0), (0.0, 0.9), (1.0, 1.0))
    y = (1.0, -1.0, 0.5)
    result = certify_ridge_minimizer_stability(zc, zd, y, alpha=0.6)
    assert result["certified"] is True
    assert Decimal(result["coefficient_distance_upper"]) >= 0
    assert Decimal(result["reference_minimizer_norm_upper"]) >= 0
    continuous = RidgeFewShotRegressor(alpha=0.6, fit_intercept=False).fit(zc, y)
    reference = RidgeFewShotRegressor(alpha=0.6, fit_intercept=False).fit(zd, y)
    observed = sqrt(sum((a - b) ** 2 for a, b in zip(continuous.coef_, reference.coef_)))
    assert Decimal(str(observed)) <= Decimal(result["coefficient_distance_upper"])


def test_certificate_zero_difference_gives_zero_stability_bound():
    z = ((1.0, 2.0), (3.0, 4.0))
    result = certify_ridge_minimizer_stability(z, z, (1.0, -1.0), alpha=1.0)
    assert Decimal(result["paired_feature_difference_frobenius_upper"]) == 0
    assert Decimal(result["coefficient_distance_upper"]) == 0


@pytest.mark.parametrize(
    "zc, zd, y, alpha",
    [
        ((), (), (), 1.0),
        (((1.0,),), ((1.0, 2.0),), (1.0,), 1.0),
        (((1.0,),), ((1.0,),), (), 1.0),
        (((1.0,),), ((1.0,),), (1.0, 2.0), 1.0),
        (((float("inf"),),), ((1.0,),), (1.0,), 1.0),
        (((1.0,),), ((1.0,),), (1.0,), 0.0),
    ],
)
def test_certificate_fails_closed_on_invalid_inputs(zc, zd, y, alpha):
    with pytest.raises(ValueError):
        certify_ridge_minimizer_stability(zc, zd, y, alpha=alpha)


def test_certificate_handles_large_finite_values_without_float_square_overflow():
    result = certify_ridge_minimizer_stability(
        ((1e150, 0.0), (0.0, 1e150)),
        ((1e150, 1.0), (0.0, 1e150)),
        (1e150, -1e150),
        alpha=1e100,
    )
    assert result["certified"] is True
    assert Decimal(result["continuous_feature_frobenius_upper"]) > 0
    assert Decimal(result["coefficient_distance_upper"]) >= 0


def test_decimal_square_root_norm_rounds_up_even_when_sqrt_uses_half_even():
    from decimal import ROUND_CEILING, localcontext

    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        exact_squared_norm = Decimal(3)
        upper = _sqrt_upper(exact_squared_norm)
        with localcontext() as check:
            check.prec = 180
            assert upper * upper >= exact_squared_norm


def test_exact_rational_gradient_residual_bounds_ridge_solver_error():
    z = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    y = (1.0, -1.0, 0.5)
    alpha = 0.6
    fitted = RidgeFewShotRegressor(alpha, fit_intercept=False).fit(z, y)
    result = certify_ridge_solver_residual(
        z, y, fitted.coef_, alpha=alpha
    )
    assert result["certified"] is True
    assert Decimal(result["gradient_residual_norm_upper"]) >= 0
    assert Decimal(result["solver_coefficient_error_upper"]) >= 0


def test_vector_norm_uses_certified_upward_square_root():
    # sqrt(3) is not exactly representable at the certificate precision.
    upper = _upper_vector_norm((Decimal(1), Decimal(1), Decimal(1)))
    with __import__("decimal").localcontext() as ctx:
        ctx.prec = 180
        assert upper * upper >= Decimal(3)


def test_certificate_normalizes_oversized_integer_conversion_failure():
    huge_integer = 10**10000
    with pytest.raises(ValueError, match="finite real values"):
        certify_ridge_minimizer_stability(
            ((huge_integer,),),
            ((1.0,),),
            (1.0,),
            alpha=1.0,
        )
