
import pytest
from decimal import Decimal

from rid.core.ridge_certificate import certify_ridge_minimizer_stability


def test_certificate_covers_small_exact_ridge_pair():
    zc = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    zd = ((1.1, 0.0), (0.0, 0.9), (1.0, 1.0))
    y = (1.0, -1.0, 0.5)
    result = certify_ridge_minimizer_stability(zc, zd, y, alpha=0.6)
    assert result["certified"] is True
    assert Decimal(result["coefficient_distance_upper"]) >= 0
    assert Decimal(result["reference_minimizer_norm_upper"]) >= 0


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
