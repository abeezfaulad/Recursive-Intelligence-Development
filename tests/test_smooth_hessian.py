import numpy as np
import pytest

from rid.core import estimate_gaussian_smoothed_hessian


def test_gaussian_smoothed_hessian_recovers_quadratic_hessian():
    matrix = np.array([[2.0, -0.7], [-0.7, 1.3]])
    linear = np.array([0.2, -0.4])

    def gradient(x):
        return matrix @ x + linear

    result = estimate_gaussian_smoothed_hessian(
        gradient, [0.3, -0.2], sigma=0.4, samples=80_000, seed=17
    )
    np.testing.assert_allclose(result.hessian, matrix, atol=0.035, rtol=0.0)
    assert result.standard_error.shape == (2, 2)
    assert np.all(result.standard_error >= 0.0)
    assert result.sigma == 0.4
    assert result.samples == 80_000


def test_gaussian_smoothed_hessian_recovers_smoothed_relu_curvature():
    # For f(x)=ReLU(x), f_sigma''(0)=1/(sigma*sqrt(2*pi)).
    sigma = 0.7

    def relu_gradient(x):
        return (np.asarray(x) > 0.0).astype(float)

    result = estimate_gaussian_smoothed_hessian(
        relu_gradient, [0.0], sigma=sigma, samples=120_000, seed=29
    )
    expected = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
    assert result.hessian[0, 0] == pytest.approx(expected, abs=0.012)
    # This is curvature of the Gaussian-smoothed ReLU, not the raw ReLU.
    assert result.hessian[0, 0] > 0.0


@pytest.mark.parametrize(
    "point, sigma, samples",
    [
        ([], 1.0, 10),
        ([float("nan")], 1.0, 10),
        ([0.0], 0.0, 10),
        ([0.0], 1.0, 1),
    ],
)
def test_smooth_hessian_rejects_invalid_parameters(point, sigma, samples):
    with pytest.raises(ValueError):
        estimate_gaussian_smoothed_hessian(
            lambda x: np.ones_like(x), point,
            sigma=sigma, samples=samples,
        )


def test_smooth_hessian_rejects_wrong_gradient_shape():
    with pytest.raises(ValueError, match="matching point"):
        estimate_gaussian_smoothed_hessian(
            lambda x: np.ones(2), [0.0], sigma=1.0, samples=10
        )
