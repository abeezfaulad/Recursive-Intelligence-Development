import math

import pytest

from rid import RidgeFewShotRegressor


def test_recovers_simple_linear_relation_with_small_regularization():
    x = [[0.0], [1.0], [2.0], [3.0]]
    y = [1.0, 3.0, 5.0, 7.0]
    model = RidgeFewShotRegressor(alpha=1e-8).fit(x, y)
    assert model.predict([[4.0], [5.0]]) == pytest.approx((9.0, 11.0), abs=1e-6)
    assert model.intercept_ == pytest.approx(1.0, abs=1e-6)
    assert model.n_features_in_ == 1
    assert model.n_support_ == 4


def test_dual_solver_handles_more_features_than_support_examples():
    x = [[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, 1.0, 3.0]]
    y = [2.0, -1.0]
    model = RidgeFewShotRegressor(alpha=0.5).fit(x, y)
    assert len(model.coef_) == 4
    assert all(math.isfinite(value) for value in model.predict(x))


def test_intercept_can_be_disabled():
    model = RidgeFewShotRegressor(alpha=0.1, fit_intercept=False).fit(
        [[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0]
    )
    assert model.intercept_ == 0.0
    assert model.predict([[4.0]])[0] == pytest.approx(112.0 / 14.1)


def test_failed_refit_does_not_destroy_previous_fitted_state():
    model = RidgeFewShotRegressor().fit([[0.0], [1.0]], [1.0, 2.0])
    previous = model.predict([[2.0]])
    with pytest.raises(ValueError):
        model.fit([[1.0], [2.0]], [1.0])
    assert model.predict([[2.0]]) == previous


def test_rejects_invalid_alpha_and_input_shapes():
    for alpha in (0.0, -1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError):
            RidgeFewShotRegressor(alpha)
    with pytest.raises(ValueError, match="rectangular"):
        RidgeFewShotRegressor().fit([[1.0], [1.0, 2.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="equal row counts"):
        RidgeFewShotRegressor().fit([[1.0], [2.0]], [1.0])


def test_rejects_non_finite_values_and_wrong_prediction_dimension():
    model = RidgeFewShotRegressor().fit([[0.0], [1.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[math.inf]])
    with pytest.raises(ValueError, match="dimension"):
        model.predict_one([1.0, 2.0])


def test_model_must_be_fitted_before_prediction():
    with pytest.raises(AttributeError, match="not fitted"):
        RidgeFewShotRegressor().predict([[1.0]])
