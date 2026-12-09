"""Numerical checks for the ridge-adapter structural stability corollary.

The tests exercise the derived perturbation inequalities on the actual
RIDPy RidgeFewShotRegressor. They do not certify feature-map Lipschitz
constants for arbitrary graph encoders.
"""
import numpy as np

from rid.adapt import RidgeFewShotRegressor


def test_ridge_adapter_stability_bound_controls_coefficients_intercept_and_query_loss():
    rng = np.random.default_rng(20261209)
    n, p = 18, 5
    U = rng.normal(size=(n, p))
    perturbation = rng.normal(size=(n, p))
    perturbation /= np.linalg.norm(perturbation, ord=2)
    delta = 0.015
    V = U + delta * perturbation
    y = rng.normal(size=n)
    alpha = 0.8

    model_u = RidgeFewShotRegressor(alpha=alpha).fit(U.tolist(), y.tolist())
    model_v = RidgeFewShotRegressor(alpha=alpha).fit(V.tolist(), y.tolist())

    H = np.eye(n) - np.ones((n, n)) / n
    X, Z, yc = H @ U, H @ V, H @ y
    M = max(np.linalg.norm(X, 2), np.linalg.norm(Z, 2))
    actual_delta = np.linalg.norm(U - V, 2)
    mean_bound = max(np.linalg.norm(U.mean(axis=0)), np.linalg.norm(V.mean(axis=0)))
    Cw = np.linalg.norm(yc) / alpha * (1.0 + 2.0 * M**2 / alpha)

    slope_gap = np.linalg.norm(np.asarray(model_u.coef_) - np.asarray(model_v.coef_))
    intercept_gap = abs(model_u.intercept_ - model_v.intercept_)
    slope_bound = Cw * actual_delta
    intercept_bound = (
        mean_bound * Cw + M * np.linalg.norm(yc) / (alpha * np.sqrt(n))
    ) * actual_delta
    assert slope_gap <= slope_bound + 1e-10
    assert intercept_gap <= intercept_bound + 1e-10

    uq = rng.normal(size=(7, p))
    qperturbation = rng.normal(size=(7, p))
    qperturbation /= np.linalg.norm(qperturbation, ord=2)
    qdelta = 0.02
    vq = uq + qdelta * qperturbation
    Mq = np.max(np.linalg.norm(uq, axis=1))
    actual_qdelta = np.max(np.linalg.norm(uq - vq, axis=1))
    Dp = (
        (Mq + mean_bound) * Cw * actual_delta
        + (actual_qdelta + actual_delta / np.sqrt(n))
        * M * np.linalg.norm(yc) / alpha
    )
    P = abs(float(y.mean())) + (Mq + mean_bound) * M * np.linalg.norm(yc) / alpha

    pred_u = np.asarray(model_u.predict(uq.tolist())).reshape(-1)
    pred_v = np.asarray(model_v.predict(vq.tolist())).reshape(-1)
    assert np.max(np.abs(pred_u - pred_v)) <= Dp + 1e-10

    yq = rng.uniform(-1.0, 1.0, size=len(uq))
    loss_gap = np.max(np.abs((pred_u - yq) ** 2 - (pred_v - yq) ** 2))
    assert loss_gap <= 2.0 * (P + 1.0) * Dp + 1e-10
