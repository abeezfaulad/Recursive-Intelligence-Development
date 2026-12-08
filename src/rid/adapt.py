"""Dependency-free ridge regression for few-shot support-set adaptation.

The objective is sum_i (y_i - <w, x_i> - b)^2 + alpha * ||w||_2^2.
The intercept b is not regularized. This is a small, deterministic baseline;
it is not a meta-learning algorithm and makes no transfer guarantee by itself.
"""
from __future__ import annotations

from math import fsum, isfinite, sqrt
from numbers import Real
from typing import Sequence


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real numbers")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def _matrix(values: Sequence[Sequence[float]], name: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    try:
        rows = tuple(tuple(_finite_real(v, name) for v in row) for row in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-empty rectangular matrix") from exc
    if not rows or not rows[0]:
        raise ValueError(f"{name} must have at least one row and one column")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"{name} must be rectangular")
    return rows


def _cholesky_solve(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> tuple[float, ...]:
    """Solve a symmetric positive-definite system using Cholesky factorization."""
    size = len(rhs)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            residual = matrix[i][j] - fsum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if not isfinite(residual) or residual <= 0.0:
                    raise ArithmeticError("ridge system is numerically non-positive-definite")
                lower[i][j] = sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]

    forward = [0.0] * size
    for i in range(size):
        forward[i] = (rhs[i] - fsum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i]

    solution = [0.0] * size
    for i in range(size - 1, -1, -1):
        solution[i] = (
            forward[i] - fsum(lower[j][i] * solution[j] for j in range(i + 1, size))
        ) / lower[i][i]
    if any(not isfinite(value) for value in solution):
        raise ArithmeticError("ridge solve produced non-finite coefficients")
    return tuple(solution)


class RidgeFewShotRegressor:
    """Closed-form L2-regularized regression adapted from a support set.

    Parameters
    ----------
    alpha:
        Strictly positive ridge penalty. The objective uses a *sum* of squared
        residuals (not their mean) plus alpha times the squared coefficient
        norm. The intercept, when enabled, is not penalized.
    fit_intercept:
        Whether to center the support features and targets and fit an intercept.

    Notes
    -----
    Uses the primal system when features <= support examples and the dual
    system otherwise. It requires no NumPy or PyTorch dependency. This is
    intended as a transparent baseline and small-support adapter, not as a
    replacement for large-scale neural training.
    """

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True) -> None:
        self.alpha = _finite_real(alpha, "alpha")
        if self.alpha <= 0.0:
            raise ValueError("alpha must be strictly positive")
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a bool")
        self.fit_intercept = fit_intercept
        self._coef: tuple[float, ...] | None = None
        self._intercept: float | None = None
        self._n_support: int | None = None

    @property
    def coef_(self) -> tuple[float, ...]:
        """Fitted coefficient vector; available after fit()."""
        if self._coef is None:
            raise AttributeError("model is not fitted; call fit() first")
        return self._coef

    @property
    def intercept_(self) -> float:
        """Fitted intercept; available after fit()."""
        if self._intercept is None:
            raise AttributeError("model is not fitted; call fit() first")
        return self._intercept

    @property
    def n_features_in_(self) -> int:
        if self._coef is None:
            raise AttributeError("model is not fitted; call fit() first")
        return len(self._coef)

    @property
    def n_support_(self) -> int:
        if self._n_support is None:
            raise AttributeError("model is not fitted; call fit() first")
        return self._n_support

    def fit(
        self, support_features: Sequence[Sequence[float]], support_targets: Sequence[float]
    ) -> "RidgeFewShotRegressor":
        """Fit from a support set and return this estimator."""
        x = _matrix(support_features, "support_features")
        try:
            y = tuple(_finite_real(value, "support_targets") for value in support_targets)
        except TypeError as exc:
            raise ValueError("support_targets must be a non-empty vector") from exc
        if len(y) != len(x):
            raise ValueError("support_features and support_targets must have equal row counts")
        if not y:
            raise ValueError("support_targets must be non-empty")

        n, p = len(x), len(x[0])
        x_mean = tuple(fsum(row[j] for row in x) / n for j in range(p)) if self.fit_intercept else (0.0,) * p
        y_mean = fsum(y) / n if self.fit_intercept else 0.0
        centered_x = tuple(tuple(row[j] - x_mean[j] for j in range(p)) for row in x)
        centered_y = tuple(value - y_mean for value in y)

        if p <= n:
            gram = [
                [fsum(row[i] * row[j] for row in centered_x) + (self.alpha if i == j else 0.0)
                 for j in range(p)]
                for i in range(p)
            ]
            rhs = [fsum(centered_x[r][j] * centered_y[r] for r in range(n)) for j in range(p)]
            coefficients = _cholesky_solve(gram, rhs)
        else:
            gram = [
                [fsum(centered_x[i][k] * centered_x[j][k] for k in range(p))
                 + (self.alpha if i == j else 0.0)
                 for j in range(n)]
                for i in range(n)
            ]
            dual = _cholesky_solve(gram, centered_y)
            coefficients = tuple(
                fsum(centered_x[i][j] * dual[i] for i in range(n))
                for j in range(p)
            )

        intercept = y_mean - fsum(x_mean[j] * coefficients[j] for j in range(p))
        if not isfinite(intercept):
            raise ArithmeticError("ridge solve produced a non-finite intercept")

        # Publish fitted state only after every calculation succeeds.
        self._coef = tuple(coefficients)
        self._intercept = intercept
        self._n_support = n
        return self

    def predict_one(self, features: Sequence[float]) -> float:
        """Predict one row."""
        if self._coef is None or self._intercept is None:
            raise AttributeError("model is not fitted; call fit() first")
        try:
            row = tuple(_finite_real(value, "features") for value in features)
        except TypeError as exc:
            raise ValueError("features must be a vector") from exc
        if len(row) != len(self._coef):
            raise ValueError("feature vector has the wrong dimension")
        prediction = self._intercept + fsum(a * b for a, b in zip(row, self._coef))
        if not isfinite(prediction):
            raise ArithmeticError("prediction is non-finite")
        return prediction

    def predict(self, features: Sequence[Sequence[float]]) -> tuple[float, ...]:
        """Predict a rectangular batch of rows."""
        rows = _matrix(features, "features")
        if self._coef is None:
            raise AttributeError("model is not fitted; call fit() first")
        if len(rows[0]) != len(self._coef):
            raise ValueError("feature matrix has the wrong number of columns")
        return tuple(self.predict_one(row) for row in rows)

    def mean_squared_error(
        self, features: Sequence[Sequence[float]], targets: Sequence[float]
    ) -> float:
        """Compute mean squared error on explicitly supplied evaluation data."""
        predictions = self.predict(features)
        try:
            actual = tuple(_finite_real(value, "targets") for value in targets)
        except TypeError as exc:
            raise ValueError("targets must be a non-empty vector") from exc
        if len(actual) != len(predictions):
            raise ValueError("features and targets must have equal row counts")
        if not actual:
            raise ValueError("targets must be non-empty")
        return fsum((pred - target) ** 2 for pred, target in zip(predictions, actual)) / len(actual)


__all__ = ["RidgeFewShotRegressor"]
