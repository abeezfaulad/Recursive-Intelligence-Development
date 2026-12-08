"""Dependency-free ridge regression for few-shot support-set adaptation.

The objective is sum_i (y_i - <w, x_i> - b)^2 + alpha * ||w||_2^2.
The intercept b is not regularized. This is a small, deterministic baseline;
it is not a meta-learning algorithm and makes no transfer guarantee by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, log, sqrt
from numbers import Real
from statistics import fmean, stdev
from typing import Callable, Iterable, Mapping, Sequence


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



def _prediction_vector(values: object) -> tuple[float, ...]:
    """Normalize scalar, NumPy-like, or Torch-like single-output predictions."""
    if callable(getattr(values, "detach", None)):
        values = values.detach()
    if callable(getattr(values, "cpu", None)):
        values = values.cpu()
    if callable(getattr(values, "numpy", None)):
        values = values.numpy()
    if callable(getattr(values, "tolist", None)):
        values = values.tolist()
    if isinstance(values, (str, bytes)):
        raise ValueError("predictions must be a finite one-dimensional vector")
    try:
        raw = tuple(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("predictions must be a finite one-dimensional vector") from exc
    if raw and isinstance(raw[0], (list, tuple)):
        if any(not isinstance(row, (list, tuple)) or len(row) != 1 for row in raw):
            raise ValueError("predictions must contain exactly one value per query row")
        raw = tuple(row[0] for row in raw)
    return tuple(_finite_real(value, "predictions") for value in raw)


def _target_vector(values: Sequence[float], name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty vector")
    try:
        result = tuple(_finite_real(value, name) for value in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be a non-empty vector") from exc
    if not result:
        raise ValueError(f"{name} must be a non-empty vector")
    return result


@dataclass(frozen=True)
class FewShotRegressionTask:
    """One regression episode with support and query partitions.

    The evaluator fits only on support data. Query features and targets are
    retained solely for post-fit scoring. This class cannot prove that the
    caller's underlying examples are independent or correctly partitioned.
    """

    task_id: str
    support_features: tuple[tuple[float, ...], ...]
    support_targets: tuple[float, ...]
    query_features: tuple[tuple[float, ...], ...]
    query_targets: tuple[float, ...]

    def __init__(
        self,
        task_id: str,
        support_features: Sequence[Sequence[float]],
        support_targets: Sequence[float],
        query_features: Sequence[Sequence[float]],
        query_targets: Sequence[float],
    ) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        sx = _matrix(support_features, "support_features")
        sy = _target_vector(support_targets, "support_targets")
        qx = _matrix(query_features, "query_features")
        qy = _target_vector(query_targets, "query_targets")
        if len(sx) != len(sy):
            raise ValueError("support feature and target counts must match")
        if len(qx) != len(qy):
            raise ValueError("query feature and target counts must match")
        if len(sx[0]) != len(qx[0]):
            raise ValueError("support and query feature dimensions must match")
        object.__setattr__(self, "task_id", task_id)
        object.__setattr__(self, "support_features", sx)
        object.__setattr__(self, "support_targets", sy)
        object.__setattr__(self, "query_features", qx)
        object.__setattr__(self, "query_targets", qy)


@dataclass(frozen=True)
class FewShotRegressionEvaluation:
    """Descriptive task-level query-MSE summary; not a confidence certificate."""

    task_ids: tuple[str, ...]
    task_mse: tuple[float, ...]
    mean_mse: float
    standard_error: float

    @property
    def n_tasks(self) -> int:
        return len(self.task_mse)


def evaluate_few_shot_regression(
    tasks: Iterable[FewShotRegressionTask],
    *,
    estimator_factory: Callable[[], object] = RidgeFewShotRegressor,
    fit_kwargs: Mapping[str, object] | None = None,
) -> FewShotRegressionEvaluation:
    """Evaluate a fresh estimator per task using support-only fitting.

    Each estimator must implement fit(X, y, **fit_kwargs) and predict(X). The function
    reports one query MSE per task, their arithmetic mean, and the across-task
    standard error (zero for one task). The standard error is descriptive:
    it is not a simultaneous or distribution-free confidence bound, and
    tasks must be independently sampled for inferential use.
    """
    if not callable(estimator_factory):
        raise TypeError("estimator_factory must be callable")
    if fit_kwargs is None:
        fit_options = {}
    elif isinstance(fit_kwargs, Mapping):
        fit_options = dict(fit_kwargs)
    else:
        raise TypeError("fit_kwargs must be a mapping or None")
    episodes = tuple(tasks)
    if not episodes:
        raise ValueError("at least one task is required")
    if any(not isinstance(task, FewShotRegressionTask) for task in episodes):
        raise TypeError("tasks must contain FewShotRegressionTask values")
    ids = tuple(task.task_id for task in episodes)
    if len(set(ids)) != len(ids):
        raise ValueError("task_id values must be unique")

    scores = []
    for task in episodes:
        estimator = estimator_factory()
        if not callable(getattr(estimator, "fit", None)) or not callable(
            getattr(estimator, "predict", None)
        ):
            raise TypeError("estimators must implement fit(X, y) and predict(X)")
        estimator.fit(task.support_features, task.support_targets, **fit_options)
        predictions = _prediction_vector(estimator.predict(task.query_features))
        if len(predictions) != len(task.query_targets):
            raise ValueError("estimator returned the wrong number of query predictions")
        score = fsum(
            (prediction - target) ** 2
            for prediction, target in zip(predictions, task.query_targets)
        ) / len(task.query_targets)
        if not isfinite(score):
            raise ArithmeticError("query MSE is non-finite")
        scores.append(score)

    mean = fmean(scores)
    standard_error = stdev(scores) / sqrt(len(scores)) if len(scores) > 1 else 0.0
    return FewShotRegressionEvaluation(
        task_ids=ids,
        task_mse=tuple(scores),
        mean_mse=mean,
        standard_error=standard_error,
    )


@dataclass(frozen=True)
class FewShotComparison:
    """Paired candidate-minus-baseline inference over matched task episodes.

    Improvements are baseline query MSE minus candidate query MSE, so
    positive values favor the candidate. The Hoeffding lower bound is valid
    only for independent task-level differences in the declared range.
    """

    task_ids: tuple[str, ...]
    paired_improvements: tuple[float, ...]
    mean_improvement: float
    standard_error: float
    improvement_lcb: float
    improvement_ucb: float
    confidence_alpha: float
    difference_bounds: tuple[float, float]
    n_tasks: int

    @property
    def confidently_improves(self) -> bool:
        return self.improvement_lcb > 0.0


def compare_few_shot_regression(
    baseline: FewShotRegressionEvaluation,
    candidate: FewShotRegressionEvaluation,
    *,
    difference_bounds: tuple[float, float],
    confidence_alpha: float = 0.05,
) -> FewShotComparison:
    """Compare methods using paired task-level query-MSE differences.

    The paired improvement for task i is baseline_mse[i] - candidate_mse[i].
    Task IDs and order must match. The interval uses a two-sided Hoeffding
    radius (alpha/2 per tail). confidence_alpha is per comparison; callers
    making multiple comparisons must allocate alpha across them.

    Independent task sampling and a valid deterministic difference range are
    required for coverage. This function checks observed values but cannot
    verify independence or sampling design.
    """
    if not isinstance(baseline, FewShotRegressionEvaluation) or not isinstance(
        candidate, FewShotRegressionEvaluation
    ):
        raise TypeError("baseline and candidate must be FewShotRegressionEvaluation values")
    if baseline.task_ids != candidate.task_ids:
        raise ValueError("baseline and candidate must contain identical task IDs in identical order")
    if (
        not baseline.task_ids
        or len(baseline.task_ids) != len(baseline.task_mse)
        or len(candidate.task_ids) != len(candidate.task_mse)
        or len(set(baseline.task_ids)) != len(baseline.task_ids)
    ):
        raise ValueError("evaluations must contain unique task IDs aligned with non-empty task scores")
    for score in (*baseline.task_mse, *candidate.task_mse):
        if _finite_real(score, "task MSE") < 0.0:
            raise ValueError("task MSE values must be non-negative")
    if isinstance(confidence_alpha, bool):
        raise ValueError("confidence_alpha must be between zero and one")
    try:
        alpha = float(confidence_alpha)
        if len(difference_bounds) != 2:
            raise ValueError
        if isinstance(difference_bounds[0], bool) or isinstance(difference_bounds[1], bool):
            raise ValueError
        lower, upper = float(difference_bounds[0]), float(difference_bounds[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("invalid confidence_alpha or difference_bounds") from exc
    if not isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("confidence_alpha must be between zero and one")
    if not isfinite(lower) or not isfinite(upper) or lower > upper:
        raise ValueError("difference_bounds must be a finite ordered pair")

    improvements = tuple(
        _finite_real(base, "baseline task MSE")
        - _finite_real(new, "candidate task MSE")
        for base, new in zip(baseline.task_mse, candidate.task_mse)
    )
    if any(value < lower or value > upper for value in improvements):
        raise ValueError("observed paired improvement falls outside difference_bounds")
    n = len(improvements)
    mean = fsum(improvements) / n
    se = stdev(improvements) / sqrt(n) if n > 1 else 0.0
    radius = (upper - lower) * sqrt(log(2.0 / alpha) / (2.0 * n))
    return FewShotComparison(
        task_ids=baseline.task_ids,
        paired_improvements=improvements,
        mean_improvement=mean,
        standard_error=se,
        improvement_lcb=mean - radius,
        improvement_ucb=mean + radius,
        confidence_alpha=alpha,
        difference_bounds=(lower, upper),
        n_tasks=n,
    )



__all__ = [
    "RidgeFewShotRegressor",
    "FewShotRegressionTask",
    "FewShotRegressionEvaluation",
    "evaluate_few_shot_regression",
    "FewShotComparison",
    "compare_few_shot_regression",
]
