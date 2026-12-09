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


from rid import (
    FewShotRegressionTask,
    evaluate_few_shot_regression,
)


def _task(task_id, offset=0.0):
    return FewShotRegressionTask(
        task_id,
        support_features=[[0.0], [1.0], [2.0]],
        support_targets=[1.0 + offset, 3.0 + offset, 5.0 + offset],
        query_features=[[3.0], [4.0]],
        query_targets=[7.0 + offset, 9.0 + offset],
    )


def test_task_evaluation_fits_on_support_and_scores_query():
    result = evaluate_few_shot_regression([_task("a"), _task("b", 2.0)])
    assert result.n_tasks == 2
    assert result.task_ids == ("a", "b")
    assert len(result.task_mse) == 2
    assert result.mean_mse >= 0.0
    assert result.standard_error >= 0.0


def test_task_evaluation_uses_a_fresh_estimator_for_each_task():
    instances = []

    class RecordingEstimator:
        def __init__(self):
            self.fit_called = False
            instances.append(self)

        def fit(self, x, y):
            self.fit_called = True
            self.offset = y[0]
            return self

        def predict(self, x):
            assert self.fit_called
            return [self.offset] * len(x)

    evaluate_few_shot_regression(
        [_task("a"), _task("b")],
        estimator_factory=RecordingEstimator,
    )
    assert len(instances) == 2
    assert instances[0] is not instances[1]
    assert all(instance.fit_called for instance in instances)


def test_task_validation_rejects_dimension_mismatch_and_nonfinite_values():
    with pytest.raises(ValueError, match="dimensions must match"):
        FewShotRegressionTask("bad", [[1.0]], [1.0], [[1.0, 2.0]], [1.0])
    with pytest.raises(ValueError, match="finite"):
        FewShotRegressionTask("bad", [[math.inf]], [1.0], [[1.0]], [1.0])


def test_task_evaluation_rejects_duplicate_ids_and_empty_task_list():
    with pytest.raises(ValueError, match="at least one task"):
        evaluate_few_shot_regression([])
    with pytest.raises(ValueError, match="unique"):
        evaluate_few_shot_regression([_task("same"), _task("same")])


def test_task_evaluation_rejects_bad_estimator_output():
    class BadEstimator:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return [math.nan] * len(x)

    with pytest.raises(ValueError, match="finite"):
        evaluate_few_shot_regression([_task("bad")], estimator_factory=BadEstimator)


def test_task_evaluation_accepts_single_output_matrix_predictions():
    class MatrixEstimator:
        def fit(self, x, y):
            self.value = float(y[0])
            return self

        def predict(self, x):
            return [[self.value] for _ in x]

    result = evaluate_few_shot_regression(
        [_task("matrix")], estimator_factory=MatrixEstimator
    )
    assert result.n_tasks == 1
    assert result.standard_error == 0.0


def test_task_evaluation_passes_fit_options_to_each_estimator():
    seen = []

    class ConfigurableEstimator:
        def fit(self, x, y, *, epochs=0):
            seen.append(epochs)
            self.value = float(y[0])
            return self

        def predict(self, x):
            return [self.value] * len(x)

    evaluate_few_shot_regression(
        [_task("a"), _task("b")],
        estimator_factory=ConfigurableEstimator,
        fit_kwargs={"epochs": 7},
    )
    assert seen == [7, 7]


def test_task_evaluation_with_rid_numpy_neural_regressor():
    from rid import RIDModel

    def factory():
        return RIDModel(
            input_dim=1,
            output_dim=1,
            hidden_dims=(4,),
            task="regression",
            seed=11,
        )

    result = evaluate_few_shot_regression(
        [_task("numpy-neural")],
        estimator_factory=factory,
        fit_kwargs={"epochs": 2, "batch_size": 2, "learning_rate": 0.01},
    )
    assert result.n_tasks == 1
    assert math.isfinite(result.mean_mse)


def test_task_evaluation_with_rid_torch_neural_regressor():
    pytest.importorskip("torch")
    from rid import RIDTorchModel

    def factory():
        return RIDTorchModel(
            input_dim=1,
            output_dim=1,
            hidden_dims=(4,),
            task="regression",
            seed=11,
            device="cpu",
        )

    result = evaluate_few_shot_regression(
        [_task("torch-neural")],
        estimator_factory=factory,
        fit_kwargs={"epochs": 2, "batch_size": 2, "learning_rate": 0.01},
    )
    assert result.n_tasks == 1
    assert math.isfinite(result.mean_mse)

def test_paired_comparison_reports_positive_improvement_and_bound():
    from rid import FewShotRegressionEvaluation, compare_few_shot_regression

    baseline = FewShotRegressionEvaluation(
        task_ids=("a", "b", "c"),
        task_mse=(0.8, 0.7, 0.9),
        mean_mse=0.8,
        standard_error=0.057735,
    )
    candidate = FewShotRegressionEvaluation(
        task_ids=("a", "b", "c"),
        task_mse=(0.5, 0.6, 0.4),
        mean_mse=0.5,
        standard_error=0.057735,
    )
    result = compare_few_shot_regression(
        baseline, candidate, difference_bounds=(-1.0, 1.0), confidence_alpha=0.05
    )
    assert result.paired_improvements == pytest.approx((0.3, 0.1, 0.5))
    assert result.mean_improvement == pytest.approx(0.3)
    assert result.improvement_lcb < result.mean_improvement
    assert result.improvement_ucb > result.mean_improvement
    assert result.n_tasks == 3
    assert result.confidently_improves is False


def test_paired_comparison_rejects_unmatched_tasks_and_invalid_bounds():
    from rid import FewShotRegressionEvaluation, compare_few_shot_regression

    baseline = FewShotRegressionEvaluation(("a", "b"), (1.0, 1.0), 1.0, 0.0)
    candidate = FewShotRegressionEvaluation(("b", "a"), (0.5, 0.5), 0.5, 0.0)
    with pytest.raises(ValueError, match="identical task IDs"):
        compare_few_shot_regression(
            baseline, candidate, difference_bounds=(-1.0, 1.0)
        )
    candidate = FewShotRegressionEvaluation(("a", "b"), (0.5, 0.5), 0.5, 0.0)
    with pytest.raises(ValueError, match="outside difference_bounds"):
        compare_few_shot_regression(
            baseline, candidate, difference_bounds=(-0.1, 0.1)
        )


def test_paired_comparison_validates_confidence_and_sample_values():
    from rid import FewShotRegressionEvaluation, compare_few_shot_regression

    baseline = FewShotRegressionEvaluation(("a",), (1.0,), 1.0, 0.0)
    candidate = FewShotRegressionEvaluation(("a",), (0.0,), 0.0, 0.0)
    with pytest.raises(ValueError, match="confidence_alpha"):
        compare_few_shot_regression(
            baseline, candidate, difference_bounds=(-2.0, 2.0),
            confidence_alpha=1.0,
        )
    with pytest.raises(ValueError, match="finite"):
        bad = FewShotRegressionEvaluation(("a",), (math.inf,), math.inf, 0.0)
        compare_few_shot_regression(
            bad, candidate, difference_bounds=(-2.0, 2.0)
        )


def test_paired_comparison_confidently_accepts_large_consistent_gain():
    from rid import FewShotRegressionEvaluation, compare_few_shot_regression

    ids = tuple(f"task-{i}" for i in range(100))
    baseline = FewShotRegressionEvaluation(ids, (0.9,) * 100, 0.9, 0.0)
    candidate = FewShotRegressionEvaluation(ids, (0.1,) * 100, 0.1, 0.0)
    result = compare_few_shot_regression(
        baseline, candidate, difference_bounds=(-1.0, 1.0)
    )
    assert result.confidently_improves is True


def test_paired_comparison_rejects_malformed_evaluation_records():
    from rid import FewShotRegressionEvaluation, compare_few_shot_regression

    malformed = FewShotRegressionEvaluation(("a", "a"), (1.0, 1.0), 1.0, 0.0)
    valid = FewShotRegressionEvaluation(("a", "a"), (0.5, 0.5), 0.5, 0.0)
    with pytest.raises(ValueError, match="unique task IDs"):
        compare_few_shot_regression(
            malformed, valid, difference_bounds=(-1.0, 1.0)
        )
    negative = FewShotRegressionEvaluation(("a",), (-1.0,), -1.0, 0.0)
    positive = FewShotRegressionEvaluation(("a",), (0.0,), 0.0, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        compare_few_shot_regression(
            negative, positive, difference_bounds=(-1.0, 1.0)
        )


