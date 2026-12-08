# Few-shot regression adaptation

RIDPy includes a dependency-free ridge baseline and a task-level evaluation
protocol for support/query regression episodes.

## Define tasks

```python
from rid import FewShotRegressionTask, evaluate_few_shot_regression

tasks = [
    FewShotRegressionTask(
        task_id="task-a",
        support_features=[[0.0], [1.0], [2.0]],
        support_targets=[1.0, 3.0, 5.0],
        query_features=[[3.0], [4.0]],
        query_targets=[7.0, 9.0],
    ),
]

result = evaluate_few_shot_regression(tasks)
print(result.mean_mse, result.standard_error, result.n_tasks)
```

The evaluator constructs a fresh estimator for every task, fits only on that
task's support partition, and evaluates only on its query partition. A custom
estimator can be supplied through estimator_factory; it must implement
fit(X, y) and predict(X). Scalar predictions and single-output column matrices
(such as the (n, 1) arrays returned by RID's regression backends) are accepted.

## Reported quantities

- task_mse: one query mean-squared error per task.
- mean_mse: arithmetic mean across tasks.
- standard_error: sample standard deviation of task MSE divided by the square
  root of the number of tasks (zero for one task).
- n_tasks: number of evaluated episodes.

The standard error is descriptive, not a confidence interval or a finite-sample
guarantee. Inferential claims require a defensible task-sampling design,
independent tasks, predeclared comparisons, multiplicity control, and a
separate untouched confirmatory set. The API cannot establish that the
underlying support and query examples are genuinely disjoint; callers remain
responsible for correct episode construction.

## Ridge estimator

RidgeFewShotRegressor minimizes the sum of squared support residuals plus
alpha times the squared coefficient norm. Its intercept is unregularized.
It chooses a primal or dual positive-definite system according to which
dimension is smaller and solves it by Cholesky factorization. It is a classical
regression baseline, not a neural meta-learning algorithm and not evidence
of RID transfer superiority.


## Use an existing RID neural regression backend

The task evaluator is estimator-agnostic. With the optional NumPy backend,
each task can start from the same deterministic initialization and train only
on its support set:

```python
from rid import RIDModel, evaluate_few_shot_regression

def model_factory():
    return RIDModel(
        input_dim=1,
        output_dim=1,
        hidden_dims=(16,),
        task="regression",
        seed=2026,
    )

result = evaluate_few_shot_regression(
    tasks,
    estimator_factory=model_factory,
    fit_kwargs={"epochs": 20, "batch_size": 8, "learning_rate": 0.01},
)
```

Install the optional backend with `pip install "ridpy[nn]"`. For PyTorch,
use RIDTorchModel as the factory result and install `ridpy[torch]`. The
factory must return a fresh model with the same intended initial state for
each task. This helper does not perform meta-training: it evaluates
independent per-task adaptation from the initialization supplied by the
factory.
