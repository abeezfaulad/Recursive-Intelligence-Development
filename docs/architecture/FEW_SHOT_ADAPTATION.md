# Few-shot ridge adaptation baseline

RIDPy provides `RidgeFewShotRegressor` as a small, dependency-free reference
adapter for evaluating support/query protocols. It is deliberately a
transparent classical baseline, not a neural meta-learner.

```python
from rid import RidgeFewShotRegressor

support_x = [[0.0], [1.0], [2.0]]
support_y = [1.0, 3.0, 5.0]
query_x = [[3.0], [4.0]]

adapter = RidgeFewShotRegressor(alpha=1e-3)
adapter.fit(support_x, support_y)
predictions = adapter.predict(query_x)
print(predictions)
```

## Objective and solver

For support features (X\in\mathbb{R}^{n\times p}), targets (y\), and
strictly positive penalty (lambda), it minimizes

`sum_i (y_i - b - x_i^T w)^2 + lambda * ||w||_2^2`.

The intercept is not penalized. With an intercept, the implementation centers
the support features and targets before solving. It uses the primal
`(X^T X + lambda I) w = X^T y` system when (p\le n), and the dual
`(X X^T + lambda I) a = y; w = X^T a` system when (p>n).
Both systems are positive definite in exact arithmetic because lambda is
strictly positive. Cholesky factorization is used, with explicit detection of
numerical failure. The smaller system is solved, which is useful when the
support set is very small or feature dimension is large.

The penalty corresponds to a sum-of-squares objective, not a mean-squared
objective. Changing the support-set size therefore changes the relative
regularization unless alpha is adjusted deliberately.

## Scope and limitations

- Single-output regression only.
- Pure Python implementation; intended for small and medium support systems,
  not high-throughput production training.
- Dense inputs only; no sparse matrix or GPU support.
- No automatic hyperparameter selection or task-distribution learning.
- No transfer guarantee follows from fitting this estimator. Evaluate on
  query examples and across held-out tasks.
- For larger neural workloads, use RID's optional backend integrations.

This baseline enables reproducible comparisons and provides an interpretable
few-shot adaptation component without adding a mandatory numerical dependency.
