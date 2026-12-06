# Simulation-based calibration of cluster-bootstrap inference

The helper rid.benchmarks.bootstrap_calibration.simulate_cluster_bootstrap_calibration performs a design diagnostic under a declared, simple hierarchical generator:

1. Draw independent cluster effects from a normal distribution centered at the specified true paired effect.
2. Draw observation-level noise independently within each cluster.
3. Compute a cluster-bootstrap confidence interval for each simulated study.
4. Report empirical interval coverage and the rate at which intervals exclude zero.

When the true effect is zero, zero-exclusion is an empirical type-I error estimate under this generator. When the true effect is nonzero, it is an empirical power estimate. Coverage Monte Carlo standard error is reported to show simulation precision.

Example:

~~~python
from rid.benchmarks.bootstrap_calibration import (
    simulate_cluster_bootstrap_calibration,
)

report = simulate_cluster_bootstrap_calibration(
    n_simulations=500,
    n_clusters=30,
    cluster_sizes=[2, 2, 3, 3, 4] * 6,
    true_effect=0.0,
    cluster_sd=0.5,
    within_cluster_sd=0.5,
    confidence=0.95,
    n_resamples=1_000,
    seed=2026,
    weighting="cluster",
)
print(report)
~~~

## Additional null-calibration diagnostic

A separate vectorized Monte Carlo replication of the documented normal
hierarchical generator and percentile cluster-resampling algorithm was run
with 10,000 simulated studies and 1,000 cluster-bootstrap resamples per study.
The true effect was zero, cluster-effect standard deviation was 0.5, and
within-cluster observation-noise standard deviation was 0.5.

| Design and estimand | Empirical 95% interval coverage | Coverage Monte Carlo SE | Empirical zero-exclusion rate |
|---|---:|---:|---:|
| 10 balanced clusters, equal-cluster weighted | 90.05% | 0.30% | 9.95% |
| 30 balanced clusters, equal-cluster weighted | 93.64% | 0.24% | 6.36% |
| 30 unequal-size clusters, observation weighted | 92.60% | 0.26% | 7.40% |

The unequal cluster-size pattern was [1, 1, 2, 2, 3, 3, 4, 5, 6, 8]
repeated three times. These results are a warning that the percentile
cluster-bootstrap interval can undercover in this simple setting, especially
with few independent clusters. They are not proof of a universal failure,
and they are not a substitute for running the repository helper with the
exact preregistered design. They do mean that the current helper must not be
described as having nominal 95% coverage without study-specific calibration.

## Study-design guidance

Run null and plausible alternative scenarios, including realistic
cluster-size imbalance and dependence, before selecting a study design. Vary
cluster count, cluster sizes, within-cluster noise, between-cluster
heterogeneity, effect size, and multiplicity family. Record the full
configuration and all results. Compare percentile bootstrap with justified
alternatives when calibration is poor; do not choose the method solely
because it produces narrower intervals.

## Limitations

- The built-in generator assumes independent normally distributed cluster
  effects and independent normal within-cluster noise.
- It does not simulate arbitrary graph dependencies, source-level dependence
  above the chosen cluster, missing-not-at-random outcomes, adaptive
  selection, or data leakage.
- Its empirical coverage and error rates apply only to the specified
  generator and finite simulation count.
- A good result under this simple model does not certify the planned real-data
  design. Add design-specific simulations or use a method justified for the
  actual sampling process.
- This helper is a calibration diagnostic, not a p-value generator,
  hypothesis test for RID, or evidence of RID utility.
