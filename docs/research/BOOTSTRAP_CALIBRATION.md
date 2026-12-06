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

Run null and plausible alternative scenarios, including realistic cluster-size imbalance and dependence, before selecting a study design. Vary cluster count, cluster sizes, within-cluster noise, between-cluster heterogeneity, effect size, and multiplicity family. Record the full configuration and all results.

## Limitations

- The built-in generator assumes independent normally distributed cluster effects and independent normal within-cluster noise.
- It does not simulate arbitrary graph dependencies, source-level dependence above the chosen cluster, missing-not-at-random outcomes, adaptive selection, or data leakage.
- Its empirical coverage and error rates apply only to the specified generator and finite simulation count.
- A good result under this simple model does not certify the planned real-data design. Add design-specific simulations or use a method justified for the actual sampling process.
- This helper is a calibration diagnostic, not a p-value generator, hypothesis test for RID, or evidence of RID utility.
