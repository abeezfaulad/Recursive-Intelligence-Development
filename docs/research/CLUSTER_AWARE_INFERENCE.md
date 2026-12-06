# Cluster-aware paired inference

RID's graph experiments produce paired outcomes: RID and its matched control are evaluated on the same task episodes. When multiple episodes share a graph, scaffold, source, entity, or generator, those observations are dependent. Treating every row as independent can make uncertainty intervals too narrow.

## Included helper

The function rid.benchmarks.paired_inference.cluster_bootstrap_mean accepts paired differences and a cluster identifier for each observation. It resamples clusters with replacement and keeps all observations inside each sampled cluster together. The point estimate and each bootstrap replicate use the same declared estimand.

Two estimands are supported:

- weighting="observation" (default): the mean over all observations. Larger clusters contribute more because they contain more observations.
- weighting="cluster": compute each cluster's mean first, then give each independent cluster equal weight. This targets the average cluster rather than the average observation.

Choose the estimand from the scientific target population before looking at outcomes. Do not switch weighting after inspecting which version favors RID.

paired_cluster_report(rid_losses, control_losses, cluster_ids, ...) constructs RID query loss minus control query loss. Negative values favor RID.

Example:

~~~python
from rid.benchmarks.paired_inference import paired_cluster_report

report = paired_cluster_report(
    rid_losses=rid_query_losses,
    control_losses=control_query_losses,
    cluster_ids=graph_or_source_ids,
    confidence=0.95,
    n_resamples=10_000,
    seed=2026,
    family_size=1,
    weighting="cluster",  # or "observation"
)
print(report)
~~~

Set family_size to the number of predeclared comparisons in the same multiplicity family to obtain a Bonferroni-adjusted two-sided percentile interval. Do not select this number after inspecting outcomes.

## Interpretation and limitations

- The resampling unit must be the highest independent unit justified by the data-generating process. If scaffolds share a higher-level source or collection, resample that higher-level unit.
- The method assumes sampled clusters are independent and representative of the target cluster population.
- Observation-weighted and cluster-weighted estimands answer different questions; neither is universally preferable.
- It does not correct data leakage, confounding, adaptive test reuse, or a biased task sample.
- The interval is percentile-based. It may have poor coverage with few clusters, highly unequal cluster sizes, extreme imbalance, or heavy tails. The function emits a warning when fewer than 20 clusters are present; this is a warning, not a validated threshold.
- With few independent clusters, acquire more clusters or use a design-appropriate small-sample method; do not pretend many episodes from a few graphs create a large independent sample.
- The helper reports a descriptive interval, not a p-value or a proof of causal effect.
- Always report cluster count, cluster-size distribution, per-cluster outcomes, acceptance coverage, retention violations, failed runs, and sensitivity analyses.

Before confirmatory use, simulate the planned design under null and plausible alternatives and check interval coverage, type-I error, and power. Freeze the analysis before final-test access. See the preregistration template and validation gates.
