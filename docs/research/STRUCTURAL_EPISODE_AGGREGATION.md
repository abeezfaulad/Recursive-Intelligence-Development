# Multi-seed matched episode aggregation

The aggregator accepts repeated `StructuralEpisodeResult` values and an
explicit episode-to-independent-cluster mapping. It reports per-policy query
loss conditional on selection, selection coverage, abstention counts, and
paired comparison summaries against the no-change baseline.

## Seed and cluster handling

Seeds are algorithmic repeats, not independent data clusters. For each
episode, paired query-loss differences are averaged across seeds first. The
resulting episode-level differences are summarized in two ways:

- Observation-weighted: each episode has equal weight.
- Equal-cluster-weighted: episode differences are averaged within each
  caller-specified independent cluster, then clusters receive equal weight.

A percentile cluster-bootstrap interval is provided when at least two
independent clusters have paired observations. It is explicitly descriptive:
coverage is not guaranteed under arbitrary within-cluster dependence,
adaptive selection, or a misspecified cluster definition.

## Interpretation limits

- Query loss is conditional on the policy selecting a candidate; abstentions
  are reported separately and excluded from paired query comparisons.
- Pairwise comparisons use only episodes/seeds where both methods produced
  query outcomes. Report coverage alongside the conditional loss difference.
- Seeds are averaged within episode before cluster resampling; they do not
  inflate the independent-cluster count.
- The caller must supply scientifically valid independent cluster IDs and
  define the study population, primary estimand, multiplicity, and confirmatory
  inference procedure. This helper does not choose or preregister those.
- No GOOD-PCBA empirical outcome is included by this software-only PR.
