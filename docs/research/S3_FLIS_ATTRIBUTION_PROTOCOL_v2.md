# S3 — FLIS attribution and intervention validation protocol v2

**Status:** exploratory mechanism protocol; not a confirmatory real-data study.  
**Supersedes:** the attribution-null diagnostic in v1 only. The original v1 artifact remains retained and reported in `S3_FLIS_ATTRIBUTION_V1_RESULTS.md`.

## Why v2 exists

The v1 coalition-outcome permutation shuffled all 16 measured coalition losses across coalition identities. This preserved the overall distribution of losses but also redistributed the strong planted interaction into arbitrary coalitions. Its null distribution was therefore too broad to answer the intended question about whether a specific planted pair has an interaction beyond an additive/no-interaction mechanism. The v1 diagnostic was non-discriminating (median randomization p-value 0.4825; 0/50 runs below 0.05). It is retained as a failed diagnostic, not silently replaced.

v2 uses a direct **no-interaction null generator**: it preserves the additive singleton effects and observation-noise scale but sets the planted pair interaction to zero. The test statistic is the maximum absolute pairwise FLIS dividend across all six pairs, controlling the pair-selection multiplicity within each synthetic replicate. The empirical Monte Carlo p-value is
[
hat p = \frac{1 + \sum_{b=1}^{B} \mathbf 1(T_b^{(0)} \ge |I_{\mathrm{true}}|)}{B+1}.
]
This is a synthetic generator-based diagnostic, not a population-level p-value for real tasks.

## Frozen v2 configuration

- 50 independent signal-generating seeds.
- 256 independent no-interaction null replicates per signal seed.
- Four candidate relations and all 16 coalition evaluations.
- Additive singleton effects retained in the null; planted pair interaction removed.
- Learner-level discovery/validation design unchanged: 10 discovery episodes, 20 validation episodes, 24 support examples, 128 query examples.
- The learner-level arms include exact FLIS, shuffled-relation FLIS, random, greedy, singleton-only, no-change, all-relations, polynomial crossing, tuned polynomial, tuned RBF, and oracle.
- The Hessian audit checks all 15 non-empty subsets of a four-coordinate polynomial objective with an analytically valid uniform third-derivative operator-norm upper bound.

## Metrics

- True-pair interaction sign/recovery rate.
- Significant attribution rate against the no-interaction null and median empirical p-value.
- Exact approximation interval containment, maximum absolute error, and maximum certificate width.
- Exact-FLIS true-pair selection rate.
- Paired seed-level validation-MSE differences for exact FLIS against no-change, random, greedy, singleton-only, shuffled FLIS, polynomial-crossing, and oracle.

## Interpretation and limitations

- Synthetic mechanism recovery is not evidence that FLIS is calibrated on arbitrary real model losses.
- The analytic third-derivative bound is valid only for the generated polynomial objective. RID does not currently estimate or certify such a bound for arbitrary neural models.
- Seed-level normal intervals describe variability in this fixed synthetic generator; they are not cluster-robust population intervals.
- The learner simulation has a deliberately planted two-relation interaction. A strong result is a positive-control check, not an unbiased estimate of real-world effect size.
- Real-data intervention, independent task/source sampling, compute-matched controls, and a preregistered confirmatory test remain necessary.

## Completion gate

S3 remains **IN PROGRESS** until the v2 artifact is audited, the real-data learner-intervention study is preregistered and executed, and independent review confirms the attribution and intervention analysis. Synthetic success alone cannot close S3.
