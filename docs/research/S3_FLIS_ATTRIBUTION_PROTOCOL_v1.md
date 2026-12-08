# S3 — FLIS attribution and intervention validation protocol v1

**Status:** exploratory protocol; not a confirmatory claim.  
**Branch:** `research/s3-flis-attribution`  
**Purpose:** determine whether FLIS attributes higher-order relational value correctly, whether the second-order approximation is calibrated under a known smoothness bound, and whether FLIS-guided relation selection improves few-shot learner outcomes.

## Research questions

1. Does exact finite-set FLIS recover planted interaction dividends rather than merely rank strong singleton effects?
2. Does the exact attribution exceed a coalition-label permutation negative control?
3. When a valid uniform third-derivative bound is known, do second-order FLIS intervals contain exact Boolean-corner interactions?
4. Does FLIS-guided relation selection improve held-out few-shot query loss over no-change, random, greedy, singleton-only, and strong non-structural baselines?

## Separation of evidence

S3 reports three evidence layers separately:
- **Algebraic/controlled attribution:** exact recovery in a synthetic objective with known interaction ground truth.
- **Approximation calibration:** deterministic interval containment on a polynomial objective with an analytically valid derivative bound.
- **Learner-level exploratory experiment:** existing independent discovery/validation episode generator in `rid.benchmarks.structural_transfer`, with validation episodes not used for relation selection or baseline tuning.

None of these layers alone establishes real-world utility, causal benefit, generalization, or novelty.

## Frozen exploratory configuration

Default run:
- 50 independent seeds.
- 10 discovery episodes and 20 validation episodes per seed.
- 24 support examples and 128 query examples per episode.
- Four candidate relations; the planted signal is a two-relation interaction.
- 256 coalition-label permutations per seed for the negative-control diagnostic.
- Exact FLIS uses all (2^4=16) coalition measurements.
- Second-order approximation is checked on all non-empty subsets of a four-coordinate polynomial objective.

The benchmark is synthetic and is intended to falsify implementation/mechanism assumptions, not stand in for a public-data study.

## Primary metrics

- Exact true-pair interaction sign/recovery rate.
- Permutation-control exceedance rate and empirical randomization p-value.
- Approximation interval containment rate, maximum absolute error, and maximum certified bound.
- Exact-FLIS true-pair selection rate.
- Paired validation-MSE differences: exact FLIS minus no-change, random, greedy, singleton-only, and oracle.
- Per-method validation MSE and between-seed uncertainty.

Lower query MSE is better. A negative paired difference favors exact FLIS. Report the number of seeds and all raw seed-level outcomes.

## Interpretation rules

- Algebraic recovery is not learner utility.
- A small permutation p-value is only a diagnostic under the stated coalition-label exchangeability construction; it is not a population-level p-value for real tasks.
- Approximation containment is meaningful only because the benchmark supplies a valid analytic (M_3). The current library does not estimate or certify (M_3) for arbitrary neural models.
- A learner-level synthetic advantage is exploratory and must be replicated on independently sourced data with frozen task splits, matched capacity/compute, and cluster-aware inference.
- Do not tune against validation outcomes. Any design change after reviewing this run starts a new exploratory version.
- A failed metric remains a reported negative result; no thresholds are changed after seeing results.

## S3 completion gate

S3 is **not complete** until:
1. the implementation and tests pass;
2. the full frozen exploratory run and artifacts are retained;
3. exact-vs-permutation and approximation diagnostics are audited;
4. learner-level paired comparisons are reported with uncertainty;
5. at least one independently sourced real-data learner-intervention study is preregistered and executed before making a real-world attribution/utility claim;
6. code review confirms that discovery, validation, and query roles are not crossed.

Passing the synthetic suite can close the mechanism-smoke subtask only. It cannot close the full S3 research milestone.
