# RID proof and inference follow-up status

**Snapshot:** 2026-12-06  
**Purpose:** record work completed after the initial internal M1–M6 adversarial
review. This addendum does not replace the review or certify RID externally.

## Completed follow-up work

### Numerical proof stress tests — merged PR #40

Added seeded CI tests for:
- exact finite-set FLIS versus second-order Taylor estimates on random
  symmetric cubic losses, using the tensor Frobenius norm as a valid upper
  bound on the trilinear operator norm;
- finite-step and contractive ridge-readout stability bounds on random
  paired ridge problems;
- the deterministic finite-query MSE inequality on random query matrices.

All five PR #40 workflows passed. These are numerical regression checks,
not substitutes for analytic proof or independent review.

### Optional bounded Hoeffding inference — merged PR #42

RID now supports confidence_method="hoeffding" in RIDFramework and
evaluate_candidate. It requires caller-declared deterministic ranges for
future-gain and old-task-damage outcomes. For independent, identically
distributed episode observations bounded almost surely in [a,b], the
one-sided Hoeffding radius is

    (b-a) * sqrt(log(1/alpha) / (2*n)).

The engine applies per-call Bonferroni allocation across the candidate batch
and the two gate claims, and across the two validation claims for the selected
candidate. The existing normal-approximation mode remains the default for
backward compatibility.

The API checks that observed samples lie inside the declared ranges. It
cannot prove that the underlying distributions satisfy those ranges, verify
episode independence, or verify that the candidate batch was fixed before
outcome inspection. The guarantee therefore remains conditional on the
experimental protocol.

### Cluster-bootstrap calibration warning

A 10,000-study vectorized Monte Carlo replication of the documented normal
hierarchical generator and percentile cluster-resampling algorithm, with
1,000 bootstrap resamples per study, found empirical 95% interval coverage
of:
- 90.05% for 10 balanced clusters with equal-cluster weighting;
- 93.64% for 30 balanced clusters with equal-cluster weighting;
- 92.60% for 30 unequal-size clusters with observation weighting.

Coverage Monte Carlo standard errors were approximately 0.24–0.30 percentage
points. This is a warning about possible undercoverage in these settings,
not a universal result. The percentile cluster bootstrap must be calibrated
against the actual preregistered sampling design before confirmatory use.

### Preliminary originality audit

Added a targeted literature map covering Möbius and interaction transforms,
Shapley-Taylor and Faith-Shap interaction indices, continual graph learning,
few-shot stability, and AI scientific-discovery workflows. The result is
conservative: RID's present mathematical components are established methods.
A potentially distinctive contribution may lie in the exact integrated
future-task structural-evolution policy, but that policy has not yet been
validated against strong matched controls. The audit is not systematic or
independent.

## Remaining scientific gates

1. Independent mathematician's signed review of the exact M1–M6 statements
   and implementation.
2. A defensible uniform third-derivative bound for a concrete model class, or
   explicit treatment of the FLIS derivative approximation as uncertified.
3. Sequential error control across repeated adaptive commit rounds, or a
   predeclared finite-horizon alpha-spending plan with valid per-round bounds.
4. Study-specific preregistration: target future-task estimand, episode
   construction, independent units, task clusters, missingness, baselines,
   ablations, compute budgets, and confirmatory test source.
5. A real RID structural-intervention path on a graph dataset, compared with
   no-change, ordinary adaptation, random, greedy, replay/regularisation,
   and ablation baselines over multiple seeds.
6. Independent dataset provenance, license, and attribution review.
7. External security/reliability review and operational backup/restore tests.

## Current verdict

RID's deterministic M2/M4/M5/M6 arguments have passed the internal
algebraic review under their stated assumptions. The implementation now has
more than one inference option, but neither option provides a whole-run
sequential guarantee by default. The main scientific claim—that RID-selected
structural evolution improves few-shot learning on unseen tasks—remains
unproven. Do not label RID v1.0 as scientifically validated or claim
mathematical novelty yet.
