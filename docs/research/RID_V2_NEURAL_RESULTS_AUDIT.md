# RID v2 neural benchmark: results audit

> **Superseded for current v2.1 release reporting:** the 100/40/100-seed tables below are historical candidate-preparation results. The completed 500-train / 200-validation / 500-test-per-scenario run is reported in [RID_V2_1_500_SEED_RESULTS.md](RID_V2_1_500_SEED_RESULTS.md). Use that report for current release claims; retain this document as the earlier audit trail.


**Status:** exploratory synthetic experiment.  
**Data provenance:** summary statistics supplied for the 100-train / 40-validation / 100-test seed run. Preserve the raw CSV/JSON artifacts with the release; this document is not a substitute for them.

## Protocol facts

The experiment trained a DeepSets-style action-set scorer on disjoint synthetic training episodes, used a separate validation partition for early stopping, and evaluated on held-out test seeds. The current training targets use simulator-derived future query means and latent damage/cost values on training episodes. This is privileged synthetic supervision, not test-set leakage, but it is stronger information than an operational policy would normally observe. A separate observable-only supervision experiment is required.

The neural predicted standard deviation is used as a ranking penalty. It is not a calibrated confidence interval. The independent statistical admission gate is the safety decision mechanism.

## Held-out summary

Values below are rounded from the run summary.

| Scenario | Policy | Mean utility | SE | Coverage | Conditional harmful-admission rate |
|---|---|---:|---:|---:|---:|
| Correlated | Greedy | -0.1555 | 0.0075 | 1.00 | 0.99 |
| Correlated | Risk-adjusted single | -0.1013 | 0.0055 | 1.00 | 0.97 |
| Correlated | RID interaction net | 0.0000 | 0.0000 | 0.00 | N/A |
| Gaussian | Greedy | -0.1649 | 0.0078 | 1.00 | 0.98 |
| Gaussian | Risk-adjusted single | -0.0950 | 0.0067 | 1.00 | 0.94 |
| Gaussian | RID interaction net | 0.0000 | 0.0000 | 0.00 | N/A |
| Heavy-tailed | Greedy | -0.1668 | 0.0084 | 1.00 | 0.99 |
| Heavy-tailed | Risk-adjusted single | -0.1029 | 0.0054 | 1.00 | 0.97 |
| Heavy-tailed | RID interaction net | 0.0000 | 0.0000 | 0.00 | N/A |
| Major shift | Greedy | +0.7444 | 0.0120 | 1.00 | 0.00 |
| Major shift | Risk-adjusted single | +0.7653 | 0.0113 | 1.00 | 0.00 |
| Major shift | FLIS | +0.2804 | 0.0251 | 0.69 | 0.029 |
| Major shift | Adaptive FLIS | +0.0938 | 0.0269 | 0.11 | 0.00 |
| Major shift | RID conservative | +0.0862 | 0.0261 | 0.10 | 0.00 |
| Major shift | RID interaction net | +0.0791 | 0.0253 | 0.09 | 0.00 |
| Partial shift | Greedy | +0.2833 | 0.0127 | 1.00 | 0.03 |
| Partial shift | Risk-adjusted single | +0.2990 | 0.0117 | 1.00 | 0.01 |
| Partial shift | FLIS | +0.0416 | 0.0097 | 0.32 | 0.219 |
| Partial shift | Adaptive FLIS | +0.0059 | 0.0059 | 0.01 | 0.00 |
| Partial shift | RID interaction net | +0.0059 | 0.0059 | 0.01 | 0.00 |
| Noisy | Greedy | -0.1583 | 0.0084 | 1.00 | 0.96 |
| Noisy | Risk-adjusted single | -0.1023 | 0.0071 | 1.00 | 0.92 |
| Noisy | RID interaction net | 0.0000 | 0.0000 | 0.00 | N/A |
| Skewed | Greedy | -0.1609 | 0.0080 | 1.00 | 0.96 |
| Skewed | Risk-adjusted single | -0.1148 | 0.0065 | 1.00 | 0.96 |
| Skewed | RID interaction net | 0.0000 | 0.0000 | 0.00 | N/A |

The full output includes additional policy rows (no-change, random, FLIS, adaptive FLIS, and conservative) and must be preserved as generated.

## Interpretation

1. The RID gate is highly conservative in several scenarios and frequently abstains. Zero utility with zero coverage is the no-change outcome, not a learned improvement.
2. In major shift, greedy and risk-adjusted-single outperform the RID interaction-net policy on mean utility and coverage in this synthetic generator. The observed zero harmful-admission rate for those baselines is specific to this finite run and generator; it is not a general safety guarantee.
3. In partial shift, risk-adjusted-single and greedy have higher mean utility and coverage than RID interaction net. FLIS has moderate coverage but a nontrivial conditional harmful-admission rate.
4. The apparent safety/usefulness trade-off cannot be summarized by utility alone. Report coverage, admission counts, conditional harmful-admission rate, retention-budget violations, and uncertainty together.
5. A policy that always abstains can achieve zero harmful admissions and zero utility. Any future evaluation must predeclare a minimum useful coverage threshold.

## Metric definitions and missing outputs

- **Coverage:** fraction of test episodes with a non-empty admitted intervention.
- **Conditional harmful-admission rate:** harmful admitted episodes divided by all admitted episodes; null when there are no admissions. Harm is defined here by non-positive realized query net utility.
- **Retention-budget violation rate:** fraction of admitted episodes whose realized retention damage exceeds the configured retention budget. This metric is not present in the supplied summary and must not be inferred from harmful-admission rate.
- **Utility SE:** descriptive standard error over test episodes. It is not by itself a multiplicity-adjusted confidence interval.

The current report does not provide enough information to certify population risk, calibrated uncertainty, or retention-budget compliance. Add episode-level paired comparisons and interval estimates in the next calibration run.

## Decision

These results are publishable as transparent exploratory synthetic findings with the limitations above. They do not demonstrate RID superiority, real-world transfer, or an operationally calibrated safety policy. The neural experiment should be labelled **privileged synthetic supervision** until an observable-only arm is implemented.
