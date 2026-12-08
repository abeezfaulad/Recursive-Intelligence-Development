# S1 learned-RID development pilot result — 2026-12-08

**Workflow:** [48114610724](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48114610724)  
**Artifact:** #16194720008 (`rid-s1-goodpcba-development-48114610724`)  
**Source commit:** `19be0025b2d42617249b452d383efc3515d802f9d2328b7ccbbcdfe400a15651`  
**Status:** development-only; not confirmatory.

## Correctly attributed primary learned contrast

The corrected runner separately aggregates learned RID versus the parameter-matched rank-4 adapter control. The estimand is the equal-task mean of one-half equal-scaffold positive-class risk plus one-half equal-scaffold negative-class risk. Positive RID-minus-control values favor the control.

- Mean learned RID minus matched adapter: **+0.0040446**.
- Across-task SD: **0.0123381**.
- Crossed task/scaffold/class percentile bootstrap 95% interval: **[−0.0006524, +0.0092075]**.
- One-sided 95% upper confidence bound: **+0.0081771**.
- 30 development assay tasks, 4,749 scaffold clusters, 92,699 task/scaffold/class cells, 2,000 bootstrap resamples.
- The interval crosses zero; the point estimate is unfavorable to learned RID.
- Task-level effects are heterogeneous.

This is inconclusive development evidence. It is not evidence of equivalence, non-inferiority, superiority, or impossibility. The crossed pigeonhole bootstrap assumes independent task and scaffold sampling clusters; those assumptions still require calibration and sensitivity analysis. Its percentile interval is not a confirmatory guarantee.

## Other contrasts remain distinct

The same artifact's legacy top-level contrast is fixed-relation RID versus the parameter-matched non-relational quadratic control:

- Mean: **+0.0000314**.
- 95% development interval: **[−0.0054405, +0.0087649]**.

The earlier expanded-grid attempt-1 contrast (fixed RID versus plain GINE) is a separate comparison and must not be conflated with either parameter-matched contrast.

## Data-access boundary

The runner reports `official_ood_test_file_opened_by_this_script = false`. The 31 reserved confirmatory assay identities remain unopened. The workflow completed successfully, but CI success validates execution only.

## Decision

**S1 remains ACTIVE — NOT PASSED.** The latest development result does not support opening confirmatory outcomes. Next steps:

1. Freeze a practically meaningful superiority margin and a non-inferiority/safety margin before confirmatory evaluation.
2. Calibrate the crossed task/scaffold/class inference procedure under realistic task/scaffold dependence and missingness using simulations that do not use reserved outcomes.
3. Perform assurance/power simulations using the actual 31-task confirmatory design and plausible effect heterogeneity; the existing sample-size sensitivity diagnostic is not a power certificate.
4. Complete relation-label shuffle, first-order-only, interaction-only, and matched-control ablations on discovery/development data.
5. Profile training and inference cost, and audit the learned dictionary's stability across seeds.
6. Freeze exact source commit, data manifest, analysis code, endpoint, margins, and stop rules before any confirmatory test access.

No claim is made that the architecture outperforms general-purpose AI frameworks.


## Inference calibration and frozen confirmatory protocol — 2026-12-09

A separate two-way task/scaffold CR1-style cluster-robust sensitivity interval was added alongside the existing pigeonhole bootstrap. The estimator's finite-sample behavior was checked in a crossed random-effects Monte Carlo calibration with 30 task clusters, 100 scaffold clusters, positive/negative class balancing, and 500 replicates per missingness condition.

Workflow [#48135810230](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48135810230) passed. Artifact #16201846767 reports nominal 95% interval coverage:
- 10% MCAR missingness: **95.0%**
- 30% MCAR missingness: **95.4%**
- 50% MCAR missingness: **96.2%**
- 70% MCAR missingness: **95.2%**
- No negative variance estimates were clipped in any scenario.

This calibration supports the CR1 interval under the stated crossed random-effects model and MCAR missingness only. It does not establish validity under MNAR assay missingness, nested dependencies, or arbitrary task/scaffold dependence.

The confirmatory analysis plan is now frozen in [S1_CONFIRMATORY_PROTOCOL_v1.json](S1_CONFIRMATORY_PROTOCOL_v1.json). The primary contrast is learned RID minus its parameter-matched adapter control; the predeclared practical superiority margin is −0.01 class-balanced query-log-loss units. A pass requires all 31 preassigned confirmatory assay tasks to be evaluable, the one-sided 95% CR1 upper bound below −0.01, a non-conflicting two-way bootstrap sensitivity result, and a passed calibration gate. The −0.01 margin is an investigator-selected operational threshold, not an externally validated domain standard.

The frozen confirmatory workflow [#48136787515](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48136787515) has been queued. It runs training and development-only C selection first, then opens the official OOD test payload and copies only the 31 preassigned confirmatory assay label columns for query evaluation. The reserved outcomes have not yet been accessed as of this report.

**S1 remains ACTIVE — NOT PASSED pending the confirmatory result.** A completed negative test will close this specific GOOD-PCBA claim as unsupported; it will not prove that all RID formulations or datasets are impossible.


## Seven-arm ablation pilot — preliminary descriptive extraction

The first completed seven-arm run [#48130431292](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48130431292), artifact #16200942412, trained all seven arms on the 30 development tasks. It predates the separate crossed-cluster aggregation for each ablation, so the following are **descriptive task-level summaries only**; their t intervals do not account for scaffold dependence and must not be used as confirmatory inference.

Mean validation class-balanced log loss across seeds/tasks:
- Full learned RID: **0.68637**
- Matched adapter control: **0.68265**
- First-order-only learned relation channels: **0.67864**
- Interaction-only channels: **0.68583**

Descriptive task-level differences:
- First-order-only minus adapter: **−0.00401**; 21/30 task means favored first-order-only.
- Full learned RID minus first-order-only: **+0.00773**; only 8/30 task means favored full learned RID.
- Interaction-only minus adapter: **+0.00318**; 13/30 task means favored interaction-only.

This points to a useful mechanism hypothesis: first-order learned relation channels may carry most of the signal, while the pairwise interaction expansion may add complexity without improving the held-out few-shot readout. It is not established yet. The newer development workflow [#48134678495](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48134678495) adds paired task/scaffold/class ablation contrasts and both CR1 and bootstrap sensitivity intervals; those are the preferred ablation results once its artifact is available.
