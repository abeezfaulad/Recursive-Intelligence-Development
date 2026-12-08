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
