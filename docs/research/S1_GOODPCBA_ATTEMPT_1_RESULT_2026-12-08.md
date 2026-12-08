# S1 attempt 1 report — GOOD-PCBA development study

**Attempt 1 decision: CLOSED — NOT DEMONSTRATED on development data.**  
**Overall S1 milestone: ACTIVE — redesign/retest required.**  
**Scope:** this closes only the first GOOD-PCBA development study attempt under its development-only stop rule. It does not complete or retire S1, and it does not prove that every possible RID design fails.  
**Date:** 2026-12-08  
**Tracking:** [Issue #97](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues/97)  
**Implementation:** [PR #99](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/99)

## 1. Question tested

Does a two-layer bond-aware GINE encoder augmented with a fixed RID latent-relation feature map achieve lower class-balanced query log loss on previously unseen GOOD-PCBA assay tasks after a five-positive/five-negative support update, compared with the same plain GINE backbone?

This is a specific algorithm comparison on one molecular graph task family. It is not a comparison against TensorFlow or PyTorch as general-purpose frameworks. It does not isolate FLIS as a causal component; dedicated relational/FLIS attribution is reserved for S3.

## 2. Data and feasibility

- Dataset: pinned GOOD-PCBA scaffold/covariate split.
- Mirror snapshot: `29cf40c24604cefaf95f9bd8eb055608ad09da86`.
- Archive SHA-256: `fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234`.
- Candidate assays: 128.
- Passed five-positive/five-negative and scaffold-group feasibility screen: 121/128.
- Fixed task-identity allocation: 60 meta-training, 30 development, 31 reserved confirmatory assay identities.
- OOD-validation scaffold groups were separated into 4,898 discovery and 4,898 validation groups.
- Each development task used five positive and five negative support examples from ten distinct training scaffold groups.
- The encoder used 50,000 training graphs, 5 epochs, batch size 128, hidden width 64, and seeds 2026, 2027, 2028 on CPU.
- The task readout was freshly fitted L2 logistic regression using the ten support examples. Its regularization was chosen on discovery data only.

The official OOD-test partition was not used for candidate selection, adaptation, validation, or scoring. The metadata preflight inspected the official test scaffold identifiers for integrity and checked task-dimension consistency; the development script did not inspect OOD-test label values or generate OOD-test predictions. The reserved confirmatory outcomes therefore remain unopened.

## 3. Models

| Arm | Encoder | Parameters |
|---|---|---:|
| Plain baseline | Two-layer bond-aware GINE | 38,652 |
| RID relational | Same GINE backbone with eight fixed latent-pair relations and pairwise relation-interaction features | 40,812 |

The RID arm has 2,160 additional parameters (5.59% more). The arms share the graph backbone, training data, seed, optimizer family, epoch count, support examples, and evaluation partitions, but they are not exactly parameter-count matched. This must be considered in interpretation and later efficiency/attribution work.

## 4. Primary endpoint and decision direction

For each development assay task, positive- and negative-class query log losses were each weighted by one half; scaffold groups were equally weighted within each class. The primary summary is the equal-task mean across the 30 development assay tasks.

Define
`d = query-loss(RID relational GINE) - query-loss(plain GINE)`.

- Negative `d`: RID has lower (better) query loss.
- Positive `d`: RID has higher (worse) query loss.

The primary endpoint was kept unchanged when the discovery-only regularization grid was expanded.

## 5. Development results

### 5.1 Original-grid corrected pilot

The original discovery grid was `C ∈ {0.01, 0.1, 1, 10}`. RID selected its minimum `C=0.01` in all three seeds, indicating a boundary-selection problem for the wider relational head.

The first corrected class-balanced pilot gave:
- Mean RID-minus-plain task difference: **+0.0111689**.
- Crossed task/scaffold/class bootstrap 95% interval: **[+0.0020619, +0.0232022]**.
- One-sided 95% upper bound: **+0.0207416**.

This result was unfavorable to the current RID configuration. It was retained rather than overwritten.

### 5.2 Expanded-grid follow-up

A narrowly justified, discovery-only regularization search was run with:
`C ∈ {10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1}`.

The task split, support/query design, primary endpoint, architecture, training budget, seeds, and validation procedure were not changed.

**Expanded-grid primary result:**

| Quantity | Result |
|---|---:|
| Development assay tasks | 30 |
| Mean RID-minus-plain class-balanced query log loss | **+0.00268984** |
| SD across task-level paired means | 0.01546378 |
| Crossed task/scaffold/class bootstrap 95% interval | **[-0.00346884, +0.01172271]** |
| One-sided 95% upper bound | **+0.00954500** |
| Task clusters | 30 |
| Scaffold clusters | 4,749 |
| Observed task/scaffold/class cells | 92,699 |
| Bootstrap resamples | 2,000 |
| Tasks favoring RID | 12/30 |
| Tasks favoring plain GINE | 18/30 |

The mean remains on the side where RID has higher/worse primary query loss. The interval crosses zero and its upper bound is positive. This is not evidence of a RID improvement.

Per-seed paired means (positive means RID worse):
- Seed 2026: **+0.00119081** (13 tasks favor RID, 17 favor plain).
- Seed 2027: **+0.00764688** (13 tasks favor RID, 17 favor plain).
- Seed 2028: **−0.00076817** (19 tasks favor RID, 11 favor plain).

The discovery-selected regularization values were:
- Plain GINE: `C=0.1` in all three seeds.
- RID relational GINE: `C=0.01`, `0.001`, and `0.01` for seeds 2026, 2027, and 2028 respectively.

Averaged across the three seed runs:
| Metric | Plain GINE | RID relational GINE | RID minus plain |
|---|---:|---:|---:|
| Primary class-balanced log loss | 0.678287 | 0.680977 | **+0.002690** |
| Secondary natural-prevalence log loss | 0.659213 | 0.640982 | -0.018231 |
| Secondary average precision | 0.039571 | 0.038753 | -0.000818 |

The secondary metrics are mixed: natural-prevalence loss favors RID, while average precision slightly favors plain GINE. They do not replace or override the predeclared primary endpoint.

### 5.3 Inference limitations

The crossed task/scaffold/class percentile bootstrap is an exploratory development interval. Its validity depends on assumptions about crossed task and scaffold sampling clusters. The task count is 30, and the interval method's coverage has not been independently validated by a study-specific simulation calibrated to the observed missingness and dependence structure. It is not a time-uniform confidence sequence.

No practical superiority margin and final confirmatory power calculation were frozen for a confirmatory study. Therefore these development results must not be presented as a formal confirmatory hypothesis test. They are sufficient to trigger the study's development-only stop rule, not to establish that RID is worse in every possible task population.

## 6. Stop-rule application

The study plan explicitly required the following action if the expanded-grid development result remained unfavorable or inconclusive: close the current design as **NOT DEMONSTRATED** and do not access the confirmatory OOD test merely to search for a favorable result.

That condition is met:
- the expanded-grid primary mean is positive (RID worse);
- the 95% development interval crosses zero;
- the one-sided upper bound is positive;
- only 12 of 30 task-level means favor RID;
- no frozen practical-margin confirmatory analysis is justified by these development results.

**Decision:** stop this S1 design here. Do not run the 31 reserved assay identities on the official OOD-test partition. Do not continue tuning against the same 30 development tasks and then treat the result as confirmatory.

## 7. Reproducibility record

Expanded-grid development workflow: [48072698965](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48072698965).  
Artifact: [rid-s1-goodpcba-development-48072698965.zip](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48072698965/artifacts/16172508456).  
Artifact SHA-256: `848297d3b477ec8d3eb1b43c9651f70ebeb55b693873406a7b357aa12be779ac`.

The pilot ran on commit `7ce63d982a8d04ff2668f72f3cfbc426a4a53d596621777a22f7285fe9f06913`. The S1 runner source blob is unchanged on the later PR head `a5ddaed6cf6b92afee0bf966b92ac4d6211f6b06387cda600f778160e9659125`.

On that later PR head, the following GitHub checks completed successfully: Python 3.10/3.11/3.12/3.13 core tests, benchmark and automated tests, PyTorch backend, GOOD-PCBA adapter, GOOD-PCBA smoke, optional GNN smoke, OGB MolHIV, and package build. These checks validate software execution and packaging; they do not change the unfavorable/inconclusive scientific result.

## 8. Attempt 1 decision and S1 continuation

**GOOD-PCBA attempt 1: CLOSED — NOT DEMONSTRATED on development data.**  
**Overall S1 milestone: ACTIVE — not passed, not retired.**  
**S2–S6: BLOCKED until S1 passes.**

This attempt establishes that the tested fixed-relation GINE configuration did not demonstrate the intended advantage on the current development partition. It does not establish that S1 is impossible or that RID cannot demonstrate future-task improvement through another scientifically justified design.

The reserved confirmatory assay identities and official OOD-test outcomes remain unopened. A redesigned candidate may be developed without inspecting those outcomes. Before any confirmation, freeze a new protocol version, candidate family, baseline, practical margin, task population, adaptation and compute budget, inference method, source revision, and protocol digest. Do not use the reserved confirmatory outcomes to tune the redesign.

### Required next S1 work

1. Diagnose whether the eight fixed latent-pair relations encode a justified inductive bias or are arbitrary channel pairings.
2. Add a parameter-matched conventional control; the current RID arm has 40,812 parameters versus 38,652 for plain GINE.
3. Develop a principled relation-construction or selection mechanism using permitted training/discovery information only.
4. Define no-relation, first-order-only, and full-interaction ablations for diagnostic attribution.
5. Calibrate task/scaffold/class inference by simulation under the observed missingness and dependence structure.
6. Check whether the reserved confirmatory task population is adequately powered; if not, define a label-blind route to additional independent tasks before accessing their outcomes.
7. Freeze the revised protocol and exact code revision before the confirmatory run.

This result is preserved as a negative/inconclusive first attempt. S1 remains the only active milestone; do not start S2.
