# S1 — Future-task few-shot learning: progress and evidence log

**Status:** ACTIVE — feasibility passed; development pilot in progress.  
**Last updated:** 2026-12-08  
**Branch:** `research/s1-task-feasibility-audit`  
**Tracking issue:** [#97](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues/97)  
**Implementation PR:** [#99](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/99)

## 1. Claim under test

Does a GINE encoder augmented with the predeclared RID latent-relation feature map produce lower query log loss on previously unseen GOOD-PCBA assay tasks after a five-positive/five-negative support update than a plain GINE encoder trained under the same task/data/seed budget?

This is a specific algorithm comparison. It is not a comparison of RID against TensorFlow or PyTorch as general-purpose frameworks.

## 2. Dataset and feasibility gate

Pinned GOOD mirror snapshot:
- Snapshot: `29cf40c24604cefaf95f9bd8eb055608ad09da86`
- Archive: `GOODPCBA.zip`
- Archive SHA-256: `fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234`
- Selected domain: scaffold / covariate shift.
- Assay count: 128.

The strengthened feasibility screen requires:
- five positive and five negative training examples for each candidate task;
- ten distinct training scaffold groups across the ten support molecules (no scaffold reused across the positive and negative support classes);
- at least two distinct positive and two distinct negative scaffold groups in discovery;
- at least two distinct positive and two distinct negative scaffold groups in validation.

**Result:** 121 / 128 assay columns passed the screen. The fixed seeded task-identity allocation is:

| Role | Count |
|---|---:|
| Meta-training assays | 60 |
| Development assays | 30 |
| Confirmatory assays | 31 |

This screen uses train, discovery, and validation task labels only. The official OOD-test label tensor's shape is checked for task-dimension consistency, but its label values are not summarized or used for feasibility, task allocation, model selection, or metric calculation. The preflight inspects the official test scaffold IDs for split-integrity auditing.

Evidence:
- [GOOD-PCBA preflight and smoke workflow, run 48068081099](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48068081099)
- Artifact: [rid-goodpcba-smoke.zip](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48068081099/artifacts/16171171482)

The feasibility pass is not a power analysis and is not evidence of learning improvement.

## 3. Development learner

Implemented in `src/rid/benchmarks/s1_goodpcba_fewshot.py`.

### Encoder arms
1. **Plain baseline:** two-layer bond-aware GINE.
2. **RID relational arm:** same GINE backbone with a fixed sparse `RIDStructure` over 64 latent channels: eight predeclared latent-pair relations and their pairwise relation-interaction features.

Both encoders are trained only on the 60 meta-training assay columns. For each development assay, a new L2 logistic readout is fitted using only its support set of five positive and five negative examples. Both arms receive the same support graphs for each seed.

### Data separation
- Encoder training: sampled 50,000 graphs from the official training partition.
- Support: task-specific samples from the training partition, selected from ten distinct scaffold groups.
- Discovery queries: one scaffold-disjoint half of the official OOD-validation groups.
- Validation queries: the other scaffold-disjoint half.
- The official OOD-test query split is not accessed by the development script.

### Selection and endpoints
- Logistic regularization grid: $C\in\{0.01,0.1,1,10\}$.
- $C$ is selected separately for each model arm using discovery query risk only.
- Primary endpoint: equal-task mean of class-balanced query loss. Within each task, positive and negative class losses each receive weight $1/2$; within each class, scaffold-group means receive equal weight.
- Secondary endpoints: natural-prevalence binary log loss with equal scaffold weighting, and per-task average precision.
- Paired difference: RID relational GINE minus plain GINE; negative values favor RID.
- Crossed task/scaffold uncertainty: a two-way pigeonhole bootstrap resamples assay-task clusters and scaffold clusters; class-specific cells preserve the class-balanced estimand. Its assumptions and sensitivity still require study-specific validation.

### Pilot compute
- Seeds: 2026, 2027, 2028.
- Five encoder epochs.
- Batch size 128.
- Hidden width 64.
- CPU execution.
- The selected 50,000 training graph subset and both model arms are identical across matched seed comparisons.

This is a development pilot, not the confirmatory experiment.

## 4. Pipeline smoke result (not an S1 model comparison)

The separate one-epoch GOOD-PCBA adapter smoke completed successfully:
- 256 training graphs;
- 128 discovery graphs;
- 128 validation graphs;
- seed 2026;
- training loss: 0.642098;
- discovery macro average precision: 0.112659 (60 evaluable tasks);
- validation macro average precision: 0.106733 (46 evaluable tasks).

This demonstrates data loading, categorical/bond-aware GINE forward/backward execution, and masked metric computation only. It does not use the S1 few-shot task adaptation protocol and is not evidence of a RID advantage.



## 5. First development diagnostic (not the declared primary endpoint)

Workflow [48068067034](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48068067034) completed the initial three-seed learner pilot. It used natural-prevalence log loss with equal scaffold weighting, although the written S1 protocol specified class-balanced query loss. This mismatch was found before any confirmatory test outcomes were accessed.

For that diagnostic endpoint only:
- Plain GINE mean validation loss across seeds: 0.65921.
- RID relational GINE mean validation loss across seeds: 0.69047.
- Paired RID-minus-plain difference: +0.03126 (positive means RID worse).
- Seed-specific paired means: seed 2026 = -0.04620; seed 2027 = +0.13567; seed 2028 = +0.00431.
- Across the 30 development tasks after averaging seeds, 10 favored RID and 20 favored plain GINE.

This is a negative and highly seed-variable diagnostic, not a confirmatory result and not the declared primary endpoint. The metric mismatch means these values must not be used to set the final practical margin or power plan. They are retained as an exploratory failure/instability record.

## 6. Corrected class-balanced development pilot

The S1 learner and inference were corrected to match the declared primary endpoint:
- discovery tuning now selects $C$ using class-balanced query log loss;
- validation reports class-balanced log loss as primary and natural-prevalence loss as secondary;
- paired cell outputs retain task, scaffold, and class identifiers;
- the development bootstrap resamples task and scaffold clusters while preserving equal positive/negative class weighting.

The corrected three-seed workflow is [48070093055](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48070093055). It is development-only and does not open the official OOD-test query split. Its results will replace neither the prior diagnostic nor the frozen confirmatory test.

## 7. CI status

On the latest code revision used for the current development pilot:
- Python core tests 3.10, 3.11, 3.12, and 3.13: passed.
- Main benchmark/test workflow: passed.
- Package build and test suite: passed.
- PyTorch backend tests: passed.
- GOOD-PCBA adapter tests: passed.
- OGB MolHIV and optional GNN smoke workflows: passed.
- GOOD-PCBA smoke workflow: passed.
- S1 development-only learner run: in progress at the time of this entry.

The smoke and package workflows do not substitute for the S1 experiment.

## 8. What remains before S1 can pass

1. Complete the corrected class-balanced three-seed development pilot and publish per-task/per-scaffold paired results.
2. Examine development-only effect size, seed sensitivity, task heterogeneity, and the crossed bootstrap.
3. Validate the crossed task/scaffold bootstrap's coverage under development-only simulations matching the observed group missingness and task dependence.
4. Freeze a practical margin and sample-size/power plan using development data only.
5. Complete and freeze the study-specific preregistration against an exact source revision.
6. Build and audit a separate confirmatory runner that only opens official OOD-test labels after the freeze.
7. Run the confirmatory comparison on the 31 frozen assay identities and untouched OOD-test scaffold groups.
8. Publish raw predictions or sufficient per-task/per-scaffold loss aggregates, code, configs, seeds, hashes, and statistical analysis.
9. Obtain independent reproduction/review.

**S1 is not passed.** A negative or inconclusive confirmatory result must be reported and is not to be fixed by changing the endpoint or margin after seeing the test data. S2 remains blocked.
