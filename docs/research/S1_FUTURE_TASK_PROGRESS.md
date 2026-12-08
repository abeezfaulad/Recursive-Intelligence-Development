# S1 — Future-task few-shot learning: progress and evidence log

**Status:** ACTIVE — GOOD-PCBA attempt 1 closed as NOT DEMONSTRATED on development data; redesign/retest required.  
**Last updated:** 2026-12-09  
**Branch:** `research/s1-mechanism-redesign`  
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


## 7. Corrected class-balanced development pilot — first completed run

Workflow [48070746767](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48070746767) completed successfully with three seeds, five epochs, 50,000 training graphs, and the declared class-balanced endpoint. Artifact:
[development evidence ZIP](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48070746767/artifacts/16173506342).

Results (RID relational GINE minus plain GINE; **positive means RID has higher/worse query loss**):
- Equal-task mean paired difference: **+0.0111689**.
- Standard deviation across the 30 task-level paired means: **0.0200049**.
- Crossed task/scaffold/class percentile bootstrap 95% interval: **[+0.0020619, +0.0232022]**.
- Crossed bootstrap one-sided 95% upper bound: **+0.0207416**.
- Task-only paired t interval as a sensitivity check: **[+0.0036990, +0.0186388]**.
- Task-only bootstrap 95% interval: **[+0.0044307, +0.0184317]**.
- 12 of 30 task averages favored RID; 18 favored plain GINE.
- Seed 2026 paired mean: **+0.0011908** (13 tasks favor RID, 17 favor baseline).
- Seed 2027 paired mean: **+0.0330841** (8 favor RID, 22 favor baseline).
- Seed 2028 paired mean: **−0.0007682** (19 favor RID, 11 favor baseline).

The first corrected class-balanced development run therefore does **not** support the intended benefit. Both the crossed bootstrap and a task-only sensitivity interval put the average effect on the unfavorable side. These are development-only intervals, not confirmatory inference; task independence and crossed cluster assumptions still require study-specific simulation/justification.

### Discovery regularization boundary finding

For all three seeds, the relational RID readout selected the smallest value in the original (C\in\{0.01,0.1,1,10\}) grid, namely (C=0.01), while plain GINE selected (C=0.1). The discovery loss continued to prefer the lower boundary for RID. This is evidence that the initial grid did not search sufficiently strong regularization for the wider relational feature head. It is legitimate to expand the discovery-only grid before protocol freeze; it is not legitimate to change the primary endpoint or use confirmatory results.

A follow-up development-only run expands the grid to
(C\in\{10^{-5},10^{-4},10^{-3},10^{-2},10^{-1},1\}).
The previous results remain preserved as the original-grid run and are not overwritten. The expanded-grid run was completed and is reported in Section 10 and the [final S1 development report](S1_GOODPCBA_ATTEMPT_1_RESULT_2026-12-08.md).

This run's primary metric and task split are retained; only the discovery-tuned regularization search grid changes. The final study-specific protocol is not frozen yet, and the confirmatory OOD-test labels remain sealed.


## 8. CI status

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

## 9. S1 milestone status after GOOD-PCBA attempt 1

The expanded-grid development result remained unfavorable/inconclusive on the declared primary endpoint. The current fixed-relation GINE **study attempt 1** is closed as **NOT DEMONSTRATED on development data** under its development-only stop rule.

**This does not complete or retire S1. The overall S1 milestone remains ACTIVE — redesign/retest required.** One unsuccessful configuration or one development experiment does not establish that the future-task advantage is impossible to demonstrate.

The official OOD-test label values and outcomes were not accessed, and no confirmatory OOD-test predictions were generated. Keep the 31 reserved assay identities and official test outcomes sealed. Do not tune against them. Do not continue tuning the same candidate against the current development tasks and present the resulting estimate as confirmatory.

Next S1 work:
1. Diagnose whether the eight fixed latent-pair edges encode a justified transfer inductive bias or are arbitrary channel pairings.
2. Add a parameter-matched conventional control; the current RID arm has 40,812 parameters versus 38,652 for plain GINE (about 5.59% more).
3. Design a principled relation-construction/selection mechanism using permitted meta-training and discovery information only.
4. Predeclare no-relation, first-order-only, and full-interaction ablations.
5. Calibrate task/scaffold/class inference coverage by simulation under the observed missingness and dependence structure.
6. Reassess power and feasibility for the 31 reserved confirmatory task identities. If additional independent tasks are required, select them by a documented label-blind feasibility rule.
7. Freeze the redesigned candidate, baseline, practical margin, task population, support/compute budgets, analysis, exact source revision, and protocol digest before any confirmatory outcomes are accessed.

See the [S1 GOOD-PCBA attempt 1 report](S1_GOODPCBA_ATTEMPT_1_RESULT_2026-12-08.md) for the full results, confidence interval, per-seed summaries, artifact checksum, and limitations. S2–S6 remain blocked until S1 passes.

## 10. GOOD-PCBA attempt 1 — expanded-grid development result

Workflow [48072698965](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48072698965) completed the discovery-only grid expansion to
`C ∈ {10^{-5},10^{-4},10^{-3},10^{-2},10^{-1},1}`.
The run kept the original task split, support/query construction, primary metric, encoder settings, and three seeds unchanged.

RID relational GINE minus plain GINE; **positive means RID worse**:
- Equal-task mean paired difference: **+0.00268984**.
- Task-level SD: **0.01546378**.
- Crossed task/scaffold/class bootstrap 95% interval: **[-0.00346884, +0.01172271]**.
- One-sided 95% upper bound: **+0.00954500**.
- 12/30 tasks favored RID; 18/30 favored plain GINE.
- Seed-specific means: 2026 **+0.00119081**; 2027 **+0.00764688**; 2028 **−0.00076817**.
- Plain GINE selected C=0.1 in all three seeds; RID selected C=0.01, 0.001, and 0.01.

Secondary metrics were mixed: natural-prevalence log loss favored RID, while average precision slightly favored plain GINE. The primary class-balanced endpoint remained slightly worse for RID and its development interval crossed zero.

Artifact: [expanded-grid development evidence ZIP](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48072698965/artifacts/16172508456). SHA-256: `848297d3b477ec8d3eb1b43c9651f70ebeb55b693873406a7b357aa12be779ac`.

The development bootstrap remains exploratory because its crossed-cluster assumptions have not been independently calibrated for this task/missingness structure. No practical margin or confirmatory power plan was frozen. These data do not support opening the OOD confirmatory test.

## 11. Software validation is separate from scientific success

On the later PR head `a5ddaed6cf6b92afee0bf966b92ac4d6211f6b06387cda600f778160e9659125`, all 11 reported GitHub checks completed successfully:
- Core tests on Python 3.10, 3.11, 3.12, and 3.13.
- Benchmark and automated test workflow.
- PyTorch backend.
- GOOD-PCBA adapter.
- GOOD-PCBA CPU smoke.
- Optional GNN smoke.
- OGB MolHIV.
- Package build.

The S1 development script's source blob was identical on the pilot commit `7ce63d982a8d04ff2668f72f3cfbc426a4a53d596621777a22f7285fe9f06913` and later PR head. Passing CI validates code paths and packaging; it does not convert this negative/inconclusive pilot into evidence of RID superiority.

### Overall milestone decision

**S1 remains ACTIVE and incomplete.** GOOD-PCBA attempt 1 is closed as NOT DEMONSTRATED on development data. It closes the first study attempt only, not the milestone. Continue S1 through scientifically justified redesign and a new frozen evaluation while the official OOD-test outcomes remain untouched. S2–S6 remain blocked.


## 11. Learned-relation five-arm development pilot — completed 2026-12-08

The five-arm development pilot completed successfully in [workflow 48108611967](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48108611967); its [evidence artifact](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48108611967/artifacts/16191024100) was uploaded. The run used the pinned GOOD-PCBA snapshot, 60 meta-training tasks, 30 development tasks, 31 reserved confirmatory task identities, three seeds (2026–2028), 50,000 training graphs, five epochs, batch size 128, hidden width 64, and CPU execution.

Five arms were included: plain GINE; parameter/head-width-matched non-relational quadratic control; fixed-relation RID; learned eight-channel RID relation dictionary; and learned-RID matched rank-4 adapter control. The learned relation projection and rank-4 adapter each add 512 parameters at width 64 and expose 36 appended features. This is parameter-count/head-width matching only, not FLOP, runtime, optimization-geometry, or inductive-bias matching.

The run's terminal summary headline was initially misattributed. Code inspection showed its top-level aggregate is fixed-relation RID minus the earlier non-relational quadratic control, not learned RID minus its matched adapter control. The reported aggregate is:
- Mean paired class-balanced query-loss difference: **+0.0000314012** (positive means RID worse).
- SD across 30 task-level paired differences: **0.01197963**.
- 95% two-sided development crossed/pigeonhole bootstrap interval: **[−0.00544046, +0.00876492]**.
- One-sided 95% upper bound: **+0.00684597**.
- 4,749 scaffold clusters; 92,699 observed task/scaffold/class cells; 2,000 bootstrap resamples.

This fixed-RID contrast is effectively zero with uncertainty spanning both benefit and harm. It is **inconclusive development evidence** and does not demonstrate an improvement. The learned-RID versus matched-adapter paired cells exist in per-seed results, but the original run did not pool them into a separate estimate or interval. A runner correction now explicitly aggregates that learned contrast, computes its own crossed bootstrap, and exports its paired cell CSV; the corrected runner must be rerun before the learned-mechanism result can be interpreted. It is not evidence of equivalence or impossibility. The interval is development-only; task/scaffold sampling assumptions and the small task-cluster count still require calibration and sensitivity analysis. The run log states that the official OOD-test file was not opened by the learner script and its label values were not used for feasibility, selection, or metrics. No confirmatory outcome was generated.

Detailed result and next-work requirements: [S1_LEARNED_RELATION_PILOT_RESULT_2026-12-08.md](S1_LEARNED_RELATION_PILOT_RESULT_2026-12-08.md).

**Updated decision:** S1 remains **ACTIVE — NOT PASSED**. Do not open the 31 reserved task identities until the analysis is frozen. Next work is artifact-level arm-by-arm analysis, relation-shuffle and first-order/interaction ablations, compute profiling, simulation calibration of the uncertainty procedure, practical-margin and power/assurance specification, then a frozen confirmatory protocol. S2–S6 remain blocked.


## 12. Corrected learned-RID estimate, feasibility screen, and ablations — 2026-12-08

The corrected seven-arm source is now in PR #100. The five-arm pilot's learned-RID versus matched-adapter comparison is separately aggregated and audited in [S1_LEARNED_RID_PILOT_RESULT_2026-12-08.md](S1_LEARNED_RID_PILOT_RESULT_2026-12-08.md): mean +0.0040446 (positive favors the adapter), crossed task/scaffold/class 95% development interval [−0.0006524, +0.0092075], one-sided upper bound +0.0081771. This is inconclusive and slightly unfavorable to learned RID; it is not an equivalence or impossibility result.

A preliminary independent-task feasibility screen is recorded in [S1_CONFIRMATORY_FEASIBILITY_SCREEN_2026-12-08.md](S1_CONFIRMATORY_FEASIBILITY_SCREEN_2026-12-08.md). It suggests 31 tasks may detect a large effect but may be underpowered for a modest effect near a hypothetical −0.010 boundary. The margin is illustrative, the calculation is not a power certificate, and crossed scaffold dependence has not been calibrated.

The GINE model now supports two additional development-only learned-relation ablations:
- first-order learned relation channels without pairwise relation products;
- pairwise learned relation products without appending first-order channels.

Their shape/forward tests were added. The updated S1 development workflow [48130431292](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48130431292) is running on the seven-arm implementation. It remains development-only; no reserved confirmatory task identities are opened.

### Current gate

**S1 remains ACTIVE — NOT PASSED.** The next decision depends on the completed ablation results, task/scaffold inference calibration, frozen practical margins, and dependence-aware assurance. The 31 reserved confirmatory identities remain sealed.

### Parallel exploratory work clarification

The earlier sequential statement that S2-S6 were blocked is superseded for exploratory engineering: the project owner explicitly authorized S2-S6 exploratory pilots in parallel. This does not relax S1's confirmatory firewall or permit S2-S6 synthetic results to be presented as confirmatory evidence. S1 and S2 maintain separate evidence gates.


## 12. Frozen confirmatory protocol and active execution — 2026-12-09

The confirmatory protocol is frozen in [S1_CONFIRMATORY_PROTOCOL_v1.json](S1_CONFIRMATORY_PROTOCOL_v1.json). The primary comparison is learned RID relational GINE minus the parameter-count-matched adapter control on equal-task class-balanced OOD query log loss. The investigator-selected practical superiority margin is −0.01; the one-sided 95% upper bound must be below this margin, all 31 preassigned assay tasks must be evaluable, the CR1 calibration gate must pass, and the bootstrap sensitivity result must not conflict.

### Inference calibration

Workflow [#48135810230](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48135810230), artifact #16201846767, completed 500 simulations per MCAR condition with 30 task clusters and 100 scaffold clusters. Empirical 95% interval coverage was 95.0%, 95.4%, 96.2%, and 95.2% at 10%, 30%, 50%, and 70% missingness. No variance clipping occurred. This calibration does not cover MNAR missingness or arbitrary dependence.

### Seven-arm development result

Workflow [#48130431292](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48130431292), artifact #16200942412, completed successfully with all seven arms. Learned RID minus matched adapter mean was **+0.0037249**; crossed task/scaffold/class bootstrap 95% interval **[−0.0007561, +0.0086825]**, one-sided upper **+0.0077469**. Positive means learned RID is worse. The point estimate is unfavorable and does not support superiority.

The preliminary ablation means were first-order-only 0.67864, full learned RID 0.68637, interaction-only 0.68583, and matched adapter 0.68265. These are descriptive; task-level intervals ignore scaffold dependence. The newer run [#48134678495](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48134678495) adds paired task/scaffold/class ablation contrasts and CR1 sensitivity intervals and is still running.

### Confirmatory execution

Frozen confirmatory workflow [#48136787515](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48136787515) passed pinned archive verification, metadata-only preflight, and the 500-replicate inference calibration. Its confirmatory experiment step is currently running. It trains the four frozen arms, selects logistic C on the 30 development tasks only, and then evaluates the 31 preassigned confirmatory assays on the official OOD test split. The final artifact has not yet been uploaded or audited.

**Current decision:** S1 remains ACTIVE — NOT PASSED. The completed seven-arm development result is unfavorable; only the frozen confirmatory result can decide this narrow GOOD-PCBA claim. If the margin is not met, close S1 v1 as NOT DEMONSTRATED and do not retune on confirmatory outcomes.
