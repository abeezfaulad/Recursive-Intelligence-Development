# RID S1-S6 scientific validation programme

**Status snapshot:** 2026-12-08 (S1 active; S2-S6 synthetic exploratory suite and S2 retention-focused extensions completed)
**Current gate:** S1 remains ACTIVE — NOT PASSED. The corrected five-arm development workflow #48114610724 was artifact-audited: learned RID minus matched adapter mean +0.0040446, 95% crossed task/scaffold/class development interval [−0.0006524, +0.0092075]. This is inconclusive and slightly unfavorable to learned RID. A seven-arm run adding first-order-only and interaction-only ablations is running as #48130431292. The reserved 31 confirmatory task identities remain unopened.
**S2-S6 status:** the project owner explicitly authorized exploratory outcome pilots on 2026-12-08. A synthetic suite ran on branch `research/s2-s6-exploratory-kickoff`; its results are documented in [S2-S6 exploratory results](S2_S6_EXPLORATORY_RESULTS_2026-12-08.md). These pilots are not real-world validation or confirmatory milestone passes. S1 remains ACTIVE — NOT PASSED; its 31 reserved confirmatory task identities remain unopened. S2-S6 confirmatory studies still require frozen protocols and data-specific release.
**Latest S1 workflow:** [run #48114610724](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48114610724); uploaded evidence artifact [#16194720008](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48114610724).
**Scope:** this programme evaluates RID algorithms against matched learning-system controls. It does not compare RIDPy as a Python package against TensorFlow or PyTorch as general-purpose frameworks.

## Shared rules
1. Every milestone has one primary estimand, a fixed evaluation population, matched data/seed/compute budgets, and a preregistered practical-effect threshold.
2. Development data may select configurations. Confirmatory identities/outcomes remain unopened until code, data hashes, exclusions, stopping rules, and analysis are frozen.
3. A failed workflow is an engineering failure, not a negative scientific result. A completed experiment with an interval crossing the practical margin is inconclusive, not proof of equivalence.
4. Report paired task/episode estimates and cluster-aware uncertainty. Seeds are reproducibility factors, not independent experimental units.
5. Report all predeclared baselines, ablations, failures, missingness, abstention, false admission, and compute costs.
6. Synthetic studies validate code and statistical behavior; they do not replace real held-out task episodes.
7. If an assumption cannot be defended, narrow the claim rather than silently weakening the standard.
8. S2-S6 exploratory engineering and synthetic outcome pilots may proceed under the project owner's explicit authorization while S1 remains active. They must be labeled exploratory and must not be presented as real-world or confirmatory milestone evidence. Confirmatory evaluation requires a separate protocol and explicit release.

## S1 — Future-task few-shot adaptation
**Question:** after identical few-shot support data, does the RID relation learner reduce held-out query loss on unseen tasks compared with a strong parameter-matched conventional learner?
**Primary estimand:** equal-task mean paired difference in class-balanced query log loss, RID minus strongest predeclared control; negative favors RID. Within each task, classes receive equal weight and scaffold clusters are equally weighted within class.
**Current design:** GOOD-PCBA scaffold/covariate split; 60 meta-training, 30 development, 31 reserved confirmatory assay identities; five positive and five negative support examples from distinct scaffold groups; query sets are scaffold-disjoint. Official OOD test labels are not used for development or model selection.
**Development arms:** plain GINE; original fixed-relation RID; earlier parameter-matched quadratic control; learned 8-channel relation dictionary; learned-RID-matched rank-4 adapter control; learned first-order-only ablation; learned interaction-only ablation. At hidden width 64 the learned relation projection and low-rank adapter each add 512 parameters and both full heads receive 36 extra features. This matches parameter count and head width only, not FLOPs, runtime, inductive bias, or optimization geometry.
**Current status:** corrected development workflow #48114610724 completed and audited. Its learned-RID-versus-adapter result is inconclusive and unfavorable in point estimate. The seven-arm ablation workflow #48130431292 is in progress; core test and PyTorch backend checks passed. No confirmatory identities have been opened.
**Next steps:** audit the seven-arm ablation artifact; add shuffled-relation and relation-dictionary stability tests; profile FLOPs, wall time, and peak memory; calibrate crossed task/scaffold inference under actual task sizes, class balance, missingness, and selection; freeze a practical margin and dependence-aware assurance plan; freeze protocol; then decide whether the 31-task confirmatory design is adequate.
**Pass:** confirmatory upper confidence bound for the primary difference is below the preregistered negative practical margin, with no material reliability regression.
**Fail:** confirmatory lower confidence bound is above zero (RID is worse) or a prespecified harm criterion is crossed.
**Inconclusive:** all other valid confirmatory outcomes. A software/workflow failure does not enter this decision.

## S2 — Knowledge retention under sequential learning
**Question:** does RID reduce old-task performance degradation while learning a sequence of new tasks, at matched new-task learning quality and compute?
**Primary estimand:** paired difference in cumulative old-task risk increase from a fixed pre-sequence reference to the final model, evaluated on a fixed held-out old-task episode bank. Also report the full forgetting curve after each update.
**Comparators:** no-reorganization; ordinary fine-tuning; replay/rehearsal with matched memory; regularization baseline; RID; and a no-op policy.
**Protocol:** define the task stream before training; separate support, adaptation, and evaluation episodes; keep old-task reference episodes disjoint from update data; match capacity, replay storage, update count, and compute. Report new-task acquisition as a guardrail so retention cannot be achieved by refusing to learn.
**Statistics:** pair candidate and parent on identical old-task episodes. For a cumulative ledger, estimate consecutive increments J_old(S_t)-J_old(S_{t-1}) with simultaneous upper bounds. If comparing only to the initial state, gate on the direct cumulative difference; do not sum initial-reference differences.
**Pass:** retention damage is below the predeclared margin and new-task acquisition is non-inferior. **Execution state:** SYNTHETIC EXPLORATORY PILOTS COMPLETED; S2 NOT PASSED because no RID structural variant has demonstrated a reliable reduction in forgetting against a matched control. Real-task and confirmatory validation remain gated.

## S3 — Relational learning and FLIS attribution
**Question:** do learned relations and estimated interaction contributions identify useful structural interventions beyond ordinary feature selection or parameter count?
**Primary estimand:** held-out change in future-task query risk caused by a relation-targeted intervention, compared with matched random, shuffled-relation, and non-relational interventions. Report paired differences and calibration of predicted versus observed intervention effects.
**Required arms:** exact finite-set FLIS where feasible; first-order-only; second-order gradient/Hessian approximation; shuffled relation labels; random relation sets matched by size; non-relational attribution; no intervention. Keep relation discovery data separate from outcome evaluation data.
**Mathematical checks:** validate derivative-domain assumptions; independently bound the third derivative over the complete intervention cube before calling the Taylor remainder certified; account for derivative-estimation and numerical error separately. If a valid bound cannot be established, label the result heuristic and report empirical approximation error on an independent grid.
**Pass:** relation/FLIS interventions outperform matched controls on held-out future-task utility, attribution intervals achieve calibrated simulation coverage, and observed intervention ranking beats shuffled/random controls. **Execution state:** SYNTHETIC EXPLORATORY PILOT COMPLETED; real-task and confirmatory validation remain gated.

## S4 — Computational efficiency
**Question:** at matched predictive quality and task coverage, does RID reduce compute or memory, or buy utility at an acceptable overhead?
**Primary estimands:** wall-clock and accelerator/CPU energy where measurable to reach a fixed validation-quality target; secondary metrics are FLOPs, peak memory, training/inference latency, and scaling with graph size, relation count, and task count.
**Controls:** same hardware/software stack, batch sizes, precision, data order, stopping rule, warm-up, and repeated measurements. Include plain, strongest conventional, and RID arms. Report fixed-compute and fixed-quality comparisons; parameter count alone is not efficiency evidence.
**Pass:** preregistered compute or memory improvement at non-inferior quality, or a declared utility/compute Pareto improvement. **Execution state:** SYNTHETIC EXPLORATORY PILOT COMPLETED; real-task and confirmatory validation remain gated.

## S5 — Reliability and decision safety
**Question:** does RID preserve calibrated decisions and avoid harmful structural commits under distribution shift, missing data, noise, and in-scope perturbations?
**Primary estimands:** false-admission rate and net utility under a fixed policy threshold; secondary metrics are abstention/coverage, calibration error, worst-group risk, rollback success, and cumulative retention-budget violations.
**Stress conditions:** class imbalance; missing-at-random and not-at-random labels; corrupted features/edges; covariate and scaffold shift; task scarcity; heavy-tailed utility noise; out-of-domain tasks; process interruption and storage failures. Predefine severity and include clean controls.
**Pass:** false-admission and retention-budget violations stay below predeclared upper limits with valid uncertainty bounds, while coverage and utility remain above minimum thresholds. Abstaining on everything does not pass. **Execution state:** SYNTHETIC EXPLORATORY PILOT COMPLETED; real-task and confirmatory validation remain gated.

## S6 — Cross-family and cross-domain generalization
**Question:** does the mechanism transfer beyond the original molecular GINE/GOOD-PCBA setting?
**Primary estimand:** equal-domain mean paired improvement on unseen task families, with preregistered metric transformations. Report domain-specific effects and heterogeneity; do not hide a failed family inside a pooled mean.
**Required diversity:** at least one non-molecular graph family and one non-graph or sequence/tabular family if RID is claimed to be architecture-general. Independent datasets and task identities are required; alternate splits of one benchmark are not independent replication.
**Controls:** best domain-appropriate conventional learner; parameter- and compute-matched structural control; ablations; no-RID baseline. Freeze the shared mechanism before domain-specific adaptation and report all domain-specific changes.
**Pass:** positive preregistered pooled effect with no domain crossing the prespecified harm margin, plus independent replication. Otherwise narrow the claim to supported domains. **Execution state:** SYNTHETIC EXPLORATORY PILOT COMPLETED; real-task and confirmatory validation remain gated.

## Current execution ledger
| Milestone | Engineering assets | Scientific evidence | State |
|---|---|---|---|
| S1 | GOOD-PCBA five-arm few-shot pipeline; learned relation and matched adapter controls; corrected separate aggregation | Corrected development workflow completed and artifact uploaded; artifact-level evidence audit pending; confirmatory evaluation not run | ACTIVE — NOT PASSED |
| S2 | Retention ledger and episode infrastructure; sequential-stream protocol and reporting work package specified | No S2 outcome evidence from this kickoff | EXPLORATORY ENGINEERING |
| S3 | Exact/approximate FLIS and structural intervention utilities; calibration and attribution work package specified | No S3 held-out attribution/intervention evidence from this kickoff | EXPLORATORY ENGINEERING |
| S4 | Existing benchmark code; paired profiler and scaling work package specified | No matched hardware/compute study from this kickoff | EXPLORATORY ENGINEERING |
| S5 | Decision audit, abstention, persistence and rollback utilities; stress harness work package specified | No complete stress-test validation from this kickoff | EXPLORATORY ENGINEERING |
| S6 | Existing graph adapters; common cross-family episode API and domain work package specified | No independent cross-family replication from this kickoff | EXPLORATORY ENGINEERING |

**Decision rule:** this file is a validation plan and execution ledger, not evidence that S1-S6 have passed. Update each milestone only after the corresponding protocol, code revision, run artifacts, and analysis are reviewed.

## S2 result addendum — 2026-12-08

Three valid 30-seed synthetic S2 workflows now cover the FLIS-selected RID structural update, relation-weighted replay, and RID+EWC combinations:
- Structural update run [#48130995785](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48130995785): RID minus matched non-relational forgetting −0.00332, 95% CI [−0.04351, +0.03688]. Final old-task risk and new-task acquisition improve strongly under the planted interaction.
- Relation-replay run [#48131417254](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48131417254): forgetting −0.01965, 95% CI [−0.05904, +0.01975], still crosses zero.
- RID+EWC run [#48132000262](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48132000262): RID+EWC minus matched-control+EWC forgetting +0.00671, 95% CI [−0.01796, +0.03138]. EWC improves forgetting but harms acquisition; RID reduces the acquisition penalty, not the forgetting relative to its matched EWC control.

The complete synthetic S2 engineering suite is implemented and executed, but the scientific S2 milestone is **NOT PASSED**. It still requires online structural revisions, independent real continual-learning datasets, predeclared retention/acquisition margins, and compute/capacity-matched evaluation. Full audited report: [S2_RID_STRUCTURAL_PILOT_RESULT_2026-12-08.md](S2_RID_STRUCTURAL_PILOT_RESULT_2026-12-08.md).

## S1 current evidence addendum — 2026-12-08

The corrected learned-RID versus adapter contrast from workflow #48114610724 is now audited in [S1_LEARNED_RID_PILOT_RESULT_2026-12-08.md](S1_LEARNED_RID_PILOT_RESULT_2026-12-08.md). A preliminary 31-task feasibility sensitivity screen is in [S1_CONFIRMATORY_FEASIBILITY_SCREEN_2026-12-08.md](S1_CONFIRMATORY_FEASIBILITY_SCREEN_2026-12-08.md); it is explicitly not a power certificate. The seven-arm first-order/interaction ablation run #48130431292 remains development-only and is currently running. S1 remains ACTIVE — NOT PASSED; reserved confirmatory identities stay unopened.


## S2 corrected real-data pilot status — 2026-12-09

The final feature-count-matched handwritten-digits pilot completed in [workflow #48137151534](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48137151534), artifact #16201373480. RID minus matched control forgetting was −0.00120 (paired 95% t interval [−0.00620, +0.00381]); final old-domain risk was +0.05458 [+0.04653, +0.06264], and acquisition risk was +0.04914 [+0.04366, +0.05461]. This fails the frozen −0.02 forgetting margin and the +0.02 acquisition guardrail. The two earlier digits artifacts are invalidated for feature-control mismatches.

The second independent real-data pilot uses UCI HAR with the official subject-disjoint train/test partition. The dataset download and nested-archive extraction passed in workflow #48137151534; subject-incremental training is in progress. The frozen joint decision criteria are in [S2_REAL_DATA_DECISION_PROTOCOL_v1.json](S2_REAL_DATA_DECISION_PROTOCOL_v1.json). Both datasets must pass; the digits result cannot be rescued by the UCI result.


## S2 v1 decision — 2026-12-09

The full S2 pilot suite is now complete for the frozen v1 protocol. Workflow [#48137151534](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48137151534) passed both CI jobs and produced the corrected digits artifact #16201373480 and UCI HAR artifact #16202671756.

- Handwritten digits: RID-minus-matched-control forgetting −0.00120 [−0.00620, +0.00381], acquisition risk +0.04914 [+0.04366, +0.05461].
- UCI HAR: RID-minus-matched-control forgetting +0.01764 [+0.00450, +0.03078], acquisition risk −0.05887 [−0.06804, −0.04970], external-subject risk +0.01312 [−0.00504, +0.03129].

The frozen joint rule required forgetting's one-sided 95% upper bound below −0.02 on both datasets and acquisition harm below +0.02. Neither dataset met the retention rule; digits also failed acquisition non-inferiority. **S2 is CLOSED FOR THE V1 EVALUATION — NOT PASSED.** The evidence indicates an acquisition/retention tradeoff, not the claimed reliable retention improvement. Any redesigned S2 mechanism requires a new protocol and fresh evaluation; do not retune against these query outcomes.


## S1–S6 status correction and S4–S6 v2 kickoff — 2026-12-09

This addendum supersedes earlier statements in this file that the S1 v1 confirmatory identities remained unopened.

### S1 correction

The original S1 confirmatory workflow #48136787515 failed during result assembly with a nested protocol-schema mismatch. Before the exception, it had already loaded the official OOD confirmatory payload, encoded the preassigned 31 assay-label columns, and evaluated per-arm task predictions. The final summary was not produced. This is an execution failure, not a positive or negative scientific result; those 31 task identities are now consumed and must not be reused for confirmatory claims.

- Historical failure: https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48136787515
- Repair PR #104 validates model.primary_contrast during protocol loading and adds regression tests.
- Latest focused S1 run #48146785076: 6 passed. It does not access the consumed confirmatory payload.
- S1 remains NOT PASSED. A new confirmatory study needs a fresh independent source/task set and newly frozen protocol.

### S2 and S3

- S2 v1 is closed NOT PASSED under the frozen real-data protocol; see the S2 v1 decision addendum above. PR #105 adds only a conditional smoothness-based local retention bound for a future design. It does not alter the S2 v1 result or certify its assumptions.
- S3 synthetic attribution v2 passed for its declared synthetic generator in workflow #48140948234; it remains a synthetic mechanism result, not real-data validation.
- S3 real-data protocol v0.3 is a draft in PR #103. No test partitions have been opened.

### S4 — efficiency

A 20-seed fixed-development-quality synthetic pilot ran in workflow #48149773788, artifact #16209613654. Relational features met the development target in 20/20 seeds versus 17/20 for linear; relational-minus-linear selected training rows were −179.2 [−253.47, −104.93], and query MSE was −0.17211 [−0.18174, −0.16248]. However, fit-plus-development-prediction time and traced allocation increased. Follow-up interleaved-order runs #48150064355 and #48150283974 kept the data-dependent metrics unchanged; relational-minus-linear time differences were +8.39 microseconds [−1.95, +18.72] and +9.02 microseconds [−1.32, +19.36], both crossing zero, while traced allocation remained about +90.6 KB higher. Expanded run #48150283974 passed 45 regression tests. This corrects fixed-order timing instability but does not establish runtime advantage. S4 remains NOT PASSED: no real workload, fixed-compute Pareto result, FLOPs, energy, or end-to-end RID efficiency evidence exists.

### S5 — reliability

PR #106 adds a four-process SQLite writer stress test. The expanded focused workflow #48150283974 completed **45 tests successfully**, including the four-process concurrent-writer test, existing SQLite crash/rollback/corruption/backup tests, and milestone-harness regressions. All four process commits, version-history validation, checksum verification, and SQLite integrity check passed. This is one local SQLite stress configuration only. It does not establish multi-host reliability, duplicate-delivery/idempotency safety, decision-policy calibration, or security certification. S5 remains NOT PASSED.

### S6 — cross-family generalization

PR #106 adds a source-level v2 design and candidate source registry. Candidate families include MoleculeNet ESOL/FreeSolv, TU social-network graphs COLLAB/IMDB-BINARY, UCI Adult/Bank Marketing, and UEA BasicMotions/NATOPS. Candidate sources are not approved or frozen; per-dataset licenses, group identities, versions, hashes, and split assignments remain to be audited. UCI HAR is excluded as a fresh S6 confirmatory source because it was used in S2 v1. OGB MolHIV official test remains quarantined. No S6 data were downloaded or evaluated. S6 remains NOT PASSED.

### New review branches

- PR #103 — S3 real-data protocol draft.
- PR #104 — S1 fail-closed protocol schema repair.
- PR #105 — S2 conditional retention-bound design.
- PR #106 — S4 fixed-quality benchmark, S5 process-level reliability test, and S6 dataset-source audit.

All remain draft/unmerged. No S1–S3 protocol or historical result was rewritten, no consumed holdout was reused, and no release was published.
