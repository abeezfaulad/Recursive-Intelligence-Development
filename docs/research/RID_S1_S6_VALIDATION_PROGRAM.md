# RID S1-S6 scientific validation programme

**Status snapshot:** 2026-12-08 (S1 active; S2-S6 synthetic exploratory pilot suite completed)
**Current gate:** S1 remains ACTIVE — NOT PASSED. The corrected five-arm development workflow #48114610724 completed successfully and uploaded its artifact. Its learned-RID-versus-matched-adapter contrast is now separately aggregated by the runner, but the artifact still requires a full evidence audit before any numerical interpretation is treated as reviewed. The reserved 31 confirmatory task identities remain unopened.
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
**Development arms:** plain GINE; original fixed-relation RID; earlier parameter-matched quadratic control; learned 8-channel relation dictionary; learned-RID-matched rank-4 adapter control. At hidden width 64 the learned relation projection and low-rank adapter each add 512 parameters and both heads receive 36 extra features. This matches parameter count and head width only, not FLOPs, runtime, inductive bias, or optimization geometry.
**Current status:** corrected development workflow #48114610724 completed successfully. The uploaded artifact includes the corrected separate learned-RID-versus-adapter aggregation. Full artifact-level review is pending. No confirmatory identities have been opened.
**Next steps:** audit raw paired task/scaffold/class CSV and JSON; add shuffled-relation and first-order-only ablations; profile FLOPs, wall time, and peak memory; calibrate crossed task/scaffold inference under actual task sizes, class balance, missingness, and selection; set a practical margin and confirmatory power; freeze protocol; then run reserved confirmatory evaluation.
**Pass:** confirmatory upper confidence bound for the primary difference is below the preregistered negative practical margin, with no material reliability regression.
**Fail:** confirmatory lower confidence bound is above zero (RID is worse) or a prespecified harm criterion is crossed.
**Inconclusive:** all other valid confirmatory outcomes. A software/workflow failure does not enter this decision.

## S2 — Knowledge retention under sequential learning
**Question:** does RID reduce old-task performance degradation while learning a sequence of new tasks, at matched new-task learning quality and compute?
**Primary estimand:** paired difference in cumulative old-task risk increase from a fixed pre-sequence reference to the final model, evaluated on a fixed held-out old-task episode bank. Also report the full forgetting curve after each update.
**Comparators:** no-reorganization; ordinary fine-tuning; replay/rehearsal with matched memory; regularization baseline; RID; and a no-op policy.
**Protocol:** define the task stream before training; separate support, adaptation, and evaluation episodes; keep old-task reference episodes disjoint from update data; match capacity, replay storage, update count, and compute. Report new-task acquisition as a guardrail so retention cannot be achieved by refusing to learn.
**Statistics:** pair candidate and parent on identical old-task episodes. For a cumulative ledger, estimate consecutive increments J_old(S_t)-J_old(S_{t-1}) with simultaneous upper bounds. If comparing only to the initial state, gate on the direct cumulative difference; do not sum initial-reference differences.
**Pass:** retention damage is below the predeclared margin and new-task acquisition is non-inferior. **Execution state:** SYNTHETIC EXPLORATORY PILOT COMPLETED; real-task and confirmatory validation remain gated.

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