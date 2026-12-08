# RID S1-S6 scientific validation programme

**Status snapshot:** 2026-12-08 (after learned-relation five-arm development pilot)
**Current gate:** S1 ACTIVE — the latest five-arm development pilot completed, but code review found its terminal aggregate reports fixed RID versus the quadratic control rather than pooling the learned-RID versus matched-adapter contrast. The runner is being corrected and must be rerun before that learned-mechanism contrast can be interpreted. S2-S6 remain design-ready only; all outcome-generating milestone claims remain BLOCKED until S1 passes or the user explicitly retires the gate.
**Latest S1 evidence:** [five-arm pilot audit](S1_LEARNED_RELATION_PILOT_RESULT_2026-12-08.md), [original run #48108611967](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48108611967), [corrected rerun #48114610724](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48114610724) (in progress).
**Scope:** this programme evaluates RID algorithms against matched learning-system controls. It does not compare RIDPy as a Python package against TensorFlow or PyTorch as general-purpose frameworks.

## Shared rules
1. Every milestone has one primary estimand, a fixed evaluation population, matched data/seed/compute budgets, and a preregistered practical-effect threshold.
2. Development data may select configurations. Confirmatory identities/outcomes remain unopened until code, data hashes, exclusions, stopping rules, and analysis are frozen.
3. A failed workflow is an engineering failure, not a negative scientific result. A completed experiment with an interval crossing the practical margin is inconclusive, not proof of equivalence.
4. Report paired task/episode estimates and cluster-aware uncertainty. Seeds are reproducibility factors, not independent experimental units.
5. Report all predeclared baselines, ablations, failures, missingness, abstention, false admission, and compute costs.
6. Synthetic studies validate code and statistical behavior; they do not replace real held-out task episodes.
7. If an assumption cannot be defended, narrow the claim rather than silently weakening the standard.

## S1 — Future-task few-shot adaptation
**Question:** after identical few-shot support data, does the RID relation learner reduce held-out query loss on unseen tasks compared with a strong parameter-matched conventional learner?
**Primary estimand:** equal-task mean paired difference in class-balanced query log loss, RID minus strongest predeclared control; negative favors RID. Within each task, classes receive equal weight and scaffold clusters are equally weighted within class.
**Current design:** GOOD-PCBA scaffold/covariate split; 60 meta-training, 30 development, 31 reserved confirmatory assay identities; five positive and five negative support examples from distinct scaffold groups; query sets are scaffold-disjoint. Official OOD test labels are not used for development or model selection.
**Development arms:** plain GINE; original fixed-relation RID; earlier parameter-matched quadratic control; learned 8-channel relation dictionary; learned-RID-matched rank-4 adapter control. At hidden width 64 the learned relation projection and low-rank adapter each add 512 parameters and both heads receive 36 extra features. This matches parameter count and head width only, not FLOPs, runtime, inductive bias, or optimization geometry.
**Next steps:** fix all test/workflow failures; complete five-arm development run; add shuffled-relation and first-order-only ablations; profile FLOPs, wall time, and peak memory; calibrate crossed task/scaffold inference under actual task sizes, class balance, missingness, and selection; set a practical margin and confirmatory power; freeze protocol; then run reserved confirmatory evaluation.
**Pass:** confirmatory upper confidence bound for the primary difference is below the preregistered negative practical margin, with no material reliability regression.
**Fail:** confirmatory lower confidence bound is above zero (RID is worse) or a prespecified harm criterion is crossed.
**Inconclusive:** all other valid confirmatory outcomes. A software/workflow failure does not enter this decision.

## S2 — Knowledge retention under sequential learning
**Question:** does RID reduce old-task performance degradation while learning a sequence of new tasks, at matched new-task learning quality and compute?
**Primary estimand:** paired difference in cumulative old-task risk increase from a fixed pre-sequence reference to the final model, evaluated on a fixed held-out old-task episode bank. Also report the full forgetting curve after each update.
**Comparators:** no-reorganization; ordinary fine-tuning; replay/rehearsal with matched memory; regularization baseline; RID; and a no-op policy.
**Protocol:** define the task stream before training; separate support, adaptation, and evaluation episodes; keep old-task reference episodes disjoint from update data; match capacity, replay storage, update count, and compute. Report new-task acquisition as a guardrail so retention cannot be achieved by refusing to learn.
**Statistics:** pair candidate and parent on identical old-task episodes. For a cumulative ledger, estimate consecutive increments J_old(S_t)-J_old(S_{t-1}) with simultaneous upper bounds. If comparing only to the initial state, gate on the direct cumulative difference; do not sum initial-reference differences.
**Pass:** retention damage is below the predeclared margin and new-task acquisition is non-inferior. **Blocked:** no S2 outcome run until S1 passes.

## S3 — Relational learning and FLIS attribution
**Question:** do learned relations and estimated interaction contributions identify useful structural interventions beyond ordinary feature selection or parameter count?
**Primary estimand:** held-out change in future-task query risk caused by a relation-targeted intervention, compared with matched random, shuffled-relation, and non-relational interventions. Report paired differences and calibration of predicted versus observed intervention effects.
**Required arms:** exact finite-set FLIS where feasible; first-order-only; second-order gradient/Hessian approximation; shuffled relation labels; random relation sets matched by size; non-relational attribution; no intervention. Keep relation discovery data separate from outcome evaluation data.
**Mathematical checks:** validate derivative-domain assumptions; independently bound the third derivative over the complete intervention cube before calling the Taylor remainder certified; account for derivative-estimation and numerical error separately. If a valid bound cannot be established, label the result heuristic and report empirical approximation error on an independent grid.
**Pass:** relation/FLIS interventions outperform matched controls on held-out future-task utility, attribution intervals achieve calibrated simulation coverage, and observed intervention ranking beats shuffled/random controls. **Blocked:** no S3 outcome run until S1 passes.

## S4 — Computational efficiency
**Question:** at matched predictive quality and task coverage, does RID reduce compute or memory, or buy utility at an acceptable overhead?
**Primary estimands:** wall-clock and accelerator/CPU energy where measurable to reach a fixed validation-quality target; secondary metrics are FLOPs, peak memory, training/inference latency, and scaling with graph size, relation count, and task count.
**Controls:** same hardware/software stack, batch sizes, precision, data order, stopping rule, warm-up, and repeated measurements. Include plain, strongest conventional, and RID arms. Report fixed-compute and fixed-quality comparisons; parameter count alone is not efficiency evidence.
**Pass:** preregistered compute or memory improvement at non-inferior quality, or a declared utility/compute Pareto improvement. **Blocked:** no S4 outcome run until S1 passes.

## S5 — Reliability and decision safety
**Question:** does RID preserve calibrated decisions and avoid harmful structural commits under distribution shift, missing data, noise, and in-scope perturbations?
**Primary estimands:** false-admission rate and net utility under a fixed policy threshold; secondary metrics are abstention/coverage, calibration error, worst-group risk, rollback success, and cumulative retention-budget violations.
**Stress conditions:** class imbalance; missing-at-random and not-at-random labels; corrupted features/edges; covariate and scaffold shift; task scarcity; heavy-tailed utility noise; out-of-domain tasks; process interruption and storage failures. Predefine severity and include clean controls.
**Pass:** false-admission and retention-budget violations stay below predeclared upper limits with valid uncertainty bounds, while coverage and utility remain above minimum thresholds. Abstaining on everything does not pass. **Blocked:** no S5 outcome run until S1 passes.

## S6 — Cross-family and cross-domain generalization
**Question:** does the mechanism transfer beyond the original molecular GINE/GOOD-PCBA setting?
**Primary estimand:** equal-domain mean paired improvement on unseen task families, with preregistered metric transformations. Report domain-specific effects and heterogeneity; do not hide a failed family inside a pooled mean.
**Required diversity:** at least one non-molecular graph family and one non-graph or sequence/tabular family if RID is claimed to be architecture-general. Independent datasets and task identities are required; alternate splits of one benchmark are not independent replication.
**Controls:** best domain-appropriate conventional learner; parameter- and compute-matched structural control; ablations; no-RID baseline. Freeze the shared mechanism before domain-specific adaptation and report all domain-specific changes.
**Pass:** positive preregistered pooled effect with no domain crossing the prespecified harm margin, plus independent replication. Otherwise narrow the claim to supported domains. **Blocked:** no S6 outcome run until S1 passes.

## Current execution ledger
| Milestone | Engineering assets | Scientific evidence | State |
|---|---|---|---|
| S1 | GOOD-PCBA five-arm few-shot pipeline; learned relation and matched adapter controls implemented | Five-arm development run completed; fixed-RID versus quadratic-control aggregate +0.0000314 (95% development interval [−0.00544, +0.00876]); corrected runner now separately aggregates learned-RID versus matched-adapter and exports its paired cells; corrected rerun in progress; confirmatory evaluation not run | ACTIVE |
| S2 | Retention ledger and episode infrastructure exist | No gated sequential-learning confirmatory result | BLOCKED |
| S3 | Exact/approximate FLIS utilities and structural intervention tools exist | No gated held-out attribution/intervention result | BLOCKED |
| S4 | Model and benchmark code available | No matched hardware/compute study | BLOCKED |
| S5 | Decision audit, abstention, persistence and rollback utilities exist | No complete stress-test validation against frozen thresholds | BLOCKED |
| S6 | Multiple adapters/protocols exist | No independent cross-family confirmatory replication | BLOCKED |

**Decision rule:** this file is a validation plan, not evidence that S2-S6 have passed. Update the ledger only after the corresponding protocol, code revision, run artifacts, and analysis are reviewed.

## S1 confirmatory protocol freeze — 2026-12-09

- Frozen protocol: [S1_CONFIRMATORY_PROTOCOL_v1.json](S1_CONFIRMATORY_PROTOCOL_v1.json).
- Inference calibration workflow [#48135810230](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48135810230) passed with 500 simulations per MCAR missingness condition and empirical coverage 95.0%, 95.4%, 96.2%, and 95.2% at 10%, 30%, 50%, and 70% missingness.
- The practical superiority boundary is fixed at −0.01 class-balanced query-log-loss units for learned RID minus the parameter-matched adapter control.
- Confirmatory workflow [#48136787515](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48136787515) has been queued. It will not open the OOD test payload until protocol and calibration checks pass, encoder training and development-only C selection are complete, and the final confirmatory evaluation step begins.
- S1 remains ACTIVE — NOT PASSED until the confirmatory output is audited. The current development evidence remains inconclusive and its point estimate is unfavorable to learned RID.
