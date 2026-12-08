# Research notes

Use this directory for literature reviews, originality audits, research questions, and technical reports. Each claim should cite relevant prior work and state whether it is established, derived under assumptions, conjectural, or experimentally observed.

- [M1–M6 execution status](M1_M6_EXECUTION_STATUS.md): current implementation, evidence, and remaining scientific/release gates.
- [S3 FLIS attribution protocol v1](S3_FLIS_ATTRIBUTION_PROTOCOL_v1.md): initial exploratory design; its coalition-outcome permutation diagnostic was found non-discriminating.
- [S3 FLIS attribution protocol v2](S3_FLIS_ATTRIBUTION_PROTOCOL_v2.md): corrected no-interaction null, exact-vs-Hessian audit, and learner-level matched controls.
- [S3 v1 exploratory result audit](S3_FLIS_ATTRIBUTION_V1_RESULTS.md): 50-seed synthetic outcomes, approximation coverage, shuffled learner control, and failed v1 null diagnostic.
- [S3 v2 exploratory result audit](S3_FLIS_ATTRIBUTION_V2_RESULTS.md): corrected no-interaction null, exact/Hessian interval audit, and learner intervention comparisons.
- [S3 real-data learner-intervention protocol draft v0.3](S3_REAL_DATA_INTERVENTION_PROTOCOL_DRAFT_v0.3.md): corrected UCI schema candidates, train-only feature scaling, direct best-development-pair baseline, and explicit analysis/stopping rules; still a design draft, not a preregistration.
- [Post-review proof and inference status](M3_INFERENCE_STATUS_ADDENDUM.md): seeded proof stress tests, bounded Hoeffding mode, cluster-bootstrap calibration warning, originality audit, and remaining statistical assumptions.
- [Second graph-level dataset assessment](second-dataset-assessment.md): GOOD-PCBA scaffold/covariate dataset and provenance.
- [GOOD-PCBA metadata preflight](goodpcba-preflight.md): pinned archive verification and scaffold-group integrity workflow; preflight and CPU smoke have passed.
- [Decision audit and cumulative retention](DECISION_AUDIT_AND_RETENTION.md): interpretable gate checks, FLIS bound auditing, and fixed-reference cumulative retention accounting.
- [Cluster-aware inference](CLUSTER_AWARE_INFERENCE.md): paired cluster bootstrap with observation-weighted and equal-cluster-weighted estimands.
- [Bootstrap calibration](BOOTSTRAP_CALIBRATION.md): simulation-based coverage, type-I error, and power diagnostics under a documented hierarchical generator.
- [Bounded finite-sample inference](BOUNDED_INFERENCE.md): optional Hoeffding bounds for independent bounded episode outcomes with per-call Bonferroni allocation.
- [Preliminary originality audit](ORIGINALITY_AUDIT_2026-12-06.md): targeted prior-art map for FLIS, continual graph learning, few-shot stability, and scientific-discovery workflows; not a systematic review.
- [Experiment reproducibility](REPRODUCIBILITY.md): write-once run manifests and input verification.
- [Structural experiment integration audit](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md): identifies the missing bridge between RID decisions and real graph interventions.
- [Matched structural episode runner](STRUCTURAL_EPISODE_RUNNER.md): experimental no-change/random/greedy/RID orchestration with callback and leakage limitations.
- [Structural intervention executor](STRUCTURAL_INTERVENTION_EXECUTOR.md): immutable, reversible graph edits with canonical hashes and validation.
- [GOOD-PCBA intervention adapter](GOODPCBA_INTERVENTION_ADAPTER.md): PyG clone-based molecular graph editing bridge; not yet a trained matched experiment.
- [GOOD-PCBA paired episode callbacks](GOODPCBA_PAIRED_EPISODE_CALLBACKS.md): same-initial-model, seeded baseline/candidate adaptation callbacks for the matched episode runner; caller-owned study design remains open.
- [Multi-seed structural episode aggregation](STRUCTURAL_EPISODE_AGGREGATION.md): seed-averaged paired outcomes, equal-cluster and observation-weighted estimands, abstention coverage, and descriptive cluster-bootstrap intervals.
- [Independent mathematical review packet](../mathematics/INDEPENDENT_REVIEW_PACKET.md): conditional proof checkpoints, counterexamples, and a preliminary non-exhaustive literature overlap map.
- [Internal adversarial proof review](../mathematics/INTERNAL_PROOF_REVIEW_2026-12-06.md): M1–M6 proof dispositions, two material findings, the validation fix, and remaining statistical assumptions.

The separate [M1–M6 mathematical specification](../mathematics/M1_M6_FORMAL_SPECIFICATION.md)
formalises the theorem milestones; its numbering is distinct from the engineering
execution milestones in M1_M6_EXECUTION_STATUS.md.
