# Research notes

> **Current disposition:** The S1–S6 scientific validation programme is archived as unproven (NOT PASSED). Its records remain available for historical reference; they are not active experiments or RIDPy V2 software-release gates. See [S1–S6 archive](archive/S1_S6_ARCHIVE.md).

- [RID V2 release-readiness audit](../release/RID_V2_RELEASE_READINESS.md): historical release-audit snapshots; current S1–S6 disposition is recorded in the [archive](archive/S1_S6_ARCHIVE.md).

Use this directory for literature reviews, originality audits, research questions, and technical reports. Each claim should cite relevant prior work and state whether it is established, derived under assumptions, conjectural, or experimentally observed.

- [M1–M6 execution status](M1_M6_EXECUTION_STATUS.md): current implementation, evidence, and remaining scientific/release gates.
- [Archived scientific validation bridge](SCIENTIFIC_VALIDATION_BRIDGE.md): historical implementation boundary and proposed few-shot experiment design.
- [Archived S2–S6 evidence tracker](validation/S2_S6_EVIDENCE_TRACKER.md): historical evidence taxonomy and milestone dispositions.
- [Archived S2 retention v2 protocol](validation/S2_RETENTION_V2_PROTOCOL.md): separate v2 hypothesis, estimands, matched controls, and acceptance gates; v1 NOT PASSED is preserved.
- [Archived S3 real-data FLIS intervention protocol](validation/S3_REAL_DATA_FLIS_INTERVENTION_PROTOCOL.md): intervention factorial, negative controls, data freeze, and attribution criteria.
- [Archived S4 efficiency protocol](validation/S4_EFFICIENCY_PROTOCOL.md): sample, fixed-quality, fixed-compute, runtime, memory, FLOPs, and energy measurements.
- [Archived S5 operational risk protocol](validation/S5_OPERATIONAL_RISK_PROTOCOL.md): fault injection, recovery invariants, calibrated harmful-admission risk, and useful coverage.
- [Archived S6 cross-domain protocol](validation/S6_CROSS_DOMAIN_PROTOCOL.md): four-family source audit, leakage controls, family-specific harm limits, and independent replication.
- [Post-review proof and inference status](M3_INFERENCE_STATUS_ADDENDUM.md): seeded proof stress tests, bounded Hoeffding mode, cluster-bootstrap calibration warning, originality audit, and remaining scientific gates.
- [Second graph-level dataset assessment](second-dataset-assessment.md): historical GOOD-PCBA scaffold/covariate assessment; benchmark retired from active RID research.
- [GOOD-PCBA metadata preflight](goodpcba-preflight.md): historical engineering preflight record only; GOOD-PCBA is retired and the workflow must not be rerun.
- [Decision audit and cumulative retention](DECISION_AUDIT_AND_RETENTION.md): interpretable gate checks, FLIS bound auditing, and fixed-reference cumulative retention accounting.
- [FLIS derivative and certificate construction cost audit](FLIS_CERTIFICATE_COST_AUDIT.md): separately measures baseline derivative, global M3, full-face certificate, P2 processing, and exact coalition costs on a smooth synthetic polynomial.
- [Cluster-aware inference](CLUSTER_AWARE_INFERENCE.md): paired cluster bootstrap with observation-weighted and equal-cluster-weighted estimands.
- [Bootstrap calibration](BOOTSTRAP_CALIBRATION.md): simulation-based coverage, type-I error, and power diagnostics under a documented hierarchical generator.
- [Bounded finite-sample inference](BOUNDED_INFERENCE.md): optional Hoeffding bounds for independent bounded episode outcomes with per-call Bonferroni allocation.
- [Preliminary originality audit](ORIGINALITY_AUDIT_2026-12-06.md): targeted prior-art map for FLIS, continual graph learning, few-shot stability, and scientific-discovery workflows; not a systematic review.
- [Experiment reproducibility](REPRODUCIBILITY.md): write-once run manifests and input verification.
- [Structural experiment integration audit](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md): identifies the missing bridge between RID decisions and real graph interventions.
- [Matched structural episode runner](STRUCTURAL_EPISODE_RUNNER.md): experimental no-change/random/greedy/RID orchestration with callback and leakage limitations.
- [Structural intervention executor](STRUCTURAL_INTERVENTION_EXECUTOR.md): immutable, reversible graph edits with canonical hashes and validation.
- [Structural adapter integration audit](STRUCTURAL_ADAPTER_INTEGRATION_AUDIT.md): source-level gap analysis separating graph edits, PyG materialization, episode orchestration, and actual learner adaptation.
- [GOOD-PCBA intervention adapter](GOODPCBA_INTERVENTION_ADAPTER.md): archived adapter design for a retired benchmark; not an active or supported RID data path.
- [GOOD-PCBA paired episode callbacks](GOODPCBA_PAIRED_EPISODE_CALLBACKS.md): historical callbacks for a retired benchmark; do not execute or treat as current evidence.
- [Multi-seed structural episode aggregation](STRUCTURAL_EPISODE_AGGREGATION.md): seed-averaged paired outcomes, equal-cluster and observation-weighted estimands, abstention coverage, and descriptive cluster-bootstrap intervals.
- [RID theory audit and replacement programme](../mathematics/RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md): claim-by-claim proof disposition, finite-horizon nonconvex stability theorem, and explicit open obligations.
- [Independent mathematical review packet](../mathematics/INDEPENDENT_REVIEW_PACKET.md): conditional proof checkpoints, counterexamples, and a preliminary non-exhaustive literature overlap map.
- [Internal adversarial proof review](../mathematics/INTERNAL_PROOF_REVIEW_2026-12-06.md): M1–M6 proof dispositions, two material findings, the validation fix, and remaining statistical assumptions.

The separate [M1–M6 mathematical specification](../mathematics/M1_M6_FORMAL_SPECIFICATION.md)
formalises the theorem milestones; its numbering is distinct from the engineering
execution milestones in M1_M6_EXECUTION_STATUS.md.

- [Six-priority RID theory closure](../mathematics/RID_THEORY_PRIORITY_CLOSURE_2026-12-10.md): graph-to-gradient stability for learned encoders, FLIS tail certificates, sequential inference/commit requirements, recursive potential bounds, and a confirmatory future-task protocol. Conditional mathematics only; current model certificates, sequential integration, independent review, and empirical benefit remain open.

- [Confirmatory future-task benefit protocol](CONFIRMATORY_FUTURE_TASK_PROTOCOL.md): preregistration-ready estimand, holdout firewall, cluster-level power/analysis plan, matched controls, and explicit acceptance criteria. Protocol drafted only; owner decisions, lawful untouched data, independent review, and execution remain open.

- [Durable sequential validation protocol](../mathematics/DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md): local SQLite round/source/unit ledger, pre-validation alpha allocation, replay prevention, atomic commit, and explicit caller-side scientific assumptions.
