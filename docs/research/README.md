# Research notes

Use this directory for literature reviews, originality audits, research questions, and technical reports. Each claim should cite relevant prior work and state whether it is established, derived under assumptions, conjectural, or experimentally observed.

- [M1–M6 execution status](M1_M6_EXECUTION_STATUS.md): current implementation, evidence, and remaining scientific/release gates.
- [RID v2 evidence matrix](RID_V2_EVIDENCE_MATRIX_2026-12-09.md): current S1–S6, RIDPy v2, and cross-language evidence states and blockers.
- [S1 EPA assay crosswalk provenance](S1_EPA_CROSSWALK_PROVENANCE.md): official v4.3 annotation source metadata, version-compatibility constraints, and unresolved 617-task mapping.
- [S1 independent-unit and power audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md): provisional cluster-size audit, unequal-cluster design-effect sensitivity, and reproducible power-sensitivity script.
- [S1 confirmatory protocol candidate](S1_CONFIRMATORY_PROTOCOL_CANDIDATE.md): candidate future-task estimand, model arms, leakage controls, inference plan, and confirmatory gates; not preregistered.
- [Post-review proof and inference status](M3_INFERENCE_STATUS_ADDENDUM.md): seeded proof stress tests, bounded Hoeffding mode, cluster-bootstrap calibration warning, originality audit, and remaining scientific gates.
- [Second graph-level dataset assessment](second-dataset-assessment.md): GOOD-PCBA scaffold/covariate dataset and provenance.
- [GOOD-PCBA metadata preflight](goodpcba-preflight.md): pinned archive verification and scaffold-group integrity workflow; preflight and CPU smoke have passed.
- [Decision audit and cumulative retention](DECISION_AUDIT_AND_RETENTION.md): interpretable gate checks, FLIS bound auditing, and fixed-reference cumulative retention accounting.
- [Cluster-aware inference](CLUSTER_AWARE_INFERENCE.md): paired cluster bootstrap with observation-weighted and equal-cluster-weighted estimands.
- [Bootstrap calibration](BOOTSTRAP_CALIBRATION.md): simulation-based coverage, type-I error, and power diagnostics under a documented hierarchical generator.
- [Bounded finite-sample inference](BOUNDED_INFERENCE.md): optional Hoeffding bounds for independent bounded episode outcomes with per-call Bonferroni allocation.
- [S1 ToxCast development-only few-shot GNN pilot](S1_TOXCAST_DEVELOPMENT_PILOT.md): matched learner arms, leakage boundary, development-only readout selection, and remaining confirmatory requirements.\n- [S1 few-shot transfer stability theorem](S1_FEW_SHOT_TRANSFER_THEOREM.md): conditional K-step gradient-adaptation stability theorem, proof, and assumptions; no learned-model constants are certified.\n- [S1 ToxCast fresh-task preflight](S1_TOXCAST_PREFLIGHT.md): outcome-blind task/scaffold allocation, missing-label policy, and five-shot support feasibility.\n- [Preliminary originality audit](ORIGINALITY_AUDIT_2026-12-06.md): targeted prior-art map for FLIS, continual graph learning, few-shot stability, and scientific-discovery workflows; not a systematic review.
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
