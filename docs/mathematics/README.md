# Mathematical foundations

This section will contain definitions, assumptions, derivations, theorem statements, proofs, and counterexamples.

Current research themes include FLIS (interaction signatures for structural interventions), continuous-to-discrete transfer, few-shot adaptation stability, and conservative evolution decisions.

Every result must identify its assumptions and distinguish established mathematics from any proposed contribution. No theorem should be presented as universal when it is conditional.


## Review packet

See [INDEPENDENT_REVIEW_PACKET.md](INDEPENDENT_REVIEW_PACKET.md) for the
formal statements, assumptions, derivation checkpoints, counterexamples,
implementation alignment, and an external-review checklist. The packet is
prepared for review; no independent reviewer has signed it yet.


## Consolidated M1–M6 specification

See [M1–M6 formal specification](M1_M6_FORMAL_SPECIFICATION.md) for the unified
definitions, conditional proofs, implementation boundaries, completion ledger,
and independent-review checklist.

The document formalises the current mathematical scope without upgrading
conditional results into unconditional guarantees. Independent mathematical
review remains pending.


## Internal adversarial proof review

See [internal M1–M6 proof review](INTERNAL_PROOF_REVIEW_2026-12-06.md) for
line-by-line proof dispositions, the retention-ledger semantic correction,
the validation critical-value defect and fix, statistical limitations, and
remaining external-review requirements. This is an AI-assisted internal
review, not independent peer review.


## Numerical proof stress tests

See [numerical proof stress tests](NUMERICAL_PROOF_STRESS_TESTS.md) for
seeded CI checks of the FLIS Taylor remainder, ridge-adaptation stability
bounds, and finite-query MSE inequality. These are regression checks, not
proofs or independent mathematical certification.


## M3 bounded-inference addendum

See [bounded finite-sample inference](../research/BOUNDED_INFERENCE.md) for
the optional Hoeffding confidence-bound mode. It supplements the normal-
approximation-only implementation description in the original M3 section.
Its guarantee requires independent, identically distributed episode
outcomes and valid caller-supplied deterministic support bounds. It does not
provide sequential error control across repeated adaptive rounds.

See [post-review proof and inference status](../research/M3_INFERENCE_STATUS_ADDENDUM.md)
for the current status of numerical stress tests, calibration warnings, and
remaining external-review and research gates.


## M4 graph-operator corollary

See [one-layer GNN stability corollary](M4_ONE_LAYER_GNN_STABILITY_COROLLARY.md)
for the deterministic operator-norm bridge from adjacency perturbation to
feature-matrix perturbation, which can be substituted into the existing
ridge-readout few-shot stability theorem. It assumes shared features and fixed
linear weights; it does not cover nonlinear trainable multi-layer GNNs.


## Multi-layer fixed-weight GNN stability

See [multi-layer fixed-weight ReLU graph stability](M4_MULTILAYER_GNN_STABILITY.md)
for a deterministic perturbation theorem for shared fixed layer weights and
1-Lipschitz zero-preserving activations. The implementation uses ReLU and a
Frobenius-norm input certificate; it does not cover learned or graph-dependent
weights.


## Finite-sample, sequential, and implicit-derivative guarantees

See [finite-sample and sequential RID guarantees](FINITE_SAMPLE_AND_SEQUENTIAL_GUARANTEES.md)
for uniform coalition concentration, FLIS interaction uncertainty, a
truncation-tail lower bound, sequential fresh-validation alpha spending,
distribution-drift adjustment, graph-to-ridge stability composition, an
implicit-function route to a third-derivative certificate for ridge
adaptation, bounded-potential evolution, and formal five-module contracts.
These results are conditional. Their scientific assumptions and implementation
gaps are recorded in the supplement.

The standalone helper is exported as
\`from rid import sequential_hoeffding_bounds\`. It computes one round's
alpha-spending Hoeffding bounds when the caller supplies fresh independent
sampling units and valid deterministic ranges. It does not track rounds,
verify sample freshness, or commit candidates; callers remain responsible for
the protocol.


- [S2 conditional local retention bound v2](S2_LOCAL_RETENTION_BOUND_V2.md): standard smoothness/descent-lemma upper bound for one fixed-parameter update, conditional on a valid uniform smoothness constant and a certified old-task gradient-error bound. This is a design utility, not an empirical S2 result or a novel RID theorem.


## RID theory audit and nonconvex transfer stability

See [RID theory audit and replacement programme](RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md) for the claim-by-claim proof ledger, explicit open obligations, and a finite-horizon stability theorem for potentially nonconvex adaptation without a contraction assumption. The theorem remains conditional on uniform gradient smoothness and cross-structure gradient discrepancy; independent review is pending.


## Six-priority theory closure

See [RID theory priority closure](RID_THEORY_PRIORITY_CLOSURE_2026-12-10.md) for the learned-encoder graph-to-gradient theorem, certified high-order FLIS tail bound, exact-versus-approximate FLIS decision rule, sequential commit-path requirements, bounded-potential finite-commit theorem, and confirmatory future-task protocol. These are conditional results; the document explicitly records which assumptions are not certified by the current implementation.


## Durable sequential commit protocol

See [durable sequential validation and atomic commit protocol](DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md) for the SQLite-backed round/source/unit ledger, pre-validation alpha allocation, replay prevention, and atomic commit integration. The new RIDFramework.evaluate_and_apply_sequential API enforces these local persistence invariants; statistical independence, holdout freshness, range validity, and evaluator-digest correctness remain caller obligations.

## Consolidated proof-obligation register

See [RID proof obligations and formal guarantees](RID_PROOF_OBLIGATION_REGISTER_2026-12-11.md) for the theorem inventory, the sequential two-claim alpha-spending proof, the sequential-ledger state-machine invariant theorem, implementation boundaries, and the complete open-obligation register. This is a consolidation and conditional extension of existing work, not independent certification. S1–S6 remain empirical acceptance gates.
