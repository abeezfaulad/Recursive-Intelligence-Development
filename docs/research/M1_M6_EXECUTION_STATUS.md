# RID M1–M6 execution status

**Snapshot:** 2026-12-06  
**Purpose:** distinguish shipped implementation from scientific and release evidence.

**Numbering note:** this file tracks the engineering execution milestones (data/adapter, experiments, module validation, proof review, reliability, release). The separate [M1–M6 mathematical specification](../mathematics/M1_M6_FORMAL_SPECIFICATION.md) uses a different numbering for formal foundations, FLIS, decision gates, few-shot stability, retention, and the integrated theorem.

## Executive status

RID has a working research prototype with tested mathematical utilities,
five named module interfaces, local persistence, a GOOD-PCBA data adapter,
and reproducible CI. It does not yet have a confirmatory experiment showing
that RID-selected structural evolution improves few-shot future-task learning.
It is not ready to be called a validated research framework v1.0.

## M1 — Real-data adapter and execution path

**Implemented and smoke-tested**
- GOOD-PCBA archive and scaffold-domain metadata preflight.
- Categorical, bond-aware GINE adapter with masked multi-label loss; missing assay labels are ignored.
- Per-task average precision and observed-label-weighted evaluation loss.
- Split-preserving train/discovery/validation loader; it rechecks actual
  scaffold-group disjointness and complete partition coverage at load time.
  The model loader never opens the official OOD test file.
- CPU smoke workflow with deterministic subset selection and retained summary.
- All-missing training batches are skipped before optimizer steps.

**Evidence**
- Pinned-data CPU smoke passed after loader-level scaffold-group revalidation:
  seed 2026, one epoch, 256 training graphs, 128 discovery graphs, 128 validation
  graphs, 128 assay tasks. The latest group audit checked 83,440 training
  scaffold groups, 9,796 OOD-validation groups, and separate 4,898-group
  discovery and validation partitions.
- Training loss 0.6541; discovery macro AP 0.1551 over 60 evaluable tasks;
  validation macro AP 0.1214 over 46 evaluable tasks.
- Workflow run: https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47644978583

**Still open**
- Full-split resource/performance profiling.
- Independent PCBA provenance, licensing, and attribution review.
- A chemistry-validated, graph-local candidate proposal family and a completed
  RID-vs-control few-shot experiment. The new adapter/callback integration can
  execute supplied graph edits, but the default JSON edits are not yet valid as
  universal molecular interventions and are not chemistry-sanitized.

## M2 — Preregistered multi-seed evaluation

**Implemented**
- Study preregistration template.
- Write-once protocol SHA-256 and full Git-revision manifest helper; it rejects placeholders, missing sections, and empty sections.
- Write-once run-provenance manifests for code revision, config/data hashes, seed, and software environment.
- Cluster-aware paired inference with two explicitly distinct estimands:
  observation-weighted and equal-cluster-weighted mean paired differences.
  Bootstrap replicates preserve the selected estimand.
- Simulation-based calibration helper for a declared normal hierarchical
  cluster generator; reports empirical interval coverage, coverage Monte Carlo
  standard error, and zero-exclusion rate (type-I error under the null or
  empirical power under a nonzero effect).
- Experimental per-episode orchestration API for no-change, seeded random,
  one-step discovery-greedy, and RID policies in
  `rid.benchmarks.structural_episode`; query data is passed only after policy
  selection and validation callbacks complete.
- The inference and calibration additions were merged as PRs #36 and #38;
  all five CI workflows passed for each change.

**Still open**
- Choose and freeze the actual future-task episode definition and primary
  estimand for the real-data benchmark.
- Complete the study-specific preregistration and independent protocol review.
- Extend calibration simulations to the actual dependence structure, cluster
  sizes, missingness, and selection process expected in the study. The current
  normal hierarchical generator is only a baseline diagnostic.
- Complete a graph-local, chemistry-aware candidate proposal/validation
  system. A PyG intervention executor and matched adaptation callbacks now
  exist and have tests, but no scientifically valid candidate family or full
  multi-policy GOOD-PCBA episode study has been run.
- Run matched no-change, ordinary adaptation, greedy, random, and ablation
  baselines across multiple seeds.
- Preserve a genuinely untouched confirmatory test source and report retention,
  acceptance coverage, false-admission, abstention, and uncertainty intervals.

The current template is not frozen. The manifest's unopened-test field is an
author attestation, not proof of non-access. Simulation calibration is not a
substitute for the study-specific protocol or independent-cluster assumptions.

## M3 — Five-module validation

The modules and integration flow exist:
- ASSE — Autonomous Structural Self-Evolution
- SDPE — Scientific Discovery Possibility Engine
- SFS — Structural Future Simulator
- LKR — Lifelong Knowledge Reorganization
- CKEE — Counterfactual Knowledge Evolution Engine

Recent hardening protects SDPE review state from alias mutation, distinguishes
observed from simulated CKEE outcomes, and strengthens LKR persistence.

**Still open:** module-by-module independent validation against the criteria in
VALIDATION_AND_RELEASE_GATES.md, cross-module integration tests on real task
episodes, and evidence that each module contributes useful future-task value.

## M4 — Mathematical proof and originality audit

**Implemented**
- Exact finite-set FLIS via Möbius inversion.
- Second-order gradient/Hessian FLIS approximation with a conditional
  third-derivative truncation bound.
- Conditional few-step ridge-readout stability theorem.
- Deterministic finite-query MSE stability inequality and numerical checker.
- Independent-review packet with assumptions, proof checkpoints,
  counterexamples, and implementation references.
- Consolidated M1–M6 mathematical specification with conditional results and
  a completion ledger.

**Internal review completed:** an AI-assisted adversarial proof review is recorded in [INTERNAL_PROOF_REVIEW_2026-12-06.md](../mathematics/INTERNAL_PROOF_REVIEW_2026-12-06.md). The central deterministic proofs passed under their stated assumptions. It found and fixed a missing two-bound Bonferroni adjustment in the validation commit path, and corrected ambiguous cumulative-retention measurement semantics.

**Still open:** an independent mathematician's signed written proof review, a
comprehensive independent literature/originality audit (a preliminary
non-exhaustive overlap map is now included in the review packet), valid
finite-sample/sequential statistical coverage, and certification or defensible
estimation of the third-derivative bound. None of the current results proves
population generalization, deep-GNN stability, RID utility, or novelty.

## M5 — Reliability, security, and production hardening

**Implemented**
- SQLite WAL/FULL synchronous versioned state, checksums, transactional
  rollback, integrity verification, backup, and fault-injection tests.
- Configurable 64 MiB default per-version state limit.
- Strict finite JSON values and string-only nested mapping keys.
- Backup path cannot overwrite the live database.
- Optional fixed-reference cumulative retention ledger enforced before commits.
- Decision explanation and FLIS approximation internal-consistency audit helpers.
- Engineering threat model covering trust boundaries and residual risks.

**Still open:** external security/reliability review, backup restore drills,
disk-full and I/O failure testing, stronger multi-process/multi-host
operational evidence, authentication/authorization, quotas for model/data
inputs, SBOM and dependency policy, and incident response. The cumulative
ledger is arithmetic accounting only: the caller must provide valid
simultaneous per-update upper bounds against the same fixed reference. It is
not a time-uniform statistical guarantee. This is not a security certification
or distributed database.

## M6 — Release candidate and v1.0 gate

**Implemented**
- PyPI Trusted Publishing for ridpy.
- Clean public PyPI 0.3.1a1 base install and core CLI verification.
- Public OGB extra verification.
- Version consistency checks across pyproject, import package, and citation.
- Release candidate PR #30 prepares ridpy 0.3.2a1; package CI now verifies
  the built wheel and optional GNN/OGB dependencies in a CPU environment.

**Still open**
- PR #30 merged 0.3.2a1 to main after package CI verified the built wheel,
  optional GNN/OGB extras, version alignment, and console scripts.
- Publish 0.3.2a1 only after owner approval, then rerun the clean public PyPI
  workflow; published 0.3.1a1 predates the scikit-learn dependency.
- Owner approval before tagging/publishing 0.3.2a1.
- All scientific, mathematical, module, and production gates required for
  validated RID v1.0.0.

## Release decision

The 0.3.2a1 candidate is an alpha research release, not v1.0.0. Do not
reinterpret passing software tests, a one-epoch smoke, or a package build as
evidence of scientific superiority. If the future confirmatory result is
negative or inconclusive, publish that result and keep RID labelled as a
research prototype.


## Additional M2 integration audit — 2026-12-06

A code-level audit is recorded in [STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md). It confirms that the GOOD-PCBA GCN adapter, generic RID candidate-selection engine, and synthetic few-shot stability benchmark remain separate components. The GNN adapter does not currently execute structural interventions, and the RID engine commits candidate metadata rather than changing a graph/model itself. Therefore no end-to-end RID structural-selection experiment has yet been run.

The next engineering milestone is an explicit, tested intervention-executor and leakage-resistant episode contract connecting candidate actions to real adaptation. The audit specifies matched controls, support/discovery/validation/query boundaries, provenance requirements, and owner decisions. No confirmatory protocol is frozen; the official OOD test must remain unopened.


## Structural episode runner — implementation boundary

The experimental runner and its limitations are documented in
[STRUCTURAL_EPISODE_RUNNER.md](STRUCTURAL_EPISODE_RUNNER.md). It has synthetic
contract tests for matched policy orchestration and query-callback ordering.
It does not implement graph edits, verify callback internals, prove partition
independence, aggregate multiple episodes, or establish a GOOD-PCBA RID result.
The separate [structural experiment audit](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md)
records the remaining integration work and the decisions that require owner
approval. The confirmatory test source remains unopened.


## Additional M2/M1 engineering continuation — 2026-12-07

The GOOD-PCBA implementation was advanced on draft PR #51:

- Replaced direct floating-point treatment of categorical molecular atom IDs
  with train-vocabulary atom/bond embeddings and a bond-aware GINE.
- Added a pinned-archive one-epoch CPU smoke run. This verifies data loading,
  model execution, and masked multi-label evaluation only.
- Added a PyG structural intervention executor with immutable before/after
  hashes and per-graph audit records. It preserves bidirected bond-edge
  symmetry and fails closed on additional edge-aligned metadata.
- Added matched model-copy callbacks that apply caller-supplied transformations
  to support/future/query partitions and preserve query callback ordering.
- Corrected the statistical interface: future-task gains and old-task
  retention damages are separate estimands, receive separate confidence
  bounds, and may have different sample counts. CandidateEvaluation now
  reports both counts. Pairing is reserved for same-query-episode policy
  comparisons in cluster-aware inference.
- Added explicit research documentation warning that bidirected-edge
  consistency is not chemical validity and that fixed local node-index edits
  are not a defensible universal molecular intervention family.

The complete unit-test workflow passed on an intermediate PR revision
(449 passed before the final symmetry-guard adjustment). Adapter tests caught
one stale failure-fixture assumption after symmetry validation was added; that
fixture was corrected and the updated CI rerun is pending. The latest
GOOD-PCBA CPU smoke, OGB MolHIV, package, and optional-GNN workflows must be
checked on the final PR head before treating the engineering milestone as
complete.

No chemistry-aware validation, full matched GOOD-PCBA policy experiment,
multi-seed confirmatory OOD study, independent proof review, or RID
superiority result has been completed.


## Final-head CI evidence — 2026-12-07

On PR revision 2cedb6c1f6a6975659d60605d8374815a36cb3f999ec04c877feb174f61fdb75,
the following workflows completed successfully:

- Core benchmark/unit tests: 429 passed, 14 skipped.
- Package build, metadata checks, isolated wheel install, and GNN/OGB extras.
- Optional GCN/GAT tests and synthetic lab.
- GOOD-PCBA intervention adapter tests, including the bidirected-bond guard
  and atomic audit behavior.
- GOOD-PCBA pinned-archive CPU GINE smoke.
- OGB MolHIV one-seed/one-epoch scaffold pipeline smoke.

The full suite and these integration workflows establish engineering
reproducibility for the tested paths. They do not establish chemistry-aware
candidate validity, full RID-vs-control future-task benefit, population
generalization, or scientific superiority. The multi-seed GOOD-PCBA
intervention study, independent mathematical review, and release gates remain
open.
