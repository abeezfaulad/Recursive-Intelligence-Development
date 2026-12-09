# RID M1–M6 execution status

**Snapshot:** 2026-12-08  
**Purpose:** distinguish shipped implementation from scientific and release evidence.

**Numbering note:** this file tracks the engineering execution milestones (data/adapter, experiments, module validation, proof review, reliability, release). The separate [M1–M6 mathematical specification](../mathematics/M1_M6_FORMAL_SPECIFICATION.md) uses a different numbering for formal foundations, FLIS, decision gates, few-shot stability, retention, and the integrated theorem.

## Executive status

RID has a working research prototype with tested mathematical utilities,
five named module interfaces, local persistence, a graph-intervention executor,
a configurable validated graph-state commit boundary, a GOOD-PCBA data adapter,
and reproducible CI. It still has no confirmatory experiment showing that
RID-selected structural evolution improves few-shot future-task learning. It
is not ready to be called a validated research framework v1.0.

## M1 — Real-data adapter and execution path

**Implemented and smoke-tested**
- GOOD-PCBA archive and scaffold-domain metadata preflight.
- Masked multi-label GCN adapter; missing assay labels are ignored.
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
- Draft GINE smoke in PR #51 (not merged): one epoch on 256 train / 128
  discovery / 128 validation graphs and 128 tasks; training loss 0.6421,
  discovery loss 0.5723 with macro AP 0.1127 (60 evaluable tasks), and
  validation loss 0.5727 with macro AP 0.1067 (46 evaluable tasks). This
  verifies categorical atom/bond loading and training only; it is not a
  benchmark or RID performance result. The official GOOD-PCBA OOD test was
  not loaded or evaluated by the model loader; preflight inspected metadata
  for integrity only.

**Still open**
- Full-split resource/performance profiling.
- Independent PCBA provenance, licensing, and attribution review.
- A merged, end-to-end GOOD-PCBA few-shot adaptation path using the current
  categorical bond-aware GINE proposal. PR #51 (GINE) and PR #52 (few-shot
  adaptation) were closed without merging; their code is not part of `main`.
  Revisit the designs before attempting a new integrated implementation.
- A real-data RID intervention experiment with matched controls. The current
  GOOD-PCBA smoke remains a static GNN execution check, not evidence of RID
  benefit or a confirmatory experiment.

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
- Multi-seed episode aggregation that preserves observation-weighted and
  equal-cluster estimands, reports selection/abstention coverage, and avoids
  treating seeds as independent data samples (PR #47).
- Fail-closed episode graph/scaffold identity validation, with graph-to-cluster
  assignment hashes carried into matched episode results (PRs #53 and #55).
- Separate future-gain and retention-damage sample counts. The two outcome
  vectors are paired internally against their own baseline partitions, not
  cross-paired with each other. GOOD-PCBA callbacks aggregate graph differences
  to equal-scaffold means by default (PR #56).
- The inference and calibration additions were merged as PRs #36 and #38;
  all five CI workflows passed for each change.

**Still open**
- Choose and freeze the actual future-task episode definition and primary
  estimand for the real-data benchmark.
- Complete the study-specific preregistration and independent protocol review.
- Extend calibration simulations to the actual dependence structure, cluster
  sizes, missingness, and selection process expected in the study. The current
  normal hierarchical generator is only a baseline diagnostic.
- The exploratory OGB MolHIV GCN/GAT smoke associated with the now-closed,
  unmerged PR #51 showed identical baseline and RID ROC-AUC values and a zero
  RID commit rate. Its internal gate partitions were random stratified subsets
  of training data rather than scaffold-disjoint, and seed intervals were
  descriptive. Treat this as a no-benefit/abstention smoke result, not
  confirmatory evidence.
- Connect the matched episode runner, validated commit boundary, few-shot
  GNN adaptation, and real GOOD-PCBA episode data in one end-to-end run. The
  generic structural executor and versioned commit hook now exist, but the
  GNN adaptation integration from PR #52 was closed without merge, and the
  scientific episode population is not frozen.
- Run matched no-change, random, greedy, RID, and ablation baselines across
  multiple seeds. Do not count ordinary few-shot adaptation as a separate
  baseline when it is exactly the no-change policy.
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

**Additional engineering now merged:** the engine can optionally run a
caller-supplied candidate commit transform after its evaluation gates pass.
The canonical structural graph transform applies add/remove/update operations
and commits the new graph plus before/after hashes as one versioned state
change (PR #56). Default behavior remains metadata-only unless configured.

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
- One-layer graph-operator feature perturbation corollary and a multi-layer
  fixed-weight ReLU GNN stability theorem, with seeded numerical checks (PR
  #48). These results do not cover jointly trained or graph-dependent weights.
- Exact FLIS outputs are read-only snapshots while retaining deepcopy,
  dataclasses.asdict, and pickle compatibility (PRs #54 and #57).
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
population generalization, learned/structure-dependent deep-GNN stability,
RID utility, or novelty.

## M5 — Reliability, security, and production hardening

**Implemented**
- SQLite WAL/FULL synchronous versioned state, checksums, transactional
  rollback, integrity verification, backup, and fault-injection tests.
- Configurable 64 MiB default per-version state limit.
- Strict finite JSON values and string-only nested mapping keys.
- Backup path cannot overwrite the live database.
- Optional fixed-reference cumulative retention ledger enforced before commits.
- Decision explanation and FLIS approximation internal-consistency audit helpers.
- Per-graph GOOD-PCBA intervention provenance records, including candidate
  payload hash, before/after graph hashes, partition role, and operation counts
  (PR #50).
- Optional validated structural graph-state commit transform with rollback and
  SQLite persistence tests (PR #56).
- Engineering threat model covering trust boundaries and residual risks.

**Still open:** external security/reliability review, backup restore drills,
disk-full and I/O failure testing, stronger multi-process/multi-host
operational evidence, authentication/authorization, quotas for model/data
inputs, SBOM and dependency policy, and incident response. The cumulative
ledger is arithmetic accounting only: the caller must provide valid
simultaneous per-update upper bounds against the same fixed reference. It is
not a time-uniform statistical guarantee. This is not a security certification
or distributed database.

## M6 — Software release and scientific v1 gate

**Software release completed**
- RIDPy 1.0.0 is tagged as `v1.0.0` at commit
  `6b3e169dcb3a778f4e1dda1406272ed20704c578d968431bb353467a4b02d283`.
- Release workflow [47892466404](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47892466404)
  completed successfully: full tests, metadata alignment, wheel/sdist build,
  Twine validation, exact-wheel clean installation, combined GNN/OGB extra
  installation, advertised CLI checks, GitHub Release creation, and PyPI
  Trusted Publishing upload.
- GitHub Release assets are the wheel
  `ridpy-1.0.0-py3-none-any.whl` and source distribution
  `ridpy-1.0.0.tar.gz`.
- The supported public API and 1.x compatibility policy are documented.

**Still open**
- Record a separate clean installation from the public PyPI index and verify
  installed metadata, `import rid`, and core CLI behavior.
- Complete the confirmatory GOOD-PCBA study, independent mathematical and
  originality review, full five-module validation, and external security/
  reliability review.
- Complete production database operations and licensing/attribution review.

The release is a stable software/API release of an experimental research
framework. It is not a validated scientific theory or evidence of superiority.

## Release decision

RIDPy 1.0.0 is released as experimental research software. Do not reinterpret
passing software tests, a one-epoch smoke, or a package build as evidence of
scientific superiority. If the future confirmatory result is negative or
inconclusive, publish that result and retain RID's experimental research status.


## Additional M2 integration audit — 2026-12-06, updated 2026-12-07

The original code-level audit is preserved in
[STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md)
as a snapshot of the earlier integration gap. Subsequent engineering closed
several of those gaps:

- PR #45 introduced the immutable structural intervention executor.
- PR #50 added ordered per-graph GOOD-PCBA intervention provenance hashes.
- PRs #53 and #55 added graph/scaffold identity checks and pairing-preserving
  episode audit hashes.
- PR #56 added an optional validated candidate commit transform that can apply
  graph edits to versioned state after gate acceptance, and corrected the
  independent sample-count and scaffold-clustering semantics.

The remaining gap is not the absence of an executor. It is the end-to-end
connection of the current GOOD-PCBA GNN, few-shot adaptation, matched controls,
validated RID selection, and a predeclared query partition. The GINE and
few-shot adaptation work remains in draft PRs #51 and #52; no confirmatory
protocol is frozen, and the official OOD test must remain unopened.


## Structural episode runner — implementation boundary

The experimental runner and its limitations are documented in
[STRUCTURAL_EPISODE_RUNNER.md](STRUCTURAL_EPISODE_RUNNER.md). It has synthetic
contract tests for matched policy orchestration and query-callback ordering.
The canonical graph executor and optional versioned commit transform now
materialize accepted edits, and the runner can retain a hashed partition
identity audit. The runner still cannot inspect arbitrary callback internals
or prove statistical independence. Multi-seed aggregation and cluster-aware
inference helpers exist, but no GOOD-PCBA RID result has been established.
The separate [structural experiment audit](STRUCTURAL_FUTURE_LEARNING_EXPERIMENT_AUDIT.md)
records the remaining integration work and the decisions that require owner
approval. The confirmatory test source remains unopened.


## S1 ToxCast few-shot transfer — 2026-12-09 addendum

This S1 study is a new, separate real-data few-shot transfer candidate; it does not replace the earlier GOOD-PCBA and structural-episode studies above.

**Completed engineering and development-only checks**
- Pinned MoleculeNet/DeepChem ToxCast CSV SHA-256 `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6`; 8,597 raw compounds, 8,579 valid SMILES, 18 label-blind exclusions, 617 assay tasks.
- Provisional name-normalized allocation: 378 groups; meta-train/development/confirmatory 189/94/95 groups and 332/137/148 task identities. The groups are not yet validated biological independent units.
- Grouped preflight passed. The preflight manifest confirms no discovery, validation, or confirmatory query-label values were parsed.
- Development runner now has explicit insufficient-cluster behavior and separate task-weighted versus equal-family-weighted estimates. Its bootstrap interval resamples within-family means, matching the equal-family-weighted estimand.
- Regression tests cover one-family and empty input, unequal family sizes, deterministic bootstrap, missing family mapping, and invalid replicate counts.
- Validation PR #122 passed all seven CI workflow families on commit `d595fefc365c67fab9db24c20196176e317940993ab3574be356c820ca25ceb0`, including Python 3.10–3.13, package build, benchmark/tests, PyTorch backend, optional GCN/GAT, ToxCast preflight/development smoke, OGB MolHIV, and GOOD-PCBA checks. A later validation commit `b3ab235ae9facf4e54de92227b7aba7d949558c51b28f232a33454e1881c0177` also passed all seven workflows after adding the cluster/power utility regression tests and switching ToxCast CI to CPU-only PyTorch installation.
- Ten-task development smoke used five provisional groups, one seed, one epoch, and 512 training graphs. Primary learned RID/control parameter counts matched exactly (68,284 each). Confirmatory query labels were not accessed. Equal-family-weighted primary-contrast point estimate was -0.000486 with descriptive 95% interval [-0.001543, +0.000578], which includes zero. This is a pipeline smoke only, not a powered efficacy result.

- A larger development-only variance pilot [workflow #645](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48247227139) evaluated 60 development tasks across 39 provisional groups with 3 seeds, 3 epochs, and 512 training graphs. Primary learned RID/control family-weighted difference -0.00006969; family SD 0.00394202; descriptive 95% interval [-0.00123060, +0.00119438], including zero. No confirmatory query labels were accessed. This is a reduced-budget development pilot, not confirmatory evidence.
**Crosswalk and inference audit**
- EPA's current invitrodb v4.3 annotation workbook record was located; published SHA-256 is `eecbdac47fe4b4c3db765d412d15526331c269d36c7d79dde938f59ea60461f9`. The workbook bytes have not yet been retrieved and verified locally.
- The legacy MoleculeNet task names cannot be assumed identical to current v4.3 endpoint IDs. A historically compatible source-version crosswalk remains required.
- The provisional confirmatory allocation has 148 task columns in 95 name-based groups, including 54 singleton groups. Design-effect and paired-cluster power sensitivity are documented, but no formal power claim is possible until independent units are reviewed and development-only paired variance and a practical effect margin are justified.
- A protocol candidate has been drafted, but is not frozen or preregistered. The primary estimand, practical effect threshold, final hyperparameters, independent family review, and timestamped preregistration remain open.

**Current S1 verdict: NOT PASSED.** No confirmatory query labels have been accessed. The remaining blockers are official source-version crosswalk retrieval/review, independent unit approval, formal development-only power analysis, protocol freeze/preregistration, and only then a single confirmatory evaluation.

Companion documents:
- [EPA crosswalk provenance](S1_EPA_CROSSWALK_PROVENANCE.md)
- [Independent-unit and power audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md)
- [Confirmatory protocol candidate](S1_CONFIRMATORY_PROTOCOL_CANDIDATE.md)
