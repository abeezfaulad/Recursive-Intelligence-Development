# Changelog

## Unreleased — PostgreSQL LKR storage replacement (2026-12-15)

- Replace the SQLite persistent LKR adapter with PostgreSQL as the sole persistent backend; retain the in-memory store.
- Add an optional `ridpy[postgres]` extra using Psycopg 3 and a read-only, one-time SQLite-to-PostgreSQL migration command that validates source checksums and target history/ledger records.
- Add PostgreSQL integration tests and a PostgreSQL 16 GitHub Actions service workflow. The migration has not been released or merged to `main`.

## RIDPy 2.0.0 — release notes (unpublished; 2026-12-13)

These notes describe the current RIDPy V2 software release candidate. Package, import, and citation metadata are aligned at 2.0.0, but no stable v2.0.0 tag, GitHub Release, or PyPI upload exists yet. RID remains an experimental research framework; software packaging does not imply scientific validation.

### Included software

- Five-module research framework: ASSE candidate ranking, SDPE evidence-linked hypothesis registry and researcher review, SFS paired future/retention evaluation, LKR versioned state with guarded updates/rollback, and CKEE descriptive scenario comparison.
- Integrated evaluator-driven pipeline with explicit discovery, validation, and commit gates.
- FLIS v2 canonical JSON/JCS result and error envelopes in Python, with finite-set kernel implementations and shared fixtures in Rust and TypeScript.
- Exact finite-set FLIS analysis and a second-order gradient/Hessian approximation with deterministic remainder bounds only under the documented caller-supplied derivative-bound assumptions.
- NumPy core and optional PyTorch MLP backends; PyTorch is not required for the core package import.
- Checksummed versioned knowledge-store implementation with guarded state updates and rollback (the current persistent backend is PostgreSQL; SQLite belongs only to the legacy import path).
- Backend-independent structural graph intervention executor and a deterministic ridge few-shot adapter for synthetic software integration.
- Reproducibility manifests, preregistration helpers, bounded-inference utilities, and package CLI tools.
- Retired GOOD-PCBA/OGB dataset adapters, loaders, tests, workflows, and entry points are not included in the V2 runtime distribution.

### Verification and release boundaries

- The package release candidate is tested on Python 3.10–3.13, with package build, wheel installation, optional GNN smoke, PyTorch backend tests, and benchmark/integration workflows.
- The structural ridge adapter is a synthetic integration fixture, not a GNN adapter, real-world experiment, or evidence of transfer improvement.
- S1–S6 are archived as NOT PROVEN / NOT PASSED; their historical evidence and limitations are preserved in `docs/research/archive/S1_S6_ARCHIVE.md`. They are not prerequisites for an experimental software release and do not support validated-research or superiority claims. General FLIS F-13 remains open outside the proved affine-logit binary-logistic subcase.
- Rust and TypeScript remain finite-set FLIS kernel prototypes, not full five-module RID implementations.
- RIDPy 2.0.0 is an experimental research framework. No superiority, production-readiness, or general safety claim is made.


## RID research v2.1.0 — 2026-12-08 (experimental research release)

This is a **research-generation label**, not a `ridpy` Python package version. The Python distribution remains `ridpy==1.0.0`; no PyPI 2.0.0 package is published by this entry.

### Validated
- Completed the corrected classical benchmark with 500 seeds in each of seven synthetic scenarios (24,500 policy rows).
- Completed the neural experiment with 500 training seeds, 200 validation seeds, and 500 held-out test seeds per scenario (3,500 train episodes, 1,400 validation episodes, 3,500 test episodes; 28,000 policy rows).
- Corrected damage/cost observation bounds and Hoeffding radii, exact no-op observations, retention-budget audit metrics, abstention reporting, and paired-seed baseline comparisons.
- Added the conditional fixed-action admission proposition and proof with explicit assumptions and limitations.
- CI validated output metadata, expected row counts, episode counts, SHA-256 checksums, and uploaded raw CSV/JSON evidence. See [the 500-seed results report](docs/research/RID_V2_1_500_SEED_RESULTS.md) and [workflow run 48035908423](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48035908423).
- Published [RID Research v2.1.0 (Experimental)](https://github.com/abeezfaulad/Recursive-Intelligence-Development/releases/tag/research-v2.1.0) with the evidence bundle attached. The dedicated release workflow passed the full Python suite (643 passed, 1 skipped), Rust tests, TypeScript conformance and package dry-run, Python build/Twine checks, clean wheel installation, and benchmark checksum verification.

### Negative findings and limitations
- Risk-adjusted-single outperformed adaptive FLIS and neural interaction-net on mean utility and coverage in both shifted scenarios. Adaptive variants had zero observed harmful admissions and retention-budget violations in those finite runs, but materially lower coverage and utility.
- Adaptive/conservative policies abstained on all seeds in five of seven stationary/no-shift scenarios. Zero violations at zero coverage is not useful adaptation.
- Risk-adjusted-single itself incurred nonzero retention-budget violations under shifts; the experiment establishes no uniformly safe winner.
- The neural scorer uses privileged simulator-derived training targets; observable-only supervision remains untested, and its predicted spread is not calibrated uncertainty.
- All results are synthetic and do not establish real-world transfer, general safety, FLIS optimality, or superiority over established AI frameworks.

### Versioning and multi-language status
- RID research v2.1.0 is distinct from the Python package semantic version. The Rust crate and TypeScript SDK remain 0.1.0 kernel prototypes implementing finite-set FLIS, not full five-module RID implementations.
- Release-candidate CI passed on Python 3.10–3.13, the Python/PyTorch test workflows, Rust workspace tests, TypeScript shared-fixture tests, npm package dry-run, package build, exact-wheel base and GNN/OGB extra installation, and the OGB/GCN-GAT/GOOD-PCBA smoke workflows. Rust and TypeScript remain finite-set FLIS kernel prototypes; do not claim complete five-module parity or publish them as full RID ports.

## Unreleased

## Unreleased — RID research v2 candidate

### Added
- Corrected synthetic-v2 policy benchmark with matched target-task discovery, validation, and query distributions and observable cost estimates.
- Adaptive FLIS selection over singleton and pair candidates, with independent validation gating.
- Optional DeepSets-style PyTorch interaction proposal scorer and a separate synthetic train/validation/test protocol.
- Conditional few-shot transfer and interaction-based theorem notes with explicit assumptions and claim boundaries.
- Initial Rust and TypeScript-typed FLIS kernel prototypes, a shared v2 specification fixture, and multi-language CI workflow.

### Research limitations
- Synthetic-v2 results are exploratory and do not establish real-world transfer or superiority over established AI systems.
- The neural scorer currently uses privileged simulator-derived training targets on disjoint training episodes; an observable-only training arm remains required.
- The neural predicted variance is not a calibrated confidence interval; retention-budget violation reporting, matched-safety baselines, risk–coverage calibration, and fresh confirmatory seeds remain outstanding.
- Rust and TypeScript implementations cover only the deterministic finite-set FLIS kernel and are not yet declared cross-language conformant or published.


## Unreleased

### Fixed
- Reject non-finite training losses, gradients, and proposed SGD parameters before committing a mini-batch in both NumPy and PyTorch MLP backends; a rejected batch leaves the model parameters unchanged.
- Reject NaN and infinite parameters when importing portable model states or loading NumPy/PyTorch checkpoints; validate all parameters before mutating the destination model and reject finite values that overflow the PyTorch target dtype.
- Replace the public-PyPI verification workflow's undeclared `packaging` dependency with Python's standard-library distribution metadata API.

### Verification
- The post-merge public-PyPI clean-install workflow passed for the core package and the `[gnn]` and `[ogb]` optional install paths.


### Added
- Added dependency-free RidgeFewShotRegressor with primal/dual Cholesky solvers and strict support/prediction validation.
- Added FewShotRegressionTask and evaluate_few_shot_regression for support-only fitting, query-only scoring, fresh estimator instances, and descriptive task-level summaries; compatible with RID NumPy and PyTorch single-output regression backends.
- Added sequential empirical-Bernstein lower/upper bounds with the same alpha-spending schedule as the Hoeffding helper, enabling variance-adaptive fresh-validation decisions under bounded independent sampling assumptions.
- Added optional `ridpy[nn]` (NumPy) and `ridpy[torch]` backends behind a common model factory and backend registry. Both provide MLP classification/regression, mini-batch SGD, prediction, evaluation, and persistence; the PyTorch adapter uses autograd and supports CPU/CUDA when available.
- Added an immutable backend-independent ModelState schema, deterministic SHA-256 fingerprints, and compatible NumPy/PyTorch parameter transfer through export_state() and load_state(). Added compute_state_flis() to evaluate exact Möbius interactions across model-state intervention coalitions from a shared starting state, with an explicit exponential-compute cap.
- Added backend registration, model training, persistence, RNG-isolation tests, an optional PyTorch CI job, a quickstart example, and AI Engine scope/limitations documentation. This remains an early MLP engine, not evidence of RID-specific learning superiority.

- Add a conditional integration test for the structural wrapper's default RID backend-registry factory, ready to run when the separate neural-engine module is merged.

- Validate both relationship identity/order and weights before applying a GINE latent-relationship gate intervention to a candidate model copy.

- Add a regression test proving that the implementation's equal-share allocation of Möbius dividends matches the direct permutation definition of the Shapley value.

- Add a preliminary prior-art/originality audit separating established Möbius/Shapley interaction mathematics, polynomial features, graph structure learning, and GNN methods from RID's candidate systems-level research hypothesis.

- Document the GINE RID relationship map's exact feature dimension, derivative, and local Lipschitz bound, with explicit limits on semantic and global guarantees.

- Add a configurable hard cap on GOOD-PCBA GINE RID structural feature width to prevent uncontrolled quadratic relationship-interaction expansion.

- Restrict the OGB MolHIV development runner to official-validation reporting; it no longer indexes or evaluates the official test partition, with a regression test guarding the holdout boundary.

- Integrate the differentiable RID relationship and pair-interaction feature map into GOOD-PCBA GINE pooled representations, with persistent latent relationship gates and bounded gate-activation candidates for fixed-dimension FLIS coalitions.

- Add bounded label-preserving GOOD-PCBA GINE model-state intervention candidates for bond-embedding and message-MLP parameters. The adapter applies interventions to fresh model copies and leaves molecular graphs/assay labels unchanged; it is not a semantic graph editor.

- Add an exact-versus-Hessian FLIS scaling audit, deterministic synthetic derivative certificate, CLI, and CI artifact. The benchmark profiles exponential coalition counts and verifies approximation errors against a supplied analytically valid third-derivative bound.

- Add discovery-tuned polynomial ridge and RBF kernel-ridge baselines to the structural-transfer simulation. Each receives a 16-configuration budget selected on discovery episodes only; validation episodes remain held out.

- Add a model-facing structural feature wrapper and bounded deterministic relationship-addition proposals. The wrapper accepts a model factory and keeps neural backends optional at core import time.


## Unreleased — RID structural learning milestone

### Added
- Immutable directed, typed, weighted relationship graphs with deterministic relationship and pairwise relationship-interaction feature construction.
- Structural add/remove/reweight interventions and a validated bridge that commits graph changes only after separate discovery and validation gates.
- Exact structural FLIS coalition evaluation from a shared immutable starting graph, with an explicit exponential evaluation cap.
- A reproducible few-shot synthetic experiment designed to test whether exact FLIS can identify useful pairs of individually weak relationships, with random, greedy, singleton-only, all-edge, polynomial-crossing, no-change, and oracle comparators.
- First 20-seed simulation artifact and report: exact FLIS recovered the designed pair in all 20 seeds; results are explicitly limited to the constructed synthetic task family.
- Optional `ridpy[structural]` NumPy extra and `rid-structural-transfer` CLI.
- Structural-learning architecture and simulation protocol documentation.

### Limitations
- The synthetic experiment has not yet been run and no performance result is claimed.
- The feature map is a simple scalar multiplicative relationship representation. The backend-neutral structural wrapper now integrates with the optional RID MLP API; this does not yet provide a general message-passing architecture.
- Candidate discovery is caller-supplied, and no real-world transfer, retention, novelty, or framework superiority is established.

## 1.0.0 — 2026-12-07 (RIDPy software release)

### Released
- Published the `ridpy` distribution as version `1.0.0` with the canonical Python import namespace `rid`.
- Created GitHub Release `v1.0.0` with the wheel and source distribution attached.
- The tag-triggered GitHub Actions workflow completed the full test suite, version-alignment checks, wheel/sdist build, Twine validation, clean wheel installation, combined `[gnn,ogb]` extra installation/CLI checks, GitHub Release creation, and PyPI Trusted Publishing upload successfully.
- The supported public API and compatibility policy are documented in `docs/architecture/API_COMPATIBILITY.md`; specialist internals and research adapters remain experimental.
- Normal installation is version-free: `python -m pip install ridpy`. Optional extras are `ridpy[gnn]` and `ridpy[ogb]`.

### Limitations
- This is a stable software/API release of an experimental research framework, not validation of the RID scientific hypothesis.
- The conditional mathematical results do not prove universal future-task transfer, deep-network stability, novelty, or superiority over established AI systems.
- The confirmatory GOOD-PCBA study, independent mathematical review, external security/reliability review, and full five-module scientific validation remain incomplete.
- The release workflow's PyPI Trusted Publishing job succeeded. A separate post-merge clean install from public PyPI subsequently passed for the core package and the GNN/OGB optional install paths.
### Additional changes included in 1.0.0

#### Added
- Model-agnostic GOOD-PCBA few-shot adaptation over full support batches and per-graph masked-loss evaluation (PR #64).
- Optional finite-sample Hoeffding bounds for bounded independent episode outcomes, with caller-declared support ranges and per-call Bonferroni allocation; normal approximation remains the default.
- Seeded numerical stress tests for FLIS Taylor remainders, ridge adaptation stability, and finite-query MSE bounds.
- Preliminary literature/originality audit covering interaction transforms, continual graph learning, few-shot stability, and scientific-discovery systems.
- Matched per-episode orchestration for no-change, seeded-random, one-step-greedy, and RID structural-selection policies, with validation-before-query callback ordering.
- Post-review research note recording cluster-bootstrap calibration diagnostics and remaining scientific gates.
- Decision explanations that check recorded candidate-gate arithmetic and rejection reasons.
- FLIS approximation structural audit that recomputes conditional Taylor remainder formulas.
- Optional fixed-reference cumulative retention ledger enforced before in-memory or SQLite-backed commits.
- Write-once run-provenance manifests recording source revision, seed, configuration/data hashes, and environment metadata.
- Tests and documentation for audit boundaries, cumulative retention assumptions, and experiment reproduction.

#### Verification and limitations
- The bounded-inference implementation, numerical stress tests, package build, and all five PR #42 CI workflows passed.
- All five PR #43 workflows passed after fixing the random-policy RNG dependency and separating no-change from RID's intervention proposal set. The runner is still a callback harness, not a real GOOD-PCBA intervention result.
- The percentile cluster-bootstrap diagnostic showed undercoverage in selected small/medium-cluster null simulations; calibrate against the actual study design before confirmatory use.
- Hoeffding coverage depends on genuinely valid deterministic outcome ranges and independent, identically distributed episodes. The API checks observed values only and does not provide sequential error control across repeated adaptive rounds.
- PR #64 merged after all six associated CI workflows passed; the adaptation helpers are software plumbing only and do not establish RID transfer benefit.
- No independent mathematical sign-off, systematic novelty review, or confirmatory real-data superiority result is claimed.

## 0.3.2a1 — 2026-12-06 (RID research alpha)

### Added
- GOOD-PCBA pinned archive preflight, masked multi-label GNN adapter, scaffold-group-preserving data loader, and CPU smoke runner.
- Write-once experiment preregistration manifests binding protocol SHA-256 to a full Git revision.
- Finite-query MSE stability inequality and numerical checker for the ridge-readout setting.
- Independent mathematical review packet with assumptions, proof checkpoints, counterexamples, and review requirements.
- Engineering threat model documenting security boundaries and residual risks.
- Clean public PyPI installation workflow and package/release version-alignment checks.

### Changed
- Harden SQLite persistence with strict JSON state validation, a configurable 64 MiB default state limit, checksum verification, transactional rollback, and backup-path protection.
- Protect SDPE review state from external mutation and preserve observed/simulated provenance in CKEE comparisons.
- Improve GOOD-PCBA evaluation loss aggregation by weighting observed labels rather than averaging batch means.
- Skip all-missing GOOD-PCBA training batches so weight decay cannot update a model without observed labels.
- Revalidate GOOD-PCBA scaffold-group IDs and full discovery/validation index coverage at the loader boundary; remove extracted graph tensors from workflow artifacts after processing.
- Require all eight non-empty study-protocol sections before freezing a preregistration manifest.

### Verification and limitations
- Core test, package build, optional GNN, OGB MolHIV, and GOOD-PCBA adapter CI workflows passed on the relevant merged changes.
- GOOD-PCBA pinned-data CPU smoke completed for one epoch on small train/discovery/validation subsets; it is not a benchmark or confirmatory result.
- Public PyPI 0.3.1a1 base install and OGB extra passed; its published GNN extra predates the newly required scikit-learn dependency. The candidate wheel is being tested with both GNN and OGB extras in a clean CPU environment.
- No confirmatory multi-seed RID-versus-baseline experiment, independent mathematical review, external security review, or claim of superiority is included.

## 0.3.1a1 — 2026-12-06 (RID pre-release)

### Changed
- Restore RID as the framework name and `rid` as the canonical Python import namespace.
- Use `ridpy` as the PyPI distribution name; retain the previously published `relavect` project as a separate historical distribution.
- Align package metadata, public imports, CLI entry points, and repository links with the RID identity.
- Add tag-triggered release automation for verified source and wheel distributions, GitHub Releases, and PyPI Trusted Publishing.

### Verification
- Main-branch RID tests and benchmark workflow passed.
- Package build, Twine metadata validation, and isolated wheel installation passed.
- Optional GCN/GAT and OGB MolHIV workflows passed; the OGB run was a one-seed/one-epoch pipeline smoke test only.
- No claim of scientific superiority or confirmatory real-data performance is made.

## 0.3.0a1 — 2026-12-06 (historical RELAVECT distribution)

This release was published under the separate PyPI project name `relavect`. Its source history and artifacts remain unchanged.

### Added
- Optional two-layer GCN/GAT graph-classification laboratory using PyTorch Geometric.
- Synthetic few-shot experiment runner with separated discovery, validation, retention, and final-query sets.
- OGB ogbg-molhiv scaffold-split experiment adapter with categorical atom/bond embeddings, ROC-AUC reporting, and untouched official test evaluation after the decision.
- Stratified internal train-split partitioning tests.
- Python console commands for the research benchmarks.
- Build, package verification, tag-triggered GitHub release, and optional PyPI Trusted Publishing workflow.

### Notes and limitations
- The OGB adapter is code, not a completed real-data result until its manual workflow is run and artifacts reviewed.
- The internal discovery/validation/retention partitions are stratified random subsets of the official training split, not mutually scaffold-disjoint. The official validation and test splits remain separate.
- Edge thinning is a narrow training-time structural regularizer, not a complete implementation of RID's five-module architecture.
- No claim of superiority over GCN, GAT, PyTorch Geometric, or other AI systems is made.
- The package is pre-alpha and APIs may change.
