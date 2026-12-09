# RID validation and release gates

> **Current dataset-policy override (2026-12-09):** OGB MolHIV and GOOD-PCBA are
> retired from current RID research and release validation because source-specific
> rights are not cleared. Their historical preflight/smoke results below are
> retained solely as historical engineering records. All dataset-specific source
> adapters, loaders, runners, tests, workflows, and obsolete trigger files have
> been removed from the active RID package tree; only historical reports and Git
> history remain. Do not restore, run, redistribute, or reuse these datasets or
> their derived artifacts for new RID experiments.

**Status:** research plan; not evidence of completed validation  
**Applies to:** RID research framework, all five modules, and v1.0 release decisions

This document defines the evidence required before RID can be described as a validated research framework. A checklist item is complete only when its artifact, test, or independent review is linked and reproducible. A passing software test does not establish scientific validity.

## 1. Claims policy

Use these labels in papers, documentation, demos, and release notes:

- **Implemented:** code exists and is covered by tests.
- **Verified in a stated experiment:** the exact protocol ran and the artifact is retained.
- **Mathematically proved under assumptions:** a proof is written, assumptions are explicit, and the proof has been checked.
- **Independently reviewed:** a reviewer who did not author the result has documented their review.
- **Hypothesis:** plausible but not yet established.
- **Not tested:** no adequate evidence exists.

Never infer that RID improves general intelligence, is novel, is safe in all contexts, or outperforms established systems from synthetic tests or a successful CI run.

## 2. Research question and primary estimand

Primary question:

> Does a RID-governed structural intervention improve few-shot performance on previously unseen tasks, relative to a matched non-evolving learner, while keeping degradation on a predeclared retention task set within a fixed tolerance?

For each independent task episode i, define paired query-loss difference:

D_i = L_query(RID_i) - L_query(control_i).

Negative values favor RID. Define retention degradation as:

R_i = L_old_after_i - L_old_before_i.

Predeclare the primary estimand, task population, aggregation method, retention tolerance, and uncertainty procedure before the final test. Report per-task-family effects as well as the aggregate; do not let an easy or dominant dataset hide failures on another family.

## 3. Experimental design

### 3.1 Development and final test separation

- Split by graph, source, time, or entity—not merely random rows—where leakage is possible.
- Keep development tasks and final test tasks disjoint.
- Tune thresholds, architectures, and hyperparameters only on development data.
- Freeze code, configuration, seeds, and analysis before opening final test results.
- Run the final test once for confirmatory claims. Any subsequent tuning creates a new exploratory cycle and requires a new untouched test set.
- Record dataset versions, licenses, preprocessing, exclusions, random seeds, software versions, hardware, and commit SHA.

### 3.2 Required baselines

At minimum compare matched parameter/data budgets against:

1. No structural change / frozen learner.
2. Ordinary gradient-based adaptation without RID selection.
3. Greedy structural selection.
4. Random structural selection.
5. The same GNN architecture with structural evolution disabled.
6. RID with each decision gate ablated individually.

Where applicable include established GCN, GAT, GraphSAGE, and a non-graph baseline. Ensure every method receives the same support/query split, feature information, tuning budget, and compute budget. Report parameter count, training time, inference time, and memory.

### 3.3 Datasets and task families

Use at least two independently sourced public graph datasets with documented licenses and a task split that tests transfer rather than memorization. Include at least two distinct shift families (for example temporal shift and graph/domain shift). Synthetic generators remain useful for controlled falsification but cannot substitute for real-data evaluation.

Do not download or redistribute datasets until their terms, privacy constraints, and provenance are checked. Store dataset preparation scripts and dataset identifiers; do not commit restricted raw data.

### 3.4 Few-shot protocol

Predeclare support sizes (including genuinely small support sets), query size, number of episodes, adaptation steps, early stopping, regularization, and initialization. Use identical episodes across paired methods. Query labels must never influence adaptation, threshold selection, or structural proposal generation.

## 4. Statistical analysis

- Use paired episode-level comparisons because methods share task episodes.
- Report effect sizes and confidence intervals, not only p-values or point estimates.
- Account for clustering by graph, source, or task family; episodes from one graph are not automatically independent.
- Use a predeclared multiplicity correction for multiple primary comparisons and module ablations.
- Check interval coverage and decision calibration with simulation before relying on normal approximations.
- For heavy-tailed or clustered outcomes, use an appropriate cluster bootstrap or robust method, with the resampling unit stated.
- Report all runs, exclusions, failures, abstentions, and negative outcomes.
- Report both performance conditional on making a change and unconditional performance including abstentions.

A low false-admission rate achieved by never accepting candidates is not a useful success. Report coverage/acceptance rate alongside false-admission and retention violation rates.

## 5. Decision-policy acceptance criteria

A candidate structural change may be committed only when all required gates pass:

1. Proposal is valid, bounded, and provenance-tracked.
2. Discovery and validation evidence are independent.
3. The lower confidence bound on predeclared net future-task utility is positive.
4. The upper confidence bound on retention damage is within the declared budget.
5. Shift/OOD conditions are within the validated operating envelope; otherwise abstain.
6. The change is reversible, versioned, and auditable.
7. Human approval is required for high-impact, irreversible, privacy-sensitive, or externally consequential changes.

The policy must be assessed on both safety and usefulness. Predeclare a minimum useful acceptance/coverage rate; otherwise an always-abstain policy can trivially appear safe.

## 6. Mathematical review gates

For every theorem:

- Define spaces, norms, dimensions, random variables, and quantifiers.
- State every boundedness, smoothness, independence, convexity, and sampling assumption.
- Check edge cases and degenerate parameter values.
- Separate deterministic stability from statistical generalization.
- Provide counterexamples showing why each important assumption is needed.
- Verify that the implementation measures the mathematical quantities used by the theorem.
- Obtain an independent proof review before publication claims.

The current few-shot theorem is a conditional stability result for regularized linear readout adaptation. It does not prove query generalization, deep-GNN stability, RID utility, or novelty.

## 7. Five-module completion criteria

| Module | Required evidence before calling it validated |
|---|---|
| ASSE | Candidate proposals are typed, bounded, scored against explicit objectives, and cannot bypass commit gates |
| SDPE | Hypotheses carry source/evidence provenance, uncertainty, falsification criteria, and human review status |
| SFS | Simulations are calibrated against held-out outcomes and expose model uncertainty and shift limitations |
| LKR | Atomic versioning, integrity checks, rollback, backup/restore, concurrent-writer behavior, and crash/fault-injection tests |
| CKEE | Counterfactual comparisons state assumptions, distinguish observed from simulated outcomes, and are tested for leakage |

Integration criterion: all modules exchange a documented common state/proposal/evidence schema, preserve provenance, and route mutations through one guarded commit path. Module names or callable interfaces alone do not satisfy this criterion.

## 8. Software and security release gates

- Supported Python versions and dependency ranges tested in clean environments.
- Static analysis, formatting, unit tests, integration tests, and reproducible benchmark smoke tests pass.
- SQLite concurrency and crash recovery tested with fault injection; backup restoration verified.
- Input sizes, compute budgets, timeouts, and memory limits are enforced.
- No arbitrary candidate payload execution.
- Secrets and private datasets are excluded from logs and artifacts.
- Dependency and license review completed.
- Threat model covers malicious proposals, corrupted state, data poisoning, prompt injection in evidence sources, privilege escalation, and rollback bypass.
- Human shutdown and recovery procedures documented and tested.
- API and persistence formats versioned.

A checklist is not a security certification. A qualified external security review is required before production deployment.

## 9. v1.0 release gates

RID may be called a **validated research framework v1.0** only when all are true:

- The mathematical review is independently documented.
- The confirmatory real-data benchmark is completed on untouched tasks.
- RID demonstrates a predeclared, practically meaningful improvement over matched baselines, with uncertainty intervals supporting the claim.
- Retention violations remain within the predeclared tolerance.
- The decision policy has nontrivial useful coverage and calibrated uncertainty.
- All five modules pass their independent and integration criteria.
- Persistence, rollback, fault recovery, and security gates are completed.
- The exact release commit, configs, dataset versions, benchmark artifacts, and environment are archived.
- Limitations and negative results are published alongside positive results.

If any scientific gate fails, release as a research prototype with the failed gate clearly stated—not as a validated v1.0.

## 10. Current state as of 2026-12-06

Verified repository evidence:

- Exact finite-set FLIS analysis with Möbius inversion and order-variance support.
- A second-order gradient/Hessian FLIS approximation with a deterministic
  truncation bound, conditional on a caller-supplied uniform third-derivative
  operator-norm bound over the full intervention cube. The code does not
  estimate derivatives or certify that bound.
- A conditional few-shot stability theorem for ridge-regularized linear
  readout adaptation, plus a 200-task numerical consistency audit. The audit
  found no bound violations under its assumptions; it is not a proof of
  generalization or utility.
- A synthetic policy benchmark whose conservative policy abstained frequently
  and did not outperform the no-change baseline on average.
- A one-layer message-passing/ridge-readout experiment with 200 generated
  task runs comparing continuous and discrete graph representations.
- An optional two-layer GCN/GAT synthetic few-shot lab with separated support,
  discovery, validation, retention, and final-query sets. Its CI workflow passed;
  it is synthetic software/protocol evidence, not real-data validation.
- (Historical only; now disabled) An OGB MolHIV adapter and a one-seed/one-epoch
  pipeline smoke run. This was not a confirmatory performance experiment.
  OGB data use is not approved in the current candidate.
- A two-stage discovery/validation API with tests confirmed in CI. It requires
  the caller to supply genuinely independent task episodes.
- A SQLite WAL persistence adapter with checksums, versioning, backup, and
  rollback, plus automated tests for concurrent writers, injected transaction
  failure, and process-exit recovery.
- (Historical only; now disabled) A GOOD-PCBA scaffold/covariate audit,
  pinned-archive metadata preflight, masked multi-label GNN adapter, and
  one-epoch CPU smoke. These artifacts are retained for provenance only.
  GOOD-PCBA is retired because 128 source-specific assay terms remain
  unresolved; no further data loading or experiments are permitted.
- RID 0.3.1a1 was published through PyPI Trusted Publishing. A clean Python 3.11
  virtual-environment install from public PyPI, core import, and `rid-benchmark
  --help` passed. The then-published `[ogb]` extra passed its historical install check; that
  does not clear dataset rights. The current V2 candidate does not expose an
  `[ogb]` extra or OGB runner.
- Main-branch benchmark/test and package-build workflows passed at commit
  `b5894b5e`: [tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47637828470)
  and [package build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47637828495).

Not yet established:

- A completed study-specific preregistration frozen against a code revision, and a multi-seed confirmatory experiment on an untouched real-data test set. A write-once SHA-256/revision manifest helper now exists, but the study template remains unfilled.
- A second-dataset confirmatory experiment; GOOD-PCBA adapter and smoke infrastructure now exist, but GOOD-PCBA remains molecular and is not cross-domain replication.
- A practical RID performance advantage over matched baselines.
- Generalization of the stability theorem to deep/nonconvex GNNs or arbitrary
  future-task distributions.
- Independent mathematical review or a defensible novelty assessment.
- Independent validation of all five modules against their completion criteria.
- Automatic estimation or certification of the third-derivative bound required
  by the FLIS Taylor approximation.
- Production database operations, external security/reliability review, or
  clean public PyPI verification of the new 0.3.2a1 candidate and its GNN extra.

This status is a dated snapshot. Update it only when the supporting artifact,
test, proof, or independent review is available. A passing software test does
not establish scientific validity.

## 11. Optional GCN/GAT laboratory status update

The optional two-layer graph-level GCN/GAT laboratory is implemented and its
manual/PR CI workflow has passed. It uses synthetic graphs, support-only model
training, separate discovery and validation collections, separate retention
collections for each decision stage, an untouched final-query set, and a
bounded edge-thinning intervention routed through RID's validated API.

The laboratory is not a real-data benchmark. The MolHIV adapter is a separate
real-data pipeline smoke path, and its one-seed/one-epoch run does not establish
performance. GOOD-PCBA has passed a one-epoch static-GNN CPU smoke, but has not
yet been run through RID's structural-evolution decision pipeline. Real public
graph validation, license review, group-aware few-shot task adaptation, and
independent confirmatory runs remain outstanding.


## 12. GOOD-PCBA implementation and research-process updates

- PR #19 merged the masked multi-label GNN adapter, masked BCE loss, task-wise
  average precision, and focused tests.
- PR #20 merged the split-preserving GOOD-PCBA loader, train/discovery/validation
  data loaders, CPU smoke runner, and manual workflow. The loader deliberately
  never opens the official OOD test file.
- The pinned GOOD-PCBA metadata preflight succeeded earlier. Its result is
  metadata/split-integrity evidence, not a model experiment.
- The adapter, loader, and core package workflows passed CI. The pinned-data
  CPU smoke passed on run 47642110528 and was repeated on run 47643303672 after
  artifact cleanup. No GOOD-PCBA model performance advantage is claimed.
- PR #21 hardened SQLite persistence: non-finite JSON is rejected, current
  checksums are verified before commits, rollback is transactional and checks
  its target, and integrity verification checks root/parent links, state shape,
  checksums, and the current-version pointer. Automated CI passed before merge.
- A preregistration freeze helper was added. It binds a completed protocol to
  a full Git revision and SHA-256 digest and refuses overwrite. Its final-test
  unopened field is an author attestation, not technical proof.
- PR #22 merged defensive-copy isolation for SDPE hypotheses and observed
  versus simulated provenance for CKEE comparisons.
- PR #23 merged a finite-query MSE stability inequality and numerical checker;
  it remains a deterministic finite-query result, not a population guarantee.
- PR #24 merged the mathematical independent-review packet. External review
  itself remains pending.
- PR #25 merged SQLite state-size limits, strict nested JSON-key validation,
  backup-path protection, and an engineering threat model.
- PR #28 merged the all-missing-label training guard so weight decay cannot
  update parameters when no labels are observed.
- PR #32 merged loader-boundary checks for actual scaffold IDs, train/OOD-
  validation disjointness, and complete discovery/validation index coverage;
  the updated CPU smoke passed on run 47644978583.
- PR #33 merged stricter preregistration freezing: all eight sections must be
  present and non-empty, and placeholders remain prohibited.
- A completed study-specific preregistration, matched multi-seed RID baselines,
  external mathematical review, full independent module validation, and
  production security/reliability review remain open.


## 13. Public PyPI installation check

The manual clean-install workflow completed successfully on 2026-12-06:
[workflow run 47642065192](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47642065192).
It created an isolated Python 3.11 virtual environment, installed the published
`ridpy==0.3.1a1` wheel from public PyPI, imported `rid` and `RIDFramework`,
and ran `rid-benchmark --help`. This verifies the published core package. The historical public `[ogb]` extra also passed an install check (not a data
rights review); it is not supported by the current V2 candidate. The published
`[gnn]` extra installed the graph stack but failed because
0.3.1a1 does not declare scikit-learn, which the new GOOD-PCBA adapter requires.
The 0.3.2a1 candidate adds that dependency; its built wheel is being checked in
CI before any publication.


## 14. GOOD-PCBA CPU smoke result

The pinned GOOD-PCBA CPU smoke workflow completed successfully multiple times. The latest run after loader-level scaffold-group revalidation is [47644978583](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47644978583).
It used seed 2026, one epoch, batch size 32, 256 training graphs, 128
discovery graphs, 128 validation graphs, 9 input channels, and 128 label tasks.
Training loss was 0.6541. Discovery macro AP was 0.1551 (60 evaluable tasks);
validation macro AP was 0.1214 (46 evaluable tasks).

This is a data/model execution smoke test only. It does not compare against
baselines, exercise a RID-selected structural change, establish performance,
or use the official OOD test split. The test split's metadata was inspected by
the preflight to verify group separation, but it was not used for model
training, selection, or evaluation. The loader does not open the official
OOD test file. The latest smoke artifact explicitly records 83,440 training
scaffold groups, 9,796 OOD-validation groups, 4,898 discovery groups, and 4,898
validation groups; the discovery/validation indices and group IDs were checked
again at the loader boundary. The preflight inspected OOD-test metadata only.

The first workflow attempt failed because a push-triggered run passed an empty
seed input. The workflow now defaults push-triggered runs to seed 2026. The
successful run's artifact included extracted processed tensors; workflow
definitions have since been hardened to remove those tensors before artifact
upload. The existing successful artifact expires after 30 days.


## 15. Public PyPI optional-extra audit

Workflow run [47642681350](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47642681350)
verified the published `ridpy==0.3.1a1` base install and OGB extra in isolated
Python 3.11 environments. The GNN extra installed PyTorch/PyG but failed its
adapter dependency check because 0.3.1a1 predates the `scikit-learn`
requirement added for GOOD-PCBA. The 0.3.2a1 candidate wheel metadata includes
`scikit-learn>=1.3`; package CI now installs the built wheel with both GNN and
OGB extras in a CPU environment. The candidate remains unpublished pending
CI and owner approval.
