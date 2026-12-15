# RID five-module architecture and integration audit

**Audit baseline:** main at 2db2a9bb1e6d8be157bf7755321cd3497c47bbe850d0e6dc4662e9cca36c551e  
**Audit branch:** audit/rid-five-module-integration-2026-12-09  
**Scope:** ASSE, SDPE, SFS, LKR, CKEE, their shared coordinator and conformance boundaries.  
**Explicit exclusions:** FLIS mathematics and the S1 evaluation protocol are not changed.

## Current storage backend supersession — 15 December 2026

The SQLite persistent adapter described in this historical audit has been retired. Current persistent LKR storage is `PostgresKnowledgeStore`; the in-memory `VersionedKnowledgeStore` remains supported. The PostgreSQL adapter retains version history, rollback pointers, canonical JSON state, SHA-256 checksums, and the sequential-validation ledger under PostgreSQL transactions and row locks. Existing SQLite LKR databases are imported through the read-only `rid-migrate-sqlite-to-postgres` utility. The older SQLite-specific implementation and stress-test descriptions below are historical evidence, not current runtime instructions. See [PostgreSQL LKR storage](LKR_POSTGRESQL_STORAGE.md).

## 1. Executive assessment

The repository already contains all five named packages and a working, evaluator-driven workflow. The implementation is not five empty placeholders. The principal integration gaps were inconsistent storage contracts, a mutable snapshot escaping from the in-memory knowledge store, an evidence registry that allowed post-review evidence mutation, and weakly documented module boundaries.

This audit adds a shared LKR protocol, aligns the in-memory store's snapshot and invalid-input behaviour with the SQLite adapter, freezes evidence references once a hypothesis has been reviewed, validates CKEE utility inputs, adds common conformance fixtures/tests, and adds a descriptive integration-overhead benchmark.

The result is a **coordinated research workflow**, not an autonomous learning system and not a scientifically validated five-module intelligence architecture.

## 2. Five-module architecture map

### Responsibilities and current implementation

| Module | Exact responsibility | Inputs | Outputs | Implementation status |
|---|---|---|---|---|
| **SDPE** | Register a structural hypothesis with evidence references and record an explicit researcher review decision. It does not decide whether evidence is true. | Hypothesis ID, statement, evidence-reference sequence; review decision and non-empty note. | Defensive Hypothesis snapshots with proposed, supported, or rejected status. | Implemented in rid.sdpe.registry; evidence references are caller-supplied provenance pointers. Post-review mutation is now rejected. |
| **SFS** | Evaluate a candidate from paired future-gain and old-task-damage observations, using the configured confidence-bound method and retention budget. | Candidate; future_gains; old_task_damages; retention and confidence settings. | CandidateEvaluation containing estimates, bounds, net gain, acceptance and rejection reasons. | Implemented by rid.core.evaluation and exposed through the SFS package facade. It is an evaluator, not a task learner or candidate generator. |
| **ASSE** | Order candidate evaluations so accepted candidates precede rejected candidates, then rank by conservative net gain. | Iterable of CandidateEvaluation. | Stable sorted list of evaluations. | Implemented in rid.asse.selection; ranking is deliberately small and deterministic. It does not generate candidates or establish their scientific merit. |
| **LKR** | Store accepted knowledge-state patches as versioned snapshots and support history inspection and rollback. | Initial mapping; accepted CandidateEvaluation; mapping patch; version identifier for rollback. | KnowledgeVersion snapshots, history, and current-version pointer. | Implemented by in-memory and SQLite stores. A common structural protocol now describes the required contract. SQLite adds JSON serialization, checksums and transactional durability. |
| **CKEE** | Compare two measured or simulated scenario utilities while retaining observed/simulated provenance and explicitly avoiding causal interpretation. | Two ScenarioOutcome values. | ScenarioComparison with the descriptive utility difference and provenance flags. | Implemented as a separate descriptive operation. It is not a candidate-acceptance gate and is not called by the main learning loop. |

### Actual information flow

    Candidate + Hypothesis + evidence references
                      |
                      v
                 SDPE registry
                      |
           explicit researcher review
                      |
                 supported?
                      |
                      v
              RIDPipeline / RIDFramework
                      |
           discovery evaluator callback
                      |
                      v
              SFS: candidate evaluation
                      |
                      v
              ASSE: candidate ranking
                      |
              selected accepted candidate
                      |
                      v
           independent validation callback
                      |
                      v
              SFS: validation evaluation
                      |
               validation accepted?
                      |
                      v
                  LKR commit
                      |
                      v
           new version / rollback history

      CKEE: separate descriptive comparison of two scenarios
      FLIS: separate interaction-analysis utility; not an acceptance module

The executable path is RIDPipeline.run_validated -> RIDFramework.evaluate_and_apply_validated -> SFS evaluation -> ASSE ranking -> SFS validation -> LKR commit. SDPE is the review gate in front of this path. CKEE is a separate comparison API by design.

### Module interface contracts

**SDPE**

- HypothesisRegistry.add(Hypothesis) -> None
- attach_evidence(hypothesis_id, reference) -> None
- review(hypothesis_id, accepted=bool, note=str) -> Hypothesis
- list() -> tuple of Hypothesis snapshots
- New hypotheses must start proposed. Reference collections must be sequences, not a single string accidentally interpreted as one reference per character. Evidence cannot be attached or changed after review; create a new hypothesis ID for a changed evidence basis.

**SFS**

- evaluate_candidate(candidate, future_gain_samples, old_task_damage_samples, ...) -> CandidateEvaluation
- Each outcome vector requires at least two finite observations. Future-gain and retention-damage vectors may have different lengths because they represent different partitions.
- The evaluator result mapping consumed by the coordinator has the exact required keys future_gains and old_task_damages.
- The normal method is an approximation. Hoeffding bounds require valid caller-declared deterministic ranges and independent, identically distributed observations. The code checks observed values against declared ranges; it cannot establish the assumptions.

**ASSE**

- rank_candidates(evaluations) -> list of CandidateEvaluation
- Accepted candidates sort before rejected candidates; conservative net gain determines order within each group. Python's stable sort preserves input order for exact ties.
- The function does not validate evaluator assumptions, alter scores, or choose an intervention independently of SFS output.

**LKR**

The new KnowledgeStoreProtocol specifies:

- current -> KnowledgeVersion
- history -> tuple of KnowledgeVersion
- apply_transaction(evaluation, patch_factory, *, expected_version=None) -> KnowledgeVersion
- apply(evaluation, patch, *, expected_version=None) -> KnowledgeVersion
- rollback(version) -> KnowledgeVersion

Both implementations must reject an unaccepted evaluation, return defensive state snapshots, preserve prior versions, and reject invalid patch, version-guard, or rollback inputs. `apply_transaction` builds a derived patch from a defensive current-state snapshot while holding the in-memory lock or SQLite write transaction; `expected_version` rejects an evaluation if another commit changed the state after evaluation began. The callback must be side-effect-free because external effects cannot be rolled back. Fixed-patch `apply` delegates to the same guarded transaction path. The protocol describes the common behavioural surface; storage-specific guarantees are intentionally not conflated. In-memory storage accepts Python state values; SQLite requires JSON-serializable state with string mapping keys and finite JSON numbers.

**CKEE**

- ScenarioOutcome(scenario_id, description, measured_utility, is_observed=False)
- compare_scenarios(baseline, alternative) -> ScenarioComparison
- Utility must be a finite real number; boolean and string values are not valid measurements.
- The returned difference is descriptive. A mixed observed/simulated comparison is explicitly labelled and is never represented as a causal effect.

## 3. Module-by-module audit

### SDPE — hypothesis and evidence registry

**Present:** Defensive copying on insertion and listing; unique IDs; required statement; explicit proposed status; non-empty references for accepted review; a required review note.

**Defects addressed:** A bare string previously passed the generic iterable conversion and could be stored as character-wise evidence references. The registry also allowed new evidence to be appended after a hypothesis had already been marked supported or rejected. Both behaviours are now rejected.

**Remaining limitations:** Reference strings are not resolved, opened, hashed, or verified. A reviewer note records a decision but does not authenticate the reviewer or provide a tamper-evident review log. Human review is a governance gate, not an automated truth detector.

### SFS — sample-based future/retention evaluation

**Present:** Shared evaluation code supports normal-approximation and bounded Hoeffding one-sided bounds, cost-adjusted conservative net gain, a retention budget, and rejection reasons. The separate future and old-task vectors can have distinct sample counts.

**Architecture note:** SFS is presently a package facade over rid.core.evaluation, rather than a separate large implementation. This is useful centralization, not duplicated code. The coordinator now imports the evaluation interface through SFS so the module boundary is real in the main execution path.

**Remaining limitations:** SFS does not create tasks, train the downstream model, check discovery/validation disjointness, detect query leakage, or verify distributional assumptions. It evaluates the samples supplied by the application.

### ASSE — ranking

**Present:** A deterministic ranking function over the shared CandidateEvaluation result type. It prioritizes accepted candidates and conservative net gain.

**Missing by design:** Semantic candidate generation, confidence estimation, candidate evaluation, and automatic truth/utility decisions. These belong elsewhere or remain caller responsibilities.

**Assessment:** The implementation matches its narrow responsibility. Expanding ASSE into another evaluator would duplicate SFS.

### LKR — versioned state

**Present:** In-memory version history and rollback; SQLite WAL mode, full synchronous commits, transactional writes, checksums, integrity verification, size limits, and backup support.

**Defects addressed:** The in-memory apply method previously returned the internal KnowledgeVersion object. Because its state mapping was mutable, a caller could mutate the returned value and corrupt the store's history. It now returns the same defensive snapshot shape as the SQLite adapter. The coordinator previously derived candidate and cumulative-retention patches before the store write, allowing a concurrent commit to make that patch stale. The coordinator now uses `apply_transaction` with an expected-version guard so patch construction, retention-ledger update, and append occur atomically against the locked/transactional snapshot.

**Conformance improvements:** Both backends now reject non-evaluation inputs, non-mapping patches, and boolean rollback versions. A runtime-checkable KnowledgeStoreProtocol is exported from rid.lkr and the root API and is used as the coordinator's store type contract.

**Remaining limitations:** SQLite is a local persistence backend, not a distributed consensus or multi-host transaction system. Checksums detect accidental corruption but are not an adversarial integrity mechanism. The generic coordinator still relies on application-supplied patches and optional commit transforms.

### CKEE — scenario comparison

**Present:** Observed/simulated provenance flags, finite utility comparison, and explicit non-causal interpretation.

**Defect addressed:** Non-numeric strings previously reached math.isfinite and raised an incidental TypeError; booleans were also accepted as numeric utilities. The constructor now requires a finite real measurement and normalizes it to float.

**Remaining limitation:** CKEE is architecturally adjacent to, not inside, the candidate selection/commit loop. Its output is not consumed by ASSE or SFS. That separation is appropriate unless a future preregistered causal-analysis module is designed; wiring descriptive differences into an acceptance decision would be an invalid assumption.

## 4. Dependency and circular-dependency audit

### Observed dependency direction

    rid.core.evaluation
       ^       ^       ^
       |       |       |
      SFS     ASSE    LKR
       \       |       /
        \      |      /
            RIDFramework
                  ^
                  |
              RIDPipeline
              /       \
            SDPE      CKEE

    FLIS utilities -> rid.core.flis (separate analysis path)

- ASSE, SFS and LKR share the canonical evaluation datatypes from rid.core.evaluation.
- SFS and ASSE do not import one another.
- SDPE and CKEE are independent leaf packages.
- RIDFramework coordinates SFS evaluation, ASSE ranking, and LKR commits.
- RIDPipeline adds SDPE review gating and exposes CKEE scenario comparison.
- FLIS is not a sixth workflow gate and is not made a dependency of any of the five packages in this audit.

**Circular dependency finding:** No circular dependency was found in the inspected production imports. The dependency direction is acyclic. The common LKR protocol makes the storage seam explicit instead of making the coordinator depend on an assumed concrete backend.

## 5. Duplication, incomplete interfaces and invalid assumptions

| Finding | Severity | Consequence | Disposition |
|---|---|---|---|
| SFS re-exports the canonical evaluator rather than duplicating it. | Low | It can look like a placeholder, but the shared implementation is intentional. | Kept centralized; coordinator now imports through SFS. |
| LKR backends had no explicit common protocol. | Medium | A custom store could satisfy the coordinator accidentally without a declared contract. | Added KnowledgeStoreProtocol. |
| In-memory LKR returned a live commit object. | High | Caller mutation could alter stored history. | Fixed; defensive snapshot returned and tested. |
| SDPE accepted a string as a sequence of evidence references. | Medium | Evidence could be silently split into characters. | Fixed; rejects strings and bytes. |
| SDPE allowed evidence changes after review. | High | Review status could refer to a stale evidence set. | Fixed; reviewed evidence is immutable through registry operations. |
| CKEE accepted booleans and produced incidental errors for strings. | Medium | Malformed measurements could pass or fail inconsistently. | Fixed; finite real-number contract. |
| Evaluator callback result is an untyped mapping. | Medium | Missing or mistyped keys fail at runtime rather than a dedicated schema boundary. | Documented blocker; changing the evaluator schema is deferred to avoid changing S1 protocol. |
| Evidence references are not resolved or content-verified. | High | A reference is provenance metadata, not proof. | Explicit limitation; external evidence resolver/review log still needed. |
| CKEE output is not fed into proposal acceptance. | Low | No closed-loop causal inference. | Kept separate; descriptive comparison must not be treated as causal proof. |
| Structural graph/intervention helpers exist in more than one area of the package. | Medium | Similar names and separate representations may confuse adapters. | Documented for a future consolidation audit; no graph or FLIS redesign here. |
| Five-module functionality is not scientific validation. | Critical | Passing software tests cannot substantiate transfer, causality or superiority. | Claim boundary retained in the research documentation. |

## 6. Integration improvements and conformance tests

Changes on this branch:

1. Added rid.lkr.protocol.KnowledgeStoreProtocol, exported from rid.lkr and the root public API.
2. Made the in-memory LKR store return defensive snapshots after commits, validate the initial state and patch mapping types, validate rollback version types, and align invalid-input behaviour with SQLite.
3. Added corresponding SQLite input guards for evaluation, patch, initial-state, and rollback types.
4. Made SDPE reject string/byte evidence collections and prevent evidence mutation after review.
5. Made CKEE require finite real-valued utilities and reject booleans.
6. Routed the coordinator's evaluator import through the SFS interface.
7. Added a common JSON fixture and tests that run the five-module pipeline against both LKR backends, exercise ranking and evaluation, check evidence-review gating, verify defensive store snapshots, and check CKEE provenance/non-causal labelling.
8. Added a branch-scoped GitHub Actions workflow to run the complete test suite and the integration-overhead measurement without changing the repository's shared release workflows.

## 7. Integration overhead measurement

benchmarks/five_module_integration.py compares:

- a direct validated RIDFramework execution; and
- the full RIDPipeline execution, including SDPE registration and explicit review in addition to the same SFS, ASSE, and LKR work.

It measures CKEE separately because scenario comparison is an optional side operation, not a stage in candidate acceptance. The script reports median and p95 nanoseconds plus the incremental median and percentage overhead. It intentionally sets no timing threshold: these measurements are environment-dependent and descriptive, not a performance claim.

The dedicated audit workflow completed successfully on 2026-12-09 (run 48269706902), and its artifact reports the following for 20 warm-up runs and 300 measured iterations:

| Path | Median | p95 |
|---|---:|---:|
| Direct validated RIDFramework | 95.533 µs | 109.220 µs |
| RIDPipeline with SDPE registration/review + SFS/ASSE/LKR | 126.413 µs | 143.871 µs |
| CKEE descriptive comparison (separate path) | 2.537 µs | 2.724 µs |

The pipeline wrapper's incremental median was 30.880 µs, or 32.32% relative to the direct validated engine path. This is one CI-runner microbenchmark with small fixed synthetic samples and no repeated independent machine/run replicates. It is a reproducible code-path measurement, not a broad throughput benchmark or a claim that the architecture is efficient at realistic graph/model scale. The JSON artifact is attached to the workflow run and remains the canonical raw measurement.

## 8. Scientific correspondence and validation boundary

| Software capability | What it supports | What it does not establish |
|---|---|---|
| SDPE evidence registry and human review | Traceable hypothesis metadata and an explicit review gate. | That a referenced source is valid, that the hypothesis is true, or that review is independent. |
| SFS statistical gate | A decision conditional on supplied samples and the selected bound assumptions. | That future-task samples are representative, independent, leakage-free, or generalizable. |
| ASSE ranking | Deterministic ordering of the SFS reports. | That the highest-ranked candidate is scientifically correct or globally optimal. |
| LKR versioned commit | Reversible, inspectable state history and local transactional persistence. | That a committed state is better, safe in every host application, or correct. |
| CKEE scenario comparison | Descriptive utility deltas with observed/simulated labels. | A counterfactual causal effect without an appropriate identification design. |

The architecture documents describe a conditional few-shot stability result for regularized linear-readout adaptation. That theorem is conditional on its assumptions; the software integration does not extend it to deep GNNs, query generalization, universal transfer, or RID superiority. The structural feature map remains a modeling choice, not a causal relationship claim. Synthetic tests validate code paths, not the scientific hypothesis.

A functioning module is therefore a statement about implemented interfaces and tested software behaviour. A scientifically validated module would additionally require independent mathematical review, preregistered experiments, representative real-data evaluation, strong matched baselines, and reproducible results. Those requirements remain outside this integration audit.

## 9. Blockers and next steps

**Required before calling the architecture scientifically validated**

- Independent review of the mathematical claims and their assumptions.
- Confirmatory evaluation on independent, representative real-world datasets and tasks.
- Preregistered comparisons against strong non-RID baselines and ablations.
- Evidence provenance resolution and a durable reviewer identity/audit trail.
- External review of state safety, persistence operations, and application-specific commit transforms.

**Recommended software follow-ups**

- Introduce a typed evaluator-result schema in a separately versioned interface change; do not silently alter the S1 evaluator protocol.
- Add a content-addressed evidence resolver or verifier while retaining the current reference-only mode.
- Consolidate or clearly namespace parallel structural-intervention representations.
- Add application-level state-schema migration contracts for long-lived SQLite stores.
- Use the new benchmark artifact as a baseline before making performance optimizations.

## 10. Final assessment

- **Module presence:** 5/5.
- **Core software responsibilities:** implemented for all five modules, with SFS intentionally sharing the core evaluator implementation.
- **Main proposal-to-commit path:** integrated and guarded by explicit review, discovery evaluation, independent validation callback, ranking, and versioned storage.
- **CKEE integration:** available as a separate descriptive comparison, not as a stage in the main learning loop.
- **Storage conformance:** made explicit and tested against in-memory and SQLite implementations.
- **Circular dependencies:** none found in the inspected production import graph.
- **Automated validation:** passed. The dedicated branch workflow completed successfully, including the complete pytest suite and integration-overhead benchmark (run 48269706902).
- **Scientific validation:** incomplete; no performance, causal, generalization, or superiority claim follows from this work.

**Overall:** software integration is substantially complete for the current evaluator-driven research workflow, but the wider architecture is not complete as an autonomous learner and is not scientifically validated. Do not interpret a green test run as completion of RID's research milestones.
