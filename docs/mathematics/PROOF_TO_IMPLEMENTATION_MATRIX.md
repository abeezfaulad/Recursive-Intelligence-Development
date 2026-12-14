# RID Mathematical Foundations — Proof-to-Implementation Verification Matrix

**Date:** 14 December 2026  
**Target branch:** `research/foundations-validation-2026-12-14`  
**Mathematical baseline:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Review class:** source-to-contract traceability audit. This is not a test execution report, independent review, or proof that caller-supplied scientific assumptions hold.

## 1. Verification rule

A mathematical premise is marked **runtime-enforced** only when the implementation checks it at the relevant boundary. A unit test demonstrates selected examples of behavior, not universal correctness. Hashes, IDs, manifests, and frozen records establish identity/integrity properties only to the extent implemented; they do not establish statistical independence, untouched holdouts, causal identification, or population representativeness.

Statuses:
- **Enforced:** the inspected code contains a corresponding runtime check.
- **Tested:** a named test exercises the behavior; this does not imply universal enforcement.
- **Caller/protocol obligation:** software accepts caller-supplied values or assumptions and cannot verify their scientific validity.
- **Open:** the inspected implementation does not establish the premise or the mapping remains incomplete.

## 2. Theorem and assumption matrix

| Mathematical result / contract | Required premise | Implementation evidence | Test evidence | Enforcement boundary and remaining gap | Status |
|---|---|---|---|---|---|
| M1 admissible typed structure | Unique IDs, valid endpoints, declared relation constraints, finite weights | `src/rid/structure.py` — `Relationship`, `RIDStructure`, mutation and serialization validation | `tests/test_structure.py`, `tests/test_structural_intervention.py` | Basic graph schema is checked. Application-specific semantic validity, provenance truth, timestamps/confidence semantics, and universal hyper-relations are not established by this graph representation. | Enforced for implemented graph schema; broader M1 remains abstract |
| M1 state semantics | A versioned state includes structure, learner state, evidence, provenance, version | `src/rid/structure.py`; `src/rid/lkr/store.py`; `src/rid/lkr/sqlite_store.py` | `tests/test_lkr_sqlite.py`, `tests/test_store_concurrency.py` | The M1 specification explicitly says the store persists caller-supplied JSON-compatible mappings, not a universal typed learner state. Caller owns semantic consistency of embedded learner/evidence data. | Partial |
| M2 exact finite-set FLIS | Finite intervention universe; complete coalition-loss table including empty coalition; finite scalar losses; unique intervention IDs | `src/rid/core/flis.py` — coalition normalization, finite-number validation, subset transform, intervention cap | `tests/test_flis.py`, `tests/test_flis_v2_adapter.py` | Implementation validates supplied table shape/values and computes the transform. It cannot establish that coalition evaluations are comparable, unbiased, or generated under matched conditions. | Enforced computational contract; experimental comparability is caller obligation |
| M2 approximate FLIS Taylor bound | Correct gradient/Hessian; valid uniform third-derivative bound on required domain; coordinate/corner assumptions; finite arithmetic | `src/rid/core/flis_approx.py` — derivative normalization, bound construction, outward rounding, interval checks | `tests/test_flis_approx.py`, `tests/test_mathematical_stress.py` | The third-derivative bound is supplied by caller. Finite/nonnegative input validation cannot certify that it upper-bounds the true derivatives throughout the domain. Target encoder/adaptation pipeline certificate remains absent. | Partial; V-03 open |
| M3 ridge adaptation | Common support examples/labels, finite inputs, positive ridge penalty, compatible dimensions; bounded feature/solution quantities for stability theorem | `src/rid/adapt.py` — primal/dual ridge solver and support-only fit; `src/rid/benchmarks/structural_ridge_adapter.py` — structural feature adaptation and evaluation; `src/rid/core/ridge_certificate.py` — outward-rounded M4 minimizer certificate | `tests/test_adapt.py`, `tests/test_structural_ridge_adapter.py` | Shape, finiteness, regularization, and support/query interfaces are checked. The opt-in certificate bounds the exact centered float matrices and derives a minimizer bound; it does not certify upstream graph-feature semantics, centering error, or external data provenance. General learned-encoder/GNN stability remains outside this certificate. | Certificate path implemented; CI and independent numerical review pending |
| M3 query-set isolation | Query data must not influence adaptation, candidate generation, or selection; same support protocol for compared candidates | `src/rid/benchmarks/structural_ridge_adapter.py`; `src/rid/benchmarks/structural_episode.py` | `tests/test_structural_ridge_adapter.py`, `tests/test_query_custodian.py`, `tests/test_confirmatory_episode.py` | The runner separates callbacks and delays query evaluation. This is an API/protocol boundary; external callback closures, data leakage before invocation, or reused query data outside the runner require caller/process controls. | Tested and structurally enforced within runner; external leakage remains caller obligation |
| M4 fixed-weight GNN perturbation | Same fixed weights, operator norm bounds, compatible graph/features, 1-Lipschitz zero-preserving activation | `src/rid/benchmarks/gnn_fewshot.py`; mathematical derivations in `docs/mathematics/M4_MULTILAYER_GNN_STABILITY.md` | `tests/test_gnn_fewshot.py`, `tests/test_multilayer_graph_feature_perturbation.py`, `tests/test_graph_feature_perturbation.py` | Synthetic tests check selected numerical inequalities. They do not certify all model weights/operators or prove assumptions for arbitrary GNN architectures, training, or deployment. | Conditional/tested; model-specific certification open |
| M5 retention telescoping / per-task gate | Fixed reference protocol; true consecutive increments or valid simultaneous bounds; stable task identity; paired episodes and joint uncertainty accounting | `src/rid/core/retention.py`; `src/rid/core/evaluation.py`; `src/rid/engine.py`; `src/rid/lkr/store.py` | `tests/test_retention_bounds.py`, `tests/test_retention_ledger.py`, `tests/test_per_task_retention.py` | Schema-v2 ledger binds a fixed estimand digest, consecutive predecessor/commit versions, predecessor/committed operational-state digests, and reserved sample-manifest digest. Cumulative retention is sequential-only; one-shot commits fail closed. Caller attestations/digests cannot prove the claimed paired contrast, independence, freshness, or bound calibration. | Implementation strengthened; CI and independent review pending; scientific assumptions remain caller obligations |
| M5 retention commit gate | Every protected task satisfies its bound; candidate must not commit if any required gate fails | `src/rid/engine.py`; `src/rid/lkr/store.py`; `src/rid/core/retention.py` | `tests/test_per_task_retention.py`, `tests/test_five_module_integration.py` | Store/engine revalidate structured decision evidence and version guards. Correctness still depends on the evaluator returning valid task-level evidence under the declared protocol. | Enforced for supplied evidence; evidence validity caller obligation |
| M6 sequential alpha spending | Candidate frozen before validation; fresh independent sampling units conditional on prior history; bounded outcomes; correct sampling unit (cluster if dependent) | `src/rid/core/sequential.py`; `src/rid/engine.py`; `src/rid/lkr/sqlite_store.py` | `tests/test_sequential_commit_protocol.py`, `tests/test_sequential_empirical_bernstein.py`, `tests/test_sequential_inference.py` | Code validates numeric ranges and records candidate/evaluator/config digests, alpha reservations, source IDs, units, and round state. It cannot infer that samples are genuinely fresh/independent, that a holdout was never exposed, or that clusters are correctly defined. | Partial; V-04/V-05 open |
| M6 atomic validated commit | Validation evidence must match candidate/config/current version; no stale commit; durable state and evidence update atomically | `src/rid/engine.py`; `src/rid/lkr/store.py`; `src/rid/lkr/sqlite_store.py` | `tests/test_sequential_commit_protocol.py`, `tests/test_five_module_integration.py`, `tests/test_store_concurrency.py`, `tests/test_sqlite_migration_atomicity.py` | Version checks, transaction boundaries, and integrity checks protect repository-managed state. They do not prove the scientific validity of the evaluator or evidence source. Crash/power-loss guarantees require backend-specific failure testing. | Enforced for implemented store transaction; broader recovery scope open |
| M6 five-module integration | Proposal, evidence review, evaluation, governance, and commit share one candidate identity and preserve evidence provenance | `src/rid/asse/selection.py`; `src/rid/sdpe/registry.py`; `src/rid/sfs/evaluator.py`; `src/rid/lkr/store.py`; `src/rid/ckee/comparison.py`; `src/rid/pipeline.py` | `tests/test_five_module_integration.py`, `tests/test_rid_modules.py` | Integration tests establish interface contracts and defensive snapshots. They do not prove all module assumptions are machine-verifiable or that a valid evidence chain implies real-world safety. | Partial; V-07/V-08 open |
| Retention / potential convergence | Non-increasing or bounded potential under stated per-step assumptions; infinite-horizon conclusion requires an infinite sequence and suitable lower bound | `docs/mathematics/RECURSIVE_EVOLUTION_CONVERGENCE.md`; `src/rid/core/retention.py` | `tests/test_retention_bounds.py`, `tests/test_transfer_theorem_sanity.py` | Finite test cases do not prove an infinite-horizon convergence claim. Distinguish finite termination from asymptotic convergence explicitly. | Conditional; V-06 open |

## 3. Cross-cutting findings

### 3.1 What the software can check
- Numeric finiteness, shape compatibility, unique identifiers, admissible graph endpoints, and declared schema constraints.
- Coalition completeness/normalization within the configured FLIS limit.
- Candidate/evaluator/config identity fields and version consistency.
- Store-level defensive snapshots, stale-version rejection, and supported transactional updates.
- Episode partition identity and overlap checks where the episode integrity validator is used.
- Alpha allocation arithmetic and declared numeric sample bounds.

### 3.2 What the software cannot establish from identifiers alone
- Statistical independence or freshness of observations.
- Whether an evaluation partition was previously inspected or used for tuning.
- Whether a declared task/cluster population represents the target deployment population.
- Whether a caller-supplied derivative upper bound is mathematically valid over the full domain.
- Whether a supplied retention upper confidence bound has valid coverage.
- Whether an observed association is a causal effect.
- Whether an application-specific schema captures all semantic invariants.
- Whether external side effects can be rolled back by restoring the local store.

### 3.3 Required evidence package for a certified run
Each confirmatory run should retain:
1. Frozen candidate and evaluator/config digests before validation.
2. Preregistered task, episode, cluster, sampling, and estimand definitions.
3. Data provenance, partition manifest, and proof that query/holdout data were not exposed to selection.
4. Model-specific derivative/operator certificates where a theorem uses them.
5. Task-level paired outcomes and the exact inference procedure.
6. Retention reference protocol and per-task bounds with uncertainty method.
7. Store commit record, expected/current versions, and integrity verification.
8. Reproducible environment, revision, seeds, and raw run artifacts.

## 4. Open items carried forward

| ID | Open item | Required closure evidence |
|---|---|---|
| V-01 | Ridge stability bound needs explicit bounded-feature/iterate/minimizer assumptions at every proof evaluation point. | Derive and enforce admissible norm bounds or restrict theorem scope to a certified bounded domain; add adversarial tests. |
| V-02 | Retention telescoping is exact for true consecutive increments, not arbitrary noisy estimates. | Fixed reference protocol, paired episode construction, and joint uncertainty accounting across generations/tasks. |
| V-03 | Uniform third-derivative bound is not certified for target nonlinear encoder/adaptation pipeline. | Model-specific certificate or explicit “uncertified; no theorem-backed interval” result. |
| V-04 | Statistical guarantees depend on actual independent sampling unit. | Cluster-aware sampling/inference and a validated cluster construction for the target study. |
| V-05 | Sequential validity depends on fresh samples and pre-validation candidate freezing. | Operational holdout custody, immutable candidate freeze, access logs, and protocol audit beyond IDs/digests. |
| V-06 | Potential convergence must distinguish finite termination from infinite sequence. | Revised theorem statement with explicit sequence existence, lower bound, and limit argument. |
| V-07 | Five-module theorem assumptions are not all software-verifiable. | Assumption-to-evidence matrix per module; fail closed when required evidence is absent. |
| V-08 | Proof-to-implementation correspondence is partial. | Extend this matrix to all theorem premises, callers, runtime checks, tests, and unverified obligations; independently review. |

## 5. Disposition

This matrix establishes traceability for the inspected M1–M6 implementation paths. It does **not** close V-01 through V-08. It does not certify all Notes 01–90, prove empirical future-task superiority, establish autonomous recursive improvement, certify general safety, or approve novelty claims.

**Next gate:** close V-01, V-02, V-03, V-04, and V-05 with code/protocol evidence, then commission independent mathematical and implementation review. Keep the validation work isolated from `main` until review findings are resolved.


## 5. V-01 / V-02 remediation and CI status

Tested implementation commit: `e10cc4fe0dae683d206c0702f94bb2bf4acee019503695cde7bb31549731dd29`.

Successful GitHub Actions:
- Python compatibility matrix: Python 3.10, 3.11, 3.12, and 3.13 core tests passed.
- Package build: Ruff, test suite, sdist/wheel builds, metadata checks, isolated wheel installation, and GNN-extra installation passed.
- RID benchmark/test workflow: automated tests, synthetic benchmark, structural few-shot transfer simulation, and FLIS scaling audit passed.
- Optional GCN/GAT workflow: optional tests and synthetic lab passed.

**Interpretation:** these runs validate the code/test state at the listed commit. They do not replace an independent proof review, certify the external scientific assumptions, or establish population-level transfer or retention claims. V-01/V-02 are implementation-remediated and CI-passing; independent review remains pending. Do not advance the validation workflow to V-03/V-04 until that review gate is satisfied.


### V-02 ledger arithmetic hardening

Retention ledger schema v3 now recomputes cumulative increments with exact float-to-Decimal inputs and upward-directed Decimal addition, then converts the total to a float that is never below the Decimal sum. The remaining-budget field is converted downward so it cannot overstate the available budget. Validation requires the recorded cumulative upper bound to equal the deterministic recomputation. This prevents ordinary floating-point summation from rounding the cumulative upper bound downward.
