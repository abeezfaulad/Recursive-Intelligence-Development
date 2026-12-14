# RID v3 — Full Development Roadmap

**Status:** Active programme plan; not a release promise  
**Integration PR:** `#212` (base branch `research/rid-v3-native-ai-architecture`)  
**Current implementation branch:** `research/rid-v3-phase1-implementation`  
**Current PR:** [#212 — Research: establish RID v3 native AI architecture](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/212)  
**V2 source candidate:** RIDPy 2.0.0 remains separate and unpublished  
**Research identity:** RID Architecture  
**Initial public implementation:** RIDPy

---

## 1. Mission and engineering rule

RID v3 is the programme to build an independently engineered AI framework whose core owns its numerical execution, tensor system, automatic differentiation, neural-network abstractions, transformer components, optimization, training, inference, serialization, and the computational foundations used by RID's structural-intelligence research.

The governing principle is:

> An intelligent system should not only learn tasks. It should be able to improve the processes by which it learns, while preserving what it already knows and verifying that its improvements actually work.

This is a research direction, not a claim that RID v3 already achieves general intelligence or autonomous self-improvement.

**Engineering rule:** specify → prototype → test → measure → review → decide → implement → document. Do not skip a gate because a later feature is attractive.

## 2. Scope and non-negotiable constraints

### 2.1 Native ownership

**PyTorch is not part of RID v3's core runtime or implementation foundation.** The same prohibition applies to NumPy, TensorFlow, JAX, SciPy, Keras, and external automatic-differentiation frameworks. V3 tensor operations, autodiff, neural-network layers, attention, optimization, training, and inference must be RID-owned implementations.

The existing repository's root `pyproject.toml`, V2 source tree, optional extras, and legacy CI may continue to mention or install PyTorch for RIDPy 2.0.0 compatibility and historical GNN research. Those are V2/legacy paths, not V3 runtime dependencies. They must not be imported by V3 modules or leak into a future V3-only distribution. A separate V3 package/dependency manifest and clean environment will be required before V3 packaging.


The required core runtime must not depend on or delegate core computation to NumPy, PyTorch, TensorFlow, JAX, or an external automatic-differentiation/neural-network runtime. This applies to direct and transitive runtime dependencies.

External libraries may be used only in clearly isolated development/reference tests or optional interoperability adapters. A clean installation and import of the core must not install or import them.

RID must own:
- numerical semantics and scalar types;
- tensor descriptors, storage, memory lifetime, and operations;
- CPU reference kernels and later optimized kernels;
- forward- and reverse-mode automatic differentiation;
- neural-network modules, parameters, and layers;
- attention and transformer components;
- optimizers, training and inference;
- model configuration, checkpointing, and serialization;
- the interfaces that connect these foundations to structural knowledge, adaptation, evaluation, and governance.

### 2.2 Separation and compatibility

- RIDPy 2.0.0 is an unpublished V2 source candidate, separate from V3. Do not silently change its intended V2 behavior or represent it as a published release.
- V3 work stays isolated until its release gates are met.
- Research prototypes are not public package APIs.
- Python is the initial public API. A native systems language is selected only after profiling and prototype evidence.
- RID v4 multilingual packages are a later programme. V3 must first stabilize language-neutral semantics and conformance tests; v4 package scope is tracked in [the v4 multilingual strategy](../rid-v4/MULTILINGUAL_PACKAGE_STRATEGY.md).
- No unsupported claims of speed, safety, scientific novelty, transfer superiority, or self-improvement.

## 3. Target architecture

The dependency direction is from foundational execution toward higher-level systems. Lower layers must never import higher layers.

| Layer | Responsibility | Must not depend on |
|---|---|---|
| L0 Execution substrate | Allocation, lifetime, CPU execution, scheduling, backend dispatch, errors | NN, training, intelligence modules |
| L1 Numerical/tensor foundation | Dtypes, tensor storage, operations, kernels, autograd | External numerical/autograd runtimes |
| Native model stack | Modules, parameters, layers, attention, transformers, losses | External NN runtime |
| Training/inference stack | Optimizers, loops, data flow, checkpoints, inference | External training framework |
| L2 Structural representation | Concepts, entities, relations, constraints, transformations | Opaque unverified assumptions |
| L3 Adaptation/transfer | Task-conditioned adaptation, transfer, controlled updates | Unmeasured claims |
| L4 Experience/knowledge | Persistence, provenance, versioning, conflict handling, retention | Silent trust promotion |
| L5 Evaluation/governance | Experiments, independent evaluation, safety gates, audit, rollback | Self-approval of candidate changes |
| L6 Recursive development | Propose and evaluate improvements to learning/development processes | Unreviewed mutation of trusted foundations |

The proposed Python package boundaries are provisional. The final package graph must be acyclic and justified by import analysis.

## 4. Phased programme

Each phase has a concrete output and an exit gate. A phase is not complete merely because code exists or unit tests pass.

### Phase 0 — Requirements, architecture, and evidence baseline

**Purpose:** establish the rules of the system before expanding implementation.

Work:
1. Maintain the master architecture and this roadmap.
2. Audit RIDPy 2.0.0 metadata, imports, optional dependencies, and transitive runtime closure.
3. Define the v3 dependency policy and clean-environment checks.
4. Specify numerical, tensor, memory, mutation, error, and differentiation semantics.
5. Establish a threat model for memory safety, untrusted data, serialization, package supply chain, and plugin/adapter boundaries.
6. Record decisions as ADRs; list unresolved choices explicitly.
7. Keep prototypes outside the released `src/rid` namespace.

**Exit gate:** reviewed specifications; repeatable clean-environment dependency checks; declared tests and CI; risks and non-goals documented. Phase 0 is not complete yet.

### Phase 1 — Numerical semantics and memory model

**Purpose:** define what numbers mean and how memory is owned before adding broad tensor features.

Work:
1. Select the first dtype set based on portability and use cases.
2. Specify conversion, promotion, overflow, underflow, NaN, infinity, division-by-zero, and accumulation rules.
3. Define allocation limits and checked size/address arithmetic.
4. Define storage ownership, lifetime, mutability, aliasing, and version tracking.
5. Define portable serialization representation independently of host byte order.
6. Add exhaustive small-case tests and boundary/property tests.

**Exit gate:** normative dtype and memory contracts; all boundary tests pass; no undefined conversion or overflow behavior remains in the supported subset.

### Phase 2 — Tensor descriptor and core semantics

**Purpose:** evolve the narrow CPU tensor prototype into a dependable tensor abstraction.

Work in order:
1. Harden descriptor invariants and storage encapsulation.
2. Add safe constructors, scalar/empty handling, checked indexing, and independent copy semantics.
3. Add views only after owner retention and reachable-span validation are specified.
4. Add reshape, transpose/permutation, slicing, and broadcasting with explicit view-versus-copy rules.
5. Add explicit mutation APIs only with storage version counters and alias rules.
6. Defer negative strides, overlapping writable views, and zero-stride writable broadcasts until separately proven safe.

**Exit gate:** documented tensor semantics; property-based and adversarial tests; alias/lifetime/mutation tests; no way to construct an invalid public descriptor.

### Phase 3 — CPU reference operations and kernel foundation

**Purpose:** provide a transparent correctness oracle before optimization.

Operation order:
1. Creation/fill and elementwise arithmetic.
2. Comparisons and selected elementary functions.
3. Reductions with defined axes, accumulation dtype, and empty behavior.
4. Reshape/view operations and broadcasting.
5. Vector operations and matrix multiplication.
6. Gather/scatter, normalization primitives, convolution, and other kernels only when required by the model stack.

For every operation, specify accepted ranks/dtypes, output shape/dtype, error conditions, aliasing, mutation, numerical tolerance, and derivative status.

**Exit gate:** each supported operation matches independent references over deterministic edge cases, randomized cases, and adversarial dimensions. Record numerical error and baseline performance. Optimized kernels must preserve conformance.

### Phase 4 — RID-owned automatic differentiation

**Purpose:** make gradients a first-class, independently implemented RID capability.

Work:
1. Define differentiable operation contracts and derivative conventions.
2. Implement a small reverse-mode engine for scalar-valued losses.
3. Define graph nodes, edge ordering, saved values, graph lifetime, cleanup, and exception safety.
4. Define leaf/non-leaf gradients, accumulation, reset, repeated backward, and graph retention.
5. Add mutation/version checks for saved tensors.
6. Validate primitive derivatives analytically and composed derivatives through chain-rule tests.
7. Add forward-mode JVP support after reverse-mode contracts are stable.
8. Add higher-order derivatives only after a separate scope and verification gate.

**Exit gate:** all claimed derivative rules pass analytic tests and finite-difference checks over suitable smooth cases; graph lifecycle and mutation tests pass; unsupported gradients fail explicitly. Finite differences are evidence, not a proof.

### Phase 5 — Neural-network core

**Purpose:** build a native module and parameter system on tensor/autograd.

Work:
1. Module tree and deterministic parameter registration.
2. Parameter and buffer semantics.
3. Initialization and state dictionaries.
4. Dense/linear layers and activations.
5. Loss functions and normalization.
6. Residual composition, embeddings, and dropout with explicit RNG semantics.
7. Convolutional/recurrent layers only after core requirements and reference tests exist.

**Exit gate:** forward and gradient checks; parameter registration and update correctness; tiny models can overfit deterministic toy datasets; save/load round trips preserve outputs.

### Phase 6 — Optimizers and training runtime

**Purpose:** make native models trainable with reproducible, inspectable execution.

Work:
1. SGD, momentum, and Adam-family optimizer implementations.
2. Parameter groups, schedules, gradient clipping, and zeroing semantics.
3. Dataset/batch interfaces and deterministic shuffling.
4. Training/evaluation mode and train/eval loop contracts.
5. Checkpoint save/resume including optimizer and RNG state.
6. Logging and experiment metadata without coupling the core to a hosted service.

**Exit gate:** optimizer equations checked against hand-computed fixtures; training reproducibility boundaries documented; checkpoint-resume equivalence tests pass; tiny benchmark tasks train successfully.

### Phase 7 — Attention and transformer engine

**Purpose:** implement transformer components only after tensor and autograd are reliable.

Work:
1. Scaled dot-product attention reference.
2. Mask semantics, including causal and padding masks.
3. Multi-head attention and positional representations.
4. Feed-forward, residual, and normalization blocks.
5. Encoder and decoder blocks.
6. Causal language-model path and generation.
7. Numerical stability and memory tests for sequence lengths and masks.

**Exit gate:** attention output and gradients match independent references; masking invariants hold; tiny transformer training and deterministic generation tests pass. Performance claims require measured comparisons.

### Phase 8 — Data, tokenization, model formats, and inference

**Purpose:** make RID models usable outside the training process.

Work:
1. Dataset and transformation interfaces.
2. Batching, padding, and sequence contracts.
3. Tokenizer interface and at least one fully specified tokenizer implementation.
4. Versioned model configuration and serialization format.
5. Checkpoint integrity, schema validation, and safe loading.
6. Inference APIs, batching, and generation controls.
7. Compatibility policy for model and checkpoint versions.

**Exit gate:** portable round trips; malformed/untrusted artifacts rejected safely; train-save-load-infer integration test passes; compatibility behavior documented.

### Phase 9 — Structural representation, knowledge, and adaptation

**Purpose:** integrate the existing RID research identity with the native engine without assuming every earlier proposal is valid.

For ASSE, SDPE, SFS, LKR, CKEE, FLIS, and other candidates:
1. State the precise problem and formal definitions.
2. Identify assumptions, prior literature, and counter-evidence.
3. Define interfaces to tensors, models, and experience stores.
4. Implement the smallest falsifiable experiment.
5. Compare against simple and strong matched baselines.
6. Measure adaptation, transfer, retention, calibration, and failure cases.
7. Retain, redesign, defer, or retire each component based on evidence.

**Exit gate:** each retained component has a reviewed specification, reproducible implementation, baselines, held-out evaluation, limitations, and no promotion of exploratory S1–S6 claims to established results.

### Phase 10 — Evaluation, governance, and recursive development

**Purpose:** allow controlled research into improving the processes by which RID learns.

Work:
1. Versioned experiment definitions and immutable evidence records.
2. Independent validation and held-out evaluation.
3. Candidate-change isolation and reproducible execution.
4. Regression, retention, and safety gates.
5. Explicit approval policy for adopting candidate changes.
6. Rollback and recovery testing.
7. Audit of every proposed and accepted change.
8. Measure whether process changes improve outcomes across tasks, not just a selected benchmark.

**Exit gate:** candidate changes cannot silently modify trusted foundations; all adoption paths are auditable and reversible; held-out tests and retention gates are enforced. This phase does not imply autonomous self-improvement.

### Phase 11 — Optimization and expanded backends

**Purpose:** optimize only after correctness and profiling identify actual bottlenecks.

Work:
1. Profile end-to-end workloads, not only isolated microbenchmarks.
2. Compare pure-Python reference kernels with native implementations.
3. Select a native language/runtime only with evidence and a maintained build strategy.
4. Add CPU vectorization/threading where measurable and safe.
5. Consider GPU/device backends behind explicit capability and conformance interfaces.
6. Consider mixed precision, sparse/quantized formats, compilation/fusion, and distributed execution as separately gated extensions.

**Exit gate:** optimized backends pass the same semantic conformance suite; performance gains are reproducible on documented hardware; fallbacks and limitations are clear.

### Phase 12 — Security, compatibility, release engineering

**Purpose:** turn validated components into a maintainable release.

Work:
1. Full dependency and software supply-chain audit.
2. Fuzzing/property tests for parsers, tensor descriptors, and serialization.
3. Memory/lifetime and concurrency review.
4. API stability and deprecation policy.
5. Supported Python/platform matrix and reproducible package builds.
6. Documentation, tutorials, examples, migration guide, and changelog.
7. Independent code and scientific review where feasible.
8. Release candidate only after all release gates pass; no calendar-driven release.

**Exit gate:** clean install, import, train, save, load, and inference in supported environments; all mandatory CI passes; security issues triaged; compatibility and known limitations published. Only then may a stable RIDPy 3.x release be considered.

---

## 5. Verification system

Every subsystem uses separate evidence categories:

| Evidence category | Required evidence |
|---|---|
| Specification | Explicit semantics, assumptions, unsupported cases |
| Correctness | Unit, property, randomized, adversarial, and reference tests |
| Numerical quality | Error bounds/tolerances, edge cases, stability tests |
| Memory safety | Ownership, lifetime, alias, mutation, overflow, malformed-input tests |
| Performance | Reproducible workload, hardware/runtime disclosure, baseline comparison |
| Dependency independence | Clean install/import/runtime tracing and transitive dependency audit |
| Scientific validity | Preregistered protocol where appropriate, matched baselines, held-out tasks, uncertainty |
| Security | Threat model, fuzzing, supply-chain review, safe deserialization |
| Reproducibility | Pinned environment, seeds, artifacts, command lines, provenance |

A passing unit-test suite is not equivalent to scientific validation, performance superiority, or security certification.

## 6. CI and repository policy

Required checks should grow with implementation:
- formatting, lint, typing, and supported-Python checks;
- unit and property tests;
- v3 prototype tests isolated from v2 package tests;
- clean core install/import with optional ML dependencies absent;
- runtime import tracing to detect forbidden dependencies;
- package build and metadata validation;
- benchmark artifact publication without unstable hard performance thresholds initially;
- serialization fuzz/property tests when serialization exists;
- reproducible integration tests for training and inference.

Branch policy:
- develop on the v3 research branch or focused child branches;
- keep PR #212 draft until its architecture and Phase 0 work are reviewed;
- never merge failing or unexplained checks;
- do not merge v3 prototypes into the v2 release line without a deliberate migration decision;
- update this roadmap and the relevant ADR when scope or a decision changes.

## 7. Immediate implementation sequence

The next work is deliberately gated. The initial tensor, operation, and first-order reverse-mode prototypes now exist on the implementation branch; the next work is to establish that their contracts and evidence are strong enough to build on.

1. **Reconcile the integration branch.** Resolve the failing exact-head checks on the architecture-only PR #212 branch before treating that branch as an acceptable integration base. Preserve the successful fix and full implementation evidence currently present on PR #213; do not merge either PR while review and gates remain open.
2. **Obtain independent review.** Review tensor ownership/lifetime, numeric conversion and exceptional values, operation shape/empty semantics, VJP derivations, graph lifecycle, failure atomicity, and the package boundary. Record and resolve findings against exact commit SHAs.
3. **Close Phase 0 evidence gaps.** Complete the V2 source/import and direct/transitive dependency audit; define the future V3-only manifest and clean-environment checks; review the threat model and architecture/package dependency graph.
4. **Complete Phase 1/2/3 conformance.** Add remaining adversarial/property coverage for descriptors, allocation limits, arithmetic edge cases, reductions, dot, and matrix multiplication. Keep independent scalar/rational oracles and distinguish exact results from tolerance-based checks.
5. **Strengthen reverse-mode verification.** Expand independent derivative checks and failure/lifecycle coverage; explicitly document unsupported gradients, non-finite behavior, and graph memory limits. Do not add forward-mode or higher-order AD until first-order behavior is reviewed and stable.
6. **Close the Phase 0/1/2/3/4 gates explicitly.** Update the gate register with evidence links, exact SHAs, reviewer disposition, known limitations, and unresolved risks. A green CI run alone does not close a phase.
7. **Then begin Phase 5 — native neural-network core.** Start with Module/Parameter registration, deterministic state, initialization, Linear, and a small activation/loss set. Require forward/gradient references and tiny deterministic overfit tests before optimizers or transformer work.

Do not begin transformers, GPU, distributed training, or language ports before their prerequisite gates pass.

## 8. Current baseline and status snapshot

At the time this roadmap was added:
- PR #212 is open and draft; v3 changes remain isolated from `main`.
- The branch contains the architecture, Phase 0 specifications, dependency audits, storage ADR/experiment, initial tensor and operation prototypes, tests, and an isolated storage CI workflow.
- The first tensor prototype supports CPU, owning contiguous float64 tensors only.
- The initial operations are equal-shape elementwise addition/multiplication and rank-two matrix multiplication.
- Views, broadcasting, mutation, additional dtypes, autograd, NN, transformers, training, and inference are not implemented in the v3 prototype.
- The tensor descriptor was hardened after review: backing storage is no longer an instance attribute; a weak-key association ties storage lifetime to the tensor descriptor.
- Construction now streams exactly the expected number of values into storage, probes at most one extra value, and avoids materializing arbitrary/infinite iterables in an intermediate Python list.
- The initial float64 input policy is explicit: exact built-in Python `int` and `float` are accepted; bool, strings, bytes, Decimal-like values, complex values, arbitrary coercion objects, and unrepresentably large integers are rejected. NaN and infinities are preserved.
- Added deterministic shape/index round-trip tests, constructor-copy tests, non-finite tests, rejected-input tests, infinite-iterable tests, and empty-shape tests with huge unreachable dimensions.
- CI for the latest observed head `ef8d86233593c5598b4a9a073961ded0824fdbf2fa95b31d344105f525abafca` has been triggered; at the last check, the Python 3.13 core test was queued and package, benchmark/test, optional GNN, and storage-comparison checks were in progress. Results are not yet known.
- These changes improve the prototype but do not complete Phase 0. The tensor contract review, independent numerical validation, allocation limits, and autograd gates remain open.

This status must be refreshed from GitHub before making later claims.

## 9. Definition of a successful RID v3

A stable v3 release is considered only when RID can demonstrate:
1. core installation and execution without mandatory external numerical/ML frameworks;
2. correct and documented native numerical/tensor semantics;
3. validated RID-owned CPU operations and automatic differentiation;
4. native neural-network construction and training;
5. transformer forward/backward and small-scale training;
6. safe, versioned model serialization and inference;
7. integrated structural knowledge/adaptation experiments with matched baselines;
8. measurable retention and transfer results with uncertainty and limitations;
9. auditable evaluation/governance for candidate process improvements;
10. reproducible builds, documented compatibility, security review, and stable APIs.

These are release targets, not current capabilities.


## 10. Current Phase 0 / Phase 1 execution snapshot

The implementation branch now includes a bounded owning float64 tensor descriptor, explicit allocation/rank limits, weak-key storage lifetime, functional arithmetic, one-axis/all-element reductions, vector dot, rank-two matrix multiplication, and an initial reverse-mode autodiff engine. Numerical behavior and initial security boundaries are documented in [NUMERICAL_SEMANTICS.md](NUMERICAL_SEMANTICS.md) and [THREAT_MODEL.md](THREAT_MODEL.md).

**Exact-head CI verified on implementation commit `7417edfac4f9e1bd9a86cb4885a7256f4e52f2c0a7688a76176ec17ed4326542` (2026-12-14 audit):**
- RID Python compatibility: passed.
- RID v3 Storage Prototype: passed.
- RID Optional GCN-GAT Lab: passed (legacy/V2 check; not evidence of V3 runtime dependency).
- RID Package Build: passed (builds the current V2 package manifest, not a V3 distribution).
- RID Benchmark and Tests: passed.
- These results apply to this exact PR #213 head only. The architecture-only PR #212 head had an earlier failing run; see the current audit snapshot below.

Implemented on the PR #213 branch:
- Tensor ownership, copy independence, weak storage cleanup, rank and allocation guards.
- Subtraction, division, negation, sum, mean, and vector dot.
- Explicit left-to-right binary64 accumulation, signed-zero division errors, and empty reduction behavior.
- Independent exact-rational numerical fixtures, deterministic randomized checks, and analytic/finite-difference gradient tests.
- Reverse-mode VJPs for add, subtract, multiply, divide, negate, sum, mean, dot, matrix multiplication, and identity copy.
- Static and subprocess runtime checks that prohibit importing external numerical/ML frameworks in the v3 prototype.

**Not yet complete:**
- Exact-head CI results and independent code/spec review.
- Full source and transitive dependency audit for a future V3-only distribution.
- Aggregate process-memory budgeting, fuzzing, failure-injection, and concurrency review.
- Mutation/version semantics (the current tensor API is immutable; mutation is not supported).
- Forward-mode and higher-order differentiation.
- Phase 0 formal closure. Neural-network, optimizer, transformer, and training implementation remain gated.

Do not describe the reverse-mode engine or numerical operations as validated until the exact-head test suite passes and review findings are resolved.


## 11. Reverse-mode verification expansion

The latest implementation follow-up extends the autograd test suite with:
- shared-intermediate diamond graphs and gradient fan-in;
- 1,500-level iterative graph traversal (no Python recursion dependency);
- VJP exception injection and invalid-VJP shape/count handling;
- atomicity checks ensuring failed backward calls do not commit partial gradients or free graph state;
- retained-graph extension with downstream operations and subsequent graph release;
- invalid gradient-seed atomicity and leaf/intermediate gradient lifecycle checks;
- 12 deterministic randomized smooth computation graphs compared against central finite differences;
- injected gradient-allocation failure proving that gradient registry updates are prepared before commit.

The exact PR #213 head listed in the audit snapshot below passed all five reported workflows. This is software-test evidence, not independent mathematical review or a proof of derivative correctness. The autograd engine remains a first-order research prototype. Further work is required on broader randomized graph generation, graph-memory lifecycle, and independent code review.


## 12. V2/V3 package boundary audit

The preliminary audit is recorded in [V3_PACKAGE_BOUNDARY.md](V3_PACKAGE_BOUNDARY.md). The root project manifest remains RIDPy 2.0.0; V2 NumPy/PyTorch functionality stays optional and unchanged. V3 prototype imports are now checked against both external ML/numerical packages and the legacy `rid` V2 namespace. A V3 distribution manifest, clean install, complete dynamic/transitive audit, SBOM, and independent package-boundary review remain future gates. This audit does not close Phase 0.


## 13. Autodiff mathematical contract and verification

Added [AUTODIFF_MATHEMATICAL_CONTRACT.md](AUTODIFF_MATHEMATICAL_CONTRACT.md), defining the finite-dimensional cotangent pairing, VJP adjoint identity, reverse-mode chain rule, primitive derivative obligations, graph fan-in, and failure/lifecycle guarantees. Added directional finite-difference adjoint-identity tests for add, subtract, multiply, divide, negate, axis sum, axis mean, dot, matrix multiplication, and identity copy.

The gradient registry commit now constructs a complete replacement weak registry and commits by a single module-level reference assignment after VJP validation and all replacement gradient allocations. The earlier allocation-failure injection test remains part of the required suite.

These are newly authored specifications and tests, not yet evidence of independent mathematical or implementation review. The new exact-head CI must pass before the expanded verification is reported as green.


## 14. CI-discovered test corrections

The first CI run for the directional adjoint tests exposed a test-harness defect: the analytic directional pairing multiplied each gradient vector by an entire direction vector instead of pairing corresponding coordinates. The test now uses coordinate-wise strict zips.

The same run exposed a weak-storage lifetime test that measured a baseline before collecting stale weak entries left by earlier tests. The test now performs garbage collection before recording its baseline, then verifies the newly created descriptor's entry is removed after its own collection.

These were test defects, not evidence of incorrect primitive VJP formulas or a storage-engine regression. The corrected tests require a fresh exact-head CI run; no pass is claimed yet.


## 14. Repository audit snapshot — 2026-12-14

This section records the observed GitHub state and supersedes earlier pending-CI statements where they conflict. Refresh it whenever either PR head changes.

- **PR #212** is open and draft, based on `main`, head branch `research/rid-v3-native-ai-architecture`, current head `b19a838fd10efad3d393b9074ac89760b047f72dd49a03f98e94f12e098f250b`. The previous head failed because `ops.py` called `_element_count` without importing it. That import is now corrected on the architecture branch. Fresh workflow runs for the corrected head had not yet appeared at the time of this update; the earlier failure remains part of the audit history, not the current result.
- **PR #213** is open and draft, based on PR #212's architecture branch, head branch `research/rid-v3-phase1-implementation`, exact head `e399fdc0b2d506927b5088786f3ea2c7d25285ee2b1944b714b2a552774279a5`. Its five reported workflows completed successfully: Python compatibility, V3 storage prototype, optional GCN-GAT lab, package build, and benchmark/tests. PR #213 has been retargeted to the corrected PR #212 branch; GitHub currently reports it mergeable, with one commit of base divergence because the same import fix is already present in the child branch.
- Neither PR had an independent review submission at audit time. PR #213 had no inline review threads.
- The repository README on `main` still describes RIDPy 2.0.0 as a release candidate, while PR #212 corrects it to the published stable 2.0.0 status. Do not treat the main-branch README as current v2 release truth; update it only through the existing v3 integration review path.
- Phase 0 remains **OPEN**: the V3 source guard and subprocess smoke test are useful but are not a complete dynamic/transitive dependency audit, V3-only manifest, SBOM, or independent package-boundary review.
- Phases 1–4 are **partially implemented / not gate-closed**. The current prototype is owning contiguous CPU float64 only; no views, broadcasting, mutation, additional dtypes, forward-mode AD, higher-order AD, NN, optimizer, transformer, GPU, or production API is claimed.
- **Repository policy:** keep the work on the existing v3 branches/PRs; do not push to `main`, merge, tag, release, package, modify the Rule Book, or touch protected PRs #128, #131, #133, or #134. Dataset-rights-blocked research remains out of scope for this engineering sequence.

**Next execution gate:** fix/reconcile the PR #212 architecture branch's exact-head failure, preserve PR #213's successful test state, request independent review, and close Phase 0–4 gates with evidence before opening Phase 5 NN work.

---

## 10. Phase 0 gate decision — 15 December 2026

**Decision: CONDITIONAL PASS — the technical closeout and exact-head CI are accepted within the declared scope; Phase 0 remains open pending a separate independent package/supply-chain review and final governance acceptance.**

The final independent AI technical review inspected PR #244 at exact head
`55030a7de1e715c2b1887a639b88317948c9e4a5696e628d5b45f26d73820320` and
returned **CONDITIONAL PASS**. It found no incorrect VJP formula in the
supported first-order primitive set and accepted the graph lifecycle evidence,
engine-managed logical-payload accounting, and V3 package boundary within
their documented limits. The reviewer also verified all six configured
workflows on that exact head.

This is an independent AI technical assessment, not a submitted GitHub review,
GitHub approval, or human specialist sign-off. PR #244 remains open, draft, and
unmerged. No release or tag is authorized by this decision.

### Exact-head evidence reviewed

All six workflow runs below reported success for exact head
`55030a7de1e715c2b1887a639b88317948c9e4a5696e628d5b45f26d73820320`:

| Workflow | Run ID | Reviewed result |
|---|---:|---|
| RID Python compatibility | 49357475692 | Python 3.10–3.13 passed |
| RID Package Build | 49357475855 | Passed |
| RID Benchmark and Tests | 49357475801 | 1,164 passed, 11 skipped |
| RID Optional GCN-GAT Lab | 49357475671 | 2 passed |
| RID v3 Storage Prototype | 49357475645 | 326 passed; Ruff checks passed |
| RID V3 Distribution Isolation | 49357475898 | Python 3.10–3.13 passed |

The PyTorch backend sub-suite reported 37 passed and 1 skipped. The aggregate
core and PyTorch skip reasons were not individually established by the review;
do not attribute every skip to CUDA or optional dependencies without inspecting
the relevant test report.

### Accepted technical boundaries

- The first-order VJP formulas were reviewed and no incorrect formula was
  identified in the supported primitive set. This does not prove correctness
  for every float64 input, tensor shape, or graph.
- Randomized dual-number DAG checks are deterministic and scalar-only. Each
  generated graph now includes trainable/trainable multiplication and division.
- Sequential float64 mean accumulation can overflow for
  `mean([1e308, 1e308])` before division. This is tested and documented as a
  forward numerical-stability limitation, not a mean-VJP defect.
- Registry publication updates three module-level references under a lock.
  Cooperating readers are protected; asynchronous interruption during the
  publication statement and process termination are excluded from the guarantee.
- The memory budget covers engine-managed logical payload reservations, not
  Python object/graph overhead, allocator capacity, interpreter memory, or
  process RSS. The no-engine compatibility path is explicitly unbudgeted.
- The V3 distribution has no declared runtime dependencies and passed its
  automated artifact/import checks. Static import checks and runtime guards are
  not a security sandbox.
- The V2 dependency closure is pinned for Linux x86_64 / CPython 3.11.18;
  cross-platform and all-supported-Python hash-lock coverage remains partial.

### SQLite WAL review findings and closeout work

The independent review accepted the integrated SQLite repair conditionally and
identified two defensive qualifications:

1. **Timeout semantics:** the 30-second Python retry deadline bounds retries
   and sleeps, but does not impose a strict 30-second total constructor limit.
   An in-flight SQLite call can consume the connection's own 30-second busy
   timeout after the retry deadline has nearly elapsed. The intended contract
   is now explicitly documented as a bounded best-effort retry window, not a
   strict 30-second total startup SLA. A retry-exhaustion test verifies that
   the constructor closes its connection when the retry window expires.
2. **Error classification:** when a numeric SQLite error code is present, it
   is now authoritative. Message matching is used only when the code is
   unavailable. Regression tests cover extended lock codes, misleading text
   paired with a non-lock code, and the compatibility fallback.

Additional deterministic test coverage synchronizes two constructors at the
post-commit WAL setup boundary and injects a transient BUSY condition so the
retry path is exercised under concurrent initialization.

### Closeout commit validation

The closeout changes are integrated on PR #244 at exact head
`8e72dc848ab71d7f6da10a2a2d0b6382692703f34191181f174e42e4a3a5e71b`.
All six configured workflows passed on that exact commit:

| Workflow | Run ID | Result |
|---|---:|---|
| RID Python compatibility | 49369794536 | Passed, Python 3.10–3.13 |
| RID V3 Distribution Isolation | 49369794520 | Passed, Python 3.10–3.13 |
| RID Benchmark and Tests | 49369794429 | Passed; 1,168 passed, 11 skipped |
| RID Optional GCN-GAT Lab | 49369794417 | Passed; 2 passed |
| RID v3 Storage Prototype | 49369794544 | Passed; 326 passed and Ruff checks passed |
| RID Package Build | 49369794482 | Passed |
 
The PyTorch backend sub-suite reported 37 passed and 1 skipped. The aggregate
skip reasons are not individually attributed by the workflow logs. The earlier
`55030a7…` workflow runs remain the evidence for that independently reviewed
candidate; the run IDs above are the fresh exact-head evidence for the SQLite
closeout candidate.

The focused read-only closeout re-review was completed on 15 December 2026.
It inspected the SQLite source/test candidate
`8e72dc848ab71d7f6da10a2a2d0b6382692703f34191181f174e42e4a3a5e71b`
and verified that it is an ancestor of the current documentation-only PR head
`bff8a0574f9fe6d759b38c1fc28c384add2ef09c109cb9ff48f56d9594669957`.
The review returned **CONDITIONAL PASS**: SQLite classification, best-effort
timeout semantics, retry exhaustion/cleanup, synchronized WAL-boundary
coverage, migration transaction behavior, and Python 3.10 compatibility
passed within the documented contract. The review also reconfirmed the
first-order autodiff, graph lifecycle, engine-managed memory, V3 package
boundary, V2 audit, numerical caveats, and registry exception-safety limits.

The current PR head `bff8a057…` is a documentation-only follow-up. All six
configured workflows were independently verified on that exact head:

| Workflow | Run ID | Result |
|---|---:|---|
| RID Python compatibility | 49370275241 | Python 3.10–3.13 passed |
| RID V3 Distribution Isolation | 49370275186 | Python 3.10–3.13 passed |
| RID Optional GCN-GAT Lab | 49370275069 | 2 passed |
| RID Package Build | 49370275076 | Passed |
| RID v3 Storage Prototype | 49370275229 | 326 passed; Ruff checks passed |
| RID Benchmark and Tests | 49370275257 | 1,168 passed, 11 skipped |

The PyTorch backend sub-suite reported 37 passed and 1 skipped. Aggregate
skip reasons are not individually attributed by the workflow logs. These
current-head runs are distinct from the six successful runs recorded above
for the source/test candidate `8e72dc8…`. The focused re-review verified
the exact current PR head, its ancestry, and the current-head CI evidence.

### Remaining before Phase 0 can be formally closed

- Complete a separate independent package/supply-chain review, or obtain an
  explicit project-governance decision that defines the existing automated
  artifact/import/SBOM evidence plus the completed AI review as sufficient.
  The current AI review is not a human specialist sign-off or security
  certification.
- Preserve the exact-head CI run IDs and the unresolved aggregate skip-reason
  limitation; do not invent attributions for skips.
- Preserve all accepted technical limitations above; do not convert
  conditional findings into broader correctness, security, or memory
  guarantees.
- Keep PR #244 unmerged until the user explicitly authorizes a merge.

No neural-network layers, transformer engine, stable V3 release, tag, or
publication should be promoted on the basis of this Phase 0 conditional pass.
