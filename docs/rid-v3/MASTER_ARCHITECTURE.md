# RID v3 — Master Architecture

**Status:** Research and architecture proposal  
**Target implementation:** RIDPy 3.x  
**V2 source candidate:** RIDPy 2.0.0 remains separate and unpublished  
**Branch:** `research/rid-v3-native-ai-architecture`

## 1. Purpose

RID v3 is a long-term programme to develop an independently engineered AI and intelligence framework. RID must own the computational foundations on which its models execute and learn: numerical primitives, tensor storage and operations, automatic differentiation, neural-network abstractions, transformer components, optimization, training, inference, serialization, and its structural-intelligence systems.

RID v3 is not a wrapper around another machine-learning framework. It is also not a claim that the framework already possesses general intelligence, autonomous self-improvement, or superior learning performance. Those are not established by architecture documents or software tests.

**Research identity:** RID Architecture defines the scientific questions and architecture. **Implementation:** RIDPy implements reviewed and validated parts of that architecture.

## 2. Non-negotiable independence requirement

The core runtime must not require or delegate its foundational computation to:

- PyTorch
- TensorFlow
- JAX
- NumPy
- An external automatic-differentiation engine
- An external neural-network runtime

This requirement covers both direct and transitive runtime dependencies. An external package may be used in development-only reference tests, optional import/export adapters, or optional interoperability tools, but must not be required to install, import, execute, train, or infer with the RID core.

A dependency audit must distinguish:
1. runtime dependencies;
2. build-time tools;
3. development and test references;
4. optional interoperability adapters.

The absence of a dependency is not itself proof of computational correctness or performance.

## 3. Architecture overview

The architecture separates execution, computation, model construction, and intelligence research.

### L0 — Execution substrate

Owns resource and execution mechanics:
- CPU execution and scheduling;
- memory allocation, ownership, and lifetime;
- thread and parallel-work management;
- device abstraction and capability discovery;
- kernel dispatch and error propagation;
- deterministic execution controls where feasible.

CPU is the first required backend. Additional devices are introduced only behind explicit backend contracts and conformance tests.

### L1 — Numerical and tensor foundation

Owns:
- scalar and array data types;
- numerical primitives and stable elementary functions;
- tensor metadata, storage, strides, and views;
- indexing, slicing, broadcasting, reductions, and linear algebra;
- native operation kernels;
- automatic differentiation and gradient lifecycle.

This layer must remain usable without any neural-network or model package.

### L2 — Structural representation

Owns representations of concepts, entities, relations, dependencies, constraints, processes, and transformations. It must support explicit semantics and provenance rather than treating all knowledge as opaque model parameters.

### L3 — Adaptation and transfer

Owns task-conditioned adaptation, transfer mechanisms, generalization experiments, and controlled updates. It must expose measurable task boundaries, baselines, and retention checks.

### L4 — Experience and knowledge

Owns persistent knowledge and experience, versioning, provenance, revision, conflict handling, and retention. Storage mechanisms must not silently convert untrusted observations into verified facts.

### L5 — Evaluation and governance

Owns experiment definitions, independent evaluation, regression checks, evidence records, safety constraints, approval policies, and rollback requirements.

### L6 — Recursive development controller

Studies and coordinates improvement of learning and development processes. It may propose candidate changes, but changes must pass isolated tests, held-out evaluation, retention checks, and explicit governance before adoption. It must not silently rewrite its own trusted foundations.

### Model and learning systems above L0–L1

The native AI stack is composed from the foundation:
- neural-network modules and parameter systems;
- attention and transformer architectures;
- losses, optimizers, and training orchestration;
- data pipelines and tokenization;
- model serialization, checkpoints, and inference.

These are dependent subsystems, not part of the tensor engine itself.

## 3.1 Phase 0 technical contracts

The initial tensor semantics are intentionally narrower than the eventual architecture:
- [Tensor Semantics — Initial Contract](TENSOR_SEMANTICS.md) defines the first CPU, dense, contiguous owning-tensor contract and validation requirements.
- [ADR-0001 — Initial CPU Tensor Storage Strategy](decisions/ADR-0001-tensor-storage.md) defines the candidate comparison and evidence needed before selecting storage.
- [Storage experiment results](STORAGE_EXPERIMENT_RESULTS.md) records the first controlled comparison and the provisional `array.array('d')` selection.
- The research-only implementation and tests live in `prototypes/rid_v3/` and `tests/rid_v3/`; they are not part of the RIDPy 2.0.0 runtime API.

Long-term capabilities listed below are roadmap requirements, not claims about Phase 0 support. The Phase 0 contract takes precedence for the first prototype.

## 4. Native AI stack

### 4.1 Numerical engine

Define supported scalar types, promotion rules, overflow behavior, rounding behavior, stable elementary functions, random-number generation, and reproducibility guarantees. Start with a small, testable dtype set rather than claiming broad precision support prematurely.

### 4.2 Tensor engine

Required initial semantics:
- arbitrary rank, including scalar and empty tensors where explicitly supported;
- shape, strides, offset, dtype, and device metadata;
- contiguous storage and non-contiguous views;
- indexing, slicing, transpose, reshape, and broadcast views;
- elementwise operations and reductions;
- vector and matrix operations, including matrix multiplication;
- explicit ownership, aliasing, mutation, and lifetime rules;
- safe conversion and validation of input data.

The public API must not expose unsafe memory behavior as ordinary convenience functionality.

### 4.3 Kernel engine

Implement CPU reference kernels first. Establish correctness before optimizing. Kernel families include elementwise arithmetic, comparisons, reductions, matrix multiplication, gather/scatter where justified, normalization primitives, and later convolution and attention kernels.

Optimized kernels must be checked against a slower, transparent reference implementation over randomized and adversarial shapes and values.

### 4.4 Automatic differentiation

Implement RID-owned forward- and reverse-mode automatic differentiation. Define:
- differentiable operation contracts;
- primal and tangent/cotangent semantics;
- graph node and saved-value lifetime;
- gradient accumulation and clearing;
- leaf and non-leaf gradient policy;
- graph retention and repeated-backward behavior;
- mutation/version checks;
- non-differentiable operations and explicit error behavior;
- higher-order differentiation scope and limitations.

Numerical finite differences are a test oracle for selected smooth functions, not a substitute for analytic derivative rules or proof of correctness.

### 4.5 Neural-network engine

Provide RID-owned modules, parameters, buffers, initialization, activations, normalization, dense layers, embeddings, losses, residual composition, and later convolutional/recurrent components. The module system must use the RID tensor and autograd APIs exclusively in its native implementation.

### 4.6 Transformer engine

Build attention and transformer blocks only after tensor and autograd contracts are stable. Initial targets include scaled dot-product attention, masks, multi-head attention, positional representations, feed-forward blocks, residual paths, normalization, encoder and decoder blocks, causal language-model paths, and generation.

Variants and efficiency improvements must be separately specified and benchmarked; no particular transformer variant is assumed to be superior.

### 4.7 Optimization, training, and inference

Implement parameter groups, SGD and momentum, Adam-family methods, learning-rate schedules, gradient clipping, batching, training/evaluation loops, checkpointing, deterministic controls where possible, model loading, inference, and generation. Distributed training, mixed precision, GPU execution, and compilation are later milestones.

### 4.8 Data and model infrastructure

Own dataset interfaces, data transformations, batching contracts, tokenizer interfaces, vocabulary/model configuration, serialization formats, checkpoint integrity, and inference input/output contracts. Third-party data access and dataset licensing remain separate concerns.

## 5. Structural intelligence and existing research

Existing RID concepts and modules — ASSE, SDPE, SFS, LKR, CKEE, and FLIS — are candidates for review, not automatically accepted v3 components.

For each component, record:
- the exact problem it addresses;
- formal definitions and assumptions;
- implementation boundaries;
- evidence and counter-evidence;
- correctness and reproducibility tests;
- relationship to existing literature;
- known limitations and open questions;
- whether it is retained, redesigned, deferred, or retired.

Existing S1–S6 scientific claims must not be promoted to established results. Prior negative, mixed, or inconclusive results must remain visible.

## 6. Proposed package boundaries

Names are provisional and must follow dependency analysis:

```text
rid/
  core/
  runtime/
  numerics/
  tensor/
  kernels/
  autograd/
  nn/
  transformer/
  optim/
  train/
  data/
  models/
  inference/
  serialization/
  representation/
  knowledge/
  adaptation/
  evaluation/
  governance/
  recursive/
```

The import graph must be acyclic at the package-layer level. The lowest layers must not import model, training, or intelligence modules.

## 7. Language and implementation strategy

Python is the initial public API and orchestration language. A native systems language may be introduced for memory management and performance-critical kernels after a prototype demonstrates a concrete need. Rust is a candidate, not a predetermined requirement.

The project must not choose a language or rewrite a subsystem solely for novelty. A pure-Python reference path can be valuable for transparency and testing even if optimized kernels later use native code.

### Forward roadmap: RID v4 multilingual packages

RID v4 has a separate goal of releasing supported packages for multiple programming-language ecosystems. This is not a reason to broaden v3 prematurely: v3 must first stabilize the native computational contracts. V4 packages must conform to shared language-neutral specifications, interoperability formats, and cross-language conformance tests; API resemblance alone is insufficient. Candidate ecosystems, package names, implementation boundaries, and release order remain open pending evidence. See [RID v4 — Multilingual Package Release Strategy](../rid-v4/MULTILINGUAL_PACKAGE_STRATEGY.md).

## 8. Verification gates

No subsystem is considered complete because its API exists.

- **Numerics:** reference-value tests, edge cases, overflow/underflow behavior, deterministic fixtures.
- **Tensor:** shape/stride invariants, view/alias tests, broadcasting, mutation safety, randomized operation tests.
- **Kernels:** parity with transparent reference implementations, adversarial dimensions, numerical error characterization.
- **Autograd:** analytic examples, finite-difference checks, chain-rule compositions, accumulation, graph lifetime, mutation checks, higher-order tests where claimed.
- **NN:** forward and gradient checks, parameter updates, tiny overfit tasks, serialization round trips.
- **Transformers:** attention reference tests, mask correctness, causal invariants, gradient checks, tiny language-model training.
- **Training/inference:** reproducibility boundaries, checkpoint resume, train/eval separation, generation invariants.
- **Intelligence systems:** preregistered tasks, appropriate baselines, held-out evaluation, retention measures, uncertainty reporting, and independent replication where feasible.
- **Recursive development:** candidate isolation, regression and retention gates, immutable audit records, rollback tests, and explicit approval.

Correctness, performance, scientific validity, and security are separate claims and require separate evidence.

## 9. Migration from RIDPy 2.0.0

RIDPy 2.0.0 remains an unpublished V2 source candidate and is unchanged by this planning work. V3 is developed on separate branches and documented as experimental until it meets release criteria.

Each v2 subsystem is individually audited. Reuse only validated algorithms and components; redesign incompatible interfaces. Do not preserve a v2 interface merely for compatibility if it undermines the v3 architecture. Provide migration documentation when implementation begins.

## 10. Development phases

The authoritative phase-by-phase implementation sequence, work packages, verification system, CI policy, immediate task queue, and release gates are maintained in the [RID v3 Full Development Roadmap](DEVELOPMENT_ROADMAP.md). That roadmap is the execution plan; this document remains the architecture reference.

0. Requirements, mathematical specification, dependency policy, threat model, and architecture review.
1. Numerical semantics and memory model.
2. Tensor metadata, storage, views, and CPU reference operations.
3. Core tensor kernels and correctness/performance baselines.
4. Forward- and reverse-mode automatic differentiation.
5. Neural-network modules, parameters, and losses.
6. Optimizers and deterministic small-scale training.
7. Attention and transformer building blocks.
8. Data, tokenization, model formats, and inference.
9. Structural knowledge, adaptation, and experience integration.
10. Evaluation/governance and recursive development research.
11. Performance, security, documentation, compatibility, and stable release gates.

Each phase has explicit entry criteria, exit criteria, and a decision record. No phase is advanced solely to meet a calendar target.

## 11. Definition of success

A future RIDPy v3 release should demonstrate, rather than merely claim:
1. installation and core execution without external numerical/ML frameworks;
2. correct native tensor operations and documented semantics;
3. validated RID-owned automatic differentiation;
4. training of useful small neural networks with RID's own engine;
5. transformer forward/backward execution and reproducible small-scale training;
6. model serialization, restoration, and inference;
7. integrated structural knowledge and adaptation experiments;
8. measured retention and transfer behavior against matched baselines;
9. controlled, auditable evaluation of candidate process improvements;
10. stable APIs, documentation, security review, and reproducible builds.

These are target outcomes, not current capabilities.

## 12. Decision log and unresolved questions

The following are deliberately not frozen:
- exact supported dtype set and promotion rules;
- tensor ownership, aliasing, and mutation model;
- pure Python versus native storage implementation;
- thread scheduling and parallel execution strategy;
- graph representation and autograd API;
- higher-order differentiation scope;
- GPU backend timing and interface;
- transformer variants and tokenizer scope;
- model serialization format;
- package/module names and public API stability.

Each decision must be supported by requirements, prototypes, tests, and documented trade-offs.

## 13. Governing principle

**RID Architecture defines the research. RIDPy implements reviewed and validated parts of it.**

RID v3 must own the computational foundations it claims to provide, expose limitations honestly, and accept an improvement only when evidence supports it.
