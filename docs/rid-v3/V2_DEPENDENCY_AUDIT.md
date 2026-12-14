# RID v3 — RIDPy v2 Dependency Baseline and Independence Plan

**Status:** Initial repository audit; source-level import audit still required  
**Purpose:** Separate current V2 facts from V3 architectural requirements  
**Reviewed inputs:** `pyproject.toml`, `docs/architecture/AI_ENGINE_V0_1.md`, repository README

## 1. Executive summary

RIDPy 2.0.0 is not currently a native AI framework. Its package metadata defines a small base runtime dependency and several optional extras. Its early model API provides a NumPy MLP backend and a PyTorch MLP backend. The documented implementations do not provide RID-native tensor or automatic-differentiation primitives.

RID v3 must not inherit these backend assumptions as its computational foundation. V3 must implement its own numerical, tensor, kernel, and automatic-differentiation systems and build its neural-network and transformer systems on those native primitives.

This document is a metadata/documentation audit, not yet a complete source-code import graph or software bill of materials.

## 2. V2 package metadata observed

The V2 `pyproject.toml` currently declares:

### Base runtime dependency

- `rfc8785==0.1.4`

No NumPy, PyTorch, TensorFlow, or JAX dependency is declared in the base dependency list.

### Optional dependency groups

| Extra | Declared packages | V2 purpose |
|---|---|---|
| `dev` | pytest, ruff, NumPy, build, twine, conditional tomli | Development and testing |
| `structural` | NumPy | Structural/numerical optional functionality |
| `gnn` | NumPy, PyTorch, PyTorch Geometric, scikit-learn | Optional graph-neural-network experiments |
| `nn` | NumPy | Early NumPy MLP backend |
| `torch` | NumPy, PyTorch | Early PyTorch MLP backend |

The exact declarations must be rechecked against the target commit before any future release. Optional extras are still dependencies when explicitly installed; they are simply not required by the base installation.

## 3. V2 model-engine capability boundary

The existing `docs/architecture/AI_ENGINE_V0_1.md` describes:
- a NumPy CPU MLP with explicit backpropagation;
- a PyTorch MLP using PyTorch autograd;
- a backend registry and common model factory;
- classification/regression, SGD, prediction, evaluation, and persistence;
- a limited portable dense-layer parameter snapshot.

It explicitly states that the implementation does not yet provide:
- RID-native tensor primitives;
- RID-native automatic differentiation;
- convolution, recurrent, or attention layers;
- distributed training or mixed precision;
- a public data-loader API;
- graph compilation or runtime optimization.

These are V2 capability boundaries. The V3 architecture must not describe them as already implemented.

## 4. V3 dependency policy

### Prohibited as required computational foundations

The following must not be required at runtime for RID's native core:
- NumPy;
- PyTorch;
- TensorFlow;
- JAX;
- external automatic-differentiation frameworks;
- external neural-network execution runtimes.

The prohibition covers direct imports, transitive runtime dependencies, package extras required for core features, and hidden delegation of tensor/autograd work.

### Permitted categories, subject to review

- Python standard library for core orchestration and utilities.
- Build tools and compilers as build-time dependencies.
- Test-only reference libraries for differential testing, provided tests can clearly separate reference results from RID-native behavior.
- Optional import/export and interoperability adapters, isolated from the core package.
- Native compiler/runtime dependencies for RID-owned kernels, after explicit architecture review.

The policy does not mean that every general-purpose utility must be reimplemented. It specifically prevents external frameworks from owning the computational foundations that RID claims to implement.

## 5. Required V3 dependency verification

A release gate should inspect all of the following:

1. Base `project.dependencies` in package metadata.
2. Optional extras and their dependency closure.
3. Runtime imports in every core package.
4. Transitive dependencies pulled in by core runtime dependencies.
5. Build and test dependencies separately from runtime dependencies.
6. Import behavior in a clean environment with prohibited frameworks absent.
7. Package installation and core smoke tests in that same clean environment.
8. Optional adapter isolation and failure behavior when adapters are not installed.

A static grep alone is insufficient: imports may be indirect, dynamic, or introduced transitively. Conversely, a test-only reference import should not be mistaken for a production runtime dependency.

## 6. Proposed V3 dependency tiers

| Tier | Rule | Examples |
|---|---|---|
| Core runtime | Must be independently installable; no external numerical/ML framework | RID modules and approved minimal runtime utilities |
| Native build | Toolchain required only when building native components | Compiler, linker, packaging backend |
| Development/test | May include independent reference and test tools | pytest; optional NumPy reference tests |
| Interoperability | Optional, isolated, never imported by core | External tensor/model conversion adapters |

A package may move between tiers only through a documented architecture decision and dependency review.

## 7. Migration implications

- Keep V2 extras and behavior stable for the V2 line unless a separate bug fix requires change.
- Do not silently replace the V2 NumPy or PyTorch backend implementation under the existing V2 API.
- Develop V3 native tensors and autograd in new modules with independent contracts.
- Do not use a V2 backend abstraction as a substitute for native V3 tensor semantics.
- Treat conversion from external arrays as an optional boundary adapter, not as the internal representation.
- Keep V2 and V3 release/version claims separate.

## 8. Follow-up source audit

Before implementation, perform a source-level audit that:
- maps imports for `rid` package modules;
- identifies all NumPy and PyTorch import sites;
- classifies each site as core, optional, benchmark, test, or documentation;
- checks import-time behavior when optional packages are absent;
- checks whether core abstractions leak external array/tensor types;
- records any V2 behavior that cannot be reused without framework coupling.

The audit should produce a machine-checkable dependency policy test for V3 once the package layout exists.

## 9. Acceptance criteria

This baseline audit is complete as a metadata/documentation snapshot. The broader V3 independence objective is not complete until:
- the source-level import map exists;
- the V3 core has no prohibited framework runtime dependency;
- clean-environment installation succeeds without those frameworks;
- native tensor and autograd correctness suites pass;
- the package's runtime dependency closure is reviewed and recorded.

**Conclusion:** V2's optional NumPy/PyTorch model backends are historical implementation choices. RID v3's native tensor, autograd, neural-network, and transformer engines must be independently implemented and independently verified.
