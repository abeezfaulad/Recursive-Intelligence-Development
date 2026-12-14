# RID v3 — RIDPy v2 Dependency Baseline and Independence Plan

**Status:** Active-source import inventory and declared-extra mapping complete for the audited V2 snapshot; resolved dependency closure recorded for Linux x86_64 / CPython 3.11.18. Cross-platform/all-supported-Python hash-lock coverage remains partial.  
**Purpose:** Separate current V2 facts from V3 architectural requirements  
**Reviewed inputs:** `pyproject.toml`, `docs/architecture/AI_ENGINE_V0_1.md`, repository README

## 1. Executive summary

RIDPy 2.0.0 is not currently a native AI framework. Its package metadata defines a small base runtime dependency and several optional extras. Its early model API provides a NumPy MLP backend and a PyTorch MLP backend. The documented implementations do not provide RID-native tensor or automatic-differentiation primitives.

RID v3 must not inherit these backend assumptions as its computational foundation. V3 must implement its own numerical, tensor, kernel, and automatic-differentiation systems and build its neural-network and transformer systems on those native primitives.

This document combines the original V2 metadata baseline with the completed, bounded active-source import inventory and one pinned transitive-resolution snapshot. It is not a universal all-platform lock or a security certification.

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

## 8. Original follow-up source-audit plan (superseded)

The following was the original audit plan. Its active-source inventory and declared-extra mapping are now addressed in sections 10–12; cross-platform hash-lock coverage remains partial. The original plan was to:
- maps imports for `rid` package modules;
- identifies all NumPy and PyTorch import sites;
- classifies each site as core, optional, benchmark, test, or documentation;
- checks import-time behavior when optional packages are absent;
- checks whether core abstractions leak external array/tensor types;
- records any V2 behavior that cannot be reused without framework coupling.

The audit should produce a machine-checkable dependency policy test for V3 once the package layout exists.

## 9. Original acceptance criteria and current status

The original baseline was complete as a metadata/documentation snapshot. The V2 source-level inventory and bounded closure are now recorded in sections 10–12. The separate V3 independence objective is assessed in the V3 package audit and still requires its own gates. Its original criteria were:
- the source-level import map exists;
- the V3 core has no prohibited framework runtime dependency;
- clean-environment installation succeeds without those frameworks;
- native tensor and autograd correctness suites pass;
- the package's runtime dependency closure is reviewed and recorded.

**Conclusion:** V2's optional NumPy/PyTorch model backends are historical implementation choices. RID v3's native tensor, autograd, neural-network, and transformer engines must be independently implemented and independently verified.


---

## 10. Completed active-source import and declared-extra inventory

**Audit snapshot:** default-branch commit `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`.  
**Scope:** active V2 Python source under `src/rid`, root `pyproject.toml`, declared extras, committed Python supply-chain lock, and the supply-chain workflow.

### Declared dependency groups

| Install target | Declared direct dependencies | Runtime role |
|---|---|---|
| Base | `rfc8785==0.1.4` | FLIS v2 canonical-JSON adapter |
| `[structural]` | `numpy>=1.26` | NumPy-backed structural benchmark utilities |
| `[nn]` | `numpy>=1.26` | NumPy MLP backend |
| `[torch]` | `numpy>=1.26`, `torch>=2.2` | Optional PyTorch MLP backend |
| `[gnn]` | `numpy>=1.26`, `torch>=2.2`, `torch-geometric>=2.5`, `scikit-learn>=1.3` | Optional GCN/GAT research lab |
| `[dev]` | `pytest>=8`, `ruff>=0.5`, `numpy>=1.26`, `build>=1.2`, `twine>=5`, conditional `tomli>=2` on Python <3.11 | Test, lint, build and release tooling |

The active V2 metadata has no `ogb` extra. Retired GOOD-PCBA/OGB loaders and adapters are absent from the active V2 source tree and must not be restored without a new data-rights decision.

### Active third-party source import map

| External package | Active source locations / usage | Declared group | Boundary |
|---|---|---|---|
| `rfc8785` | `src/rid/core/flis_v2.py` | Base | Imported by the FLIS v2 adapter and required by normal public API import |
| `numpy` | `src/rid/nn/model.py`, `src/rid/nn/torch_backend.py` (direct NumPy import in the model-state load path); structural and numerical benchmark modules including `structural_baselines.py`, `retention_bounds.py`, and GNN-lab helpers | `nn`, `structural`, `gnn`, `dev` | Model import is deferred until construction; selected benchmark modules import NumPy when those modules are loaded |
| `torch` | `src/rid/nn/torch_backend.py`, `src/rid/nn/interaction_net.py`, GNN-lab model/synthetic modules | `torch`, `gnn` | Import is deferred to backend/model construction or optional GNN entry points |
| `torch_geometric` | `src/rid/benchmarks/gnn_lab/models.py`, `synthetic.py` | `gnn` | Optional GCN/GAT lab only |


The `[gnn]` extra declares scikit-learn, but the audited active `src/rid` tree contains no direct `sklearn` import; treat it as a declared optional dependency with no identified direct source use in this snapshot, not as a confirmed source import. The source search found no active direct runtime import of SciPy, pandas, NetworkX, or Requests under `src/rid`. Standard-library modules cover core orchestration, persistence, serialization, hashing, statistics, and import discovery. `tomli` is a Python 3.10 development/test compatibility dependency, not a runtime dependency.

### Core import behavior

The public facade `src/rid/api.py` imports `rid.nn` classes, but the NumPy and PyTorch implementations defer their third-party imports until model construction/use. The backend registry detects PyTorch availability through `find_spec`; the GNN lab is outside the normal public-facade import path. Therefore the declared base dependency is `rfc8785`, not NumPy, PyTorch, or PyG. The corresponding extras remain necessary when those optional backends or research modules are executed. Although scikit-learn is declared in `[gnn]`, no direct import/use was identified in the audited active source snapshot.

## 11. Resolved transitive dependency closure

The committed `requirements/python-audit-py311-linux.lock` records a **103-distribution, version-pinned** environment for Linux x86_64 / CPython 3.11.18. The supply-chain workflow installs this lock with `--no-deps`, installs the root project with `--no-deps`, runs `pip check`, generates a Python CycloneDX SBOM, and runs `pip-audit`.

The lock captures the union of `[dev]` and `[gnn]`, including the direct dependency union of the declared V2 extras: `rfc8785==0.1.4`, `numpy==2.4.6`, `torch==2.15.0`, `torch-geometric==2.8.1`, and `scikit-learn==1.9.1`, plus their resolved transitive packages and audit/build tools. The latest recorded default-branch supply-chain workflow at the snapshot SHA completed successfully (run `49061482548`).

## 12. Boundaries and conclusion

**Complete for the audited source snapshot:** active V2 third-party source import inventory and mapping to declared extras.  
**Complete for the recorded environment:** resolved transitive dependency closure for Linux x86_64 / CPython 3.11.18 using the committed 103-distribution lock.  
**Still partial:** separate hash-locked closures for every supported Python version and operating system. The lock is version-pinned but has no package hashes and is not portable; dependency ranges in `pyproject.toml` can resolve differently outside this snapshot.

This closes the Phase 0 V2 source-import and bounded dependency-closure inventory requirement. It does not certify every platform's resolution or future advisory status. Independent package/supply-chain review remains required. Keep this V2 audit separate from the V3 `rid-v3-core` package audit: V3's no-runtime-dependency evidence does not remove V2's dependencies.
