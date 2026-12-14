# RID v3 — V2 Source Import Audit (Initial)

**Status:** Initial source-level import-path review; not a complete transitive dependency proof  
**Baseline commit:** `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Scope:** Current V2 Python source paths related to NumPy and PyTorch, plus the public import chain

## 1. Findings

The current V2 public package is designed to import without requiring NumPy or PyTorch at ordinary core import time, but V2 does contain optional backend and benchmark modules that use those libraries.

This is a compatibility property of V2, not the V3 architecture. V3 must have its own native tensor and differentiation implementation rather than reusing these backend wrappers.

## 2. Public import chain

- `src/rid/__init__.py` imports the stable public API from `rid.api`.
- `src/rid/api.py` re-exports model classes and factory functions from `rid.nn`.
- `src/rid/nn/__init__.py` imports the backend registry, NumPy model class, state types, PyTorch model class, FLIS helpers, and interaction-network class.
- The inspected model/backend wrapper modules defer actual NumPy/PyTorch imports until model construction or operation methods call their lazy loader.

**Implication:** module-level re-export of an optional backend class does not, by itself, prove the backend framework is imported. Clean-environment import tests remain necessary. The V3 core should avoid relying on this style of optional-backend indirection for its own native computation.

## 3. Observed NumPy source locations

Representative matches from repository code search include:

| Path | Observed use | Initial classification |
|---|---|---|
| `src/rid/nn/model.py` | Lazy `import numpy` in the NumPy MLP loader | Optional V2 model backend |
| `src/rid/nn/torch_backend.py` | NumPy used in portable model-state transfer | Optional V2 backend interoperability |
| `src/rid/benchmarks/gnn_fewshot.py` | NumPy arrays and numerical operations | Benchmark/research |
| `src/rid/benchmarks/retention_bounds.py` | NumPy numerical operations | Benchmark/research |
| `src/rid/benchmarks/paired_inference.py` | NumPy statistical calculations | Benchmark/research |
| `src/rid/benchmarks/gnn_lab/*` | NumPy arrays for optional graph experiments | Optional research lab |
| `src/rid/benchmarks/structural_transfer.py` | Guarded optional NumPy import | Optional simulation |
| `src/rid/benchmarks/structural_baselines.py` | Guarded optional NumPy import | Optional simulation/baselines |
| `examples/rid_mlp_quickstart.py` | NumPy data generation | Example |

This is a representative inventory from search results, not a guarantee that every NumPy use has been found.

## 4. Observed PyTorch source locations

| Path | Observed use | Initial classification |
|---|---|---|
| `src/rid/nn/torch_backend.py` | Lazy PyTorch import and native PyTorch MLP | Optional V2 model backend |
| `src/rid/nn/interaction_net.py` | Lazy PyTorch import and DeepSets-style scorer | Optional V2 research model |
| `src/rid/benchmarks/gnn_lab/models.py` | Module-level optional PyTorch/PyG imports | Optional graph research lab |
| `src/rid/benchmarks/gnn_lab/synthetic.py` | Lazy PyTorch/PyG imports in optional runner | Optional graph research lab |

Search also found PyTorch tensor construction in optional graph benchmark paths and a PyTorch-based experimental study. These do not establish that the V2 base import requires PyTorch.

## 5. V2 package metadata cross-check

The V2 base dependency list contains `rfc8785==0.1.4`. NumPy and PyTorch appear in optional extras such as `dev`, `structural`, `gnn`, `nn`, and `torch`.

The metadata and source review are consistent with the documented V2 design: the core package can be installed without the neural frameworks, while optional model/research capabilities require their corresponding extras.

## 6. V3 architectural consequences

1. Do not import V2 `RIDModel` or `RIDTorchModel` as V3 tensor or neural primitives.
2. Do not use NumPy arrays or PyTorch tensors as internal V3 storage types.
3. Define RID-owned tensor metadata, storage, ownership, operations, and error semantics.
4. Define RID-owned differentiation contracts and derivative rules.
5. Isolate optional external conversion adapters at explicit boundaries.
6. Keep V2 optional backends intact for the V2 release line; do not remove them as part of this research branch.
7. Add V3 clean-environment tests proving that import, tensor execution, differentiation, and later model training work with prohibited frameworks absent.

## 7. Limitations of this audit

This report is not a complete static dependency graph, full repository-wide exhaustive search, or runtime import trace. GitHub code search returns bounded matches and may omit dynamically imported or indirectly referenced code. It also does not inspect every transitive dependency or every optional entry point.

Before V3 implementation is considered dependency-independent, supplement this report with:
- exhaustive tracked-source scanning;
- AST/import-graph analysis;
- clean virtual-environment installation and import tests;
- runtime module tracing for core workflows;
- package metadata and transitive dependency inspection;
- explicit tests with NumPy, PyTorch, TensorFlow, and JAX unavailable.

## 8. Conclusion

V2's optional NumPy and PyTorch components are isolated from the intended lightweight core import path, but they are not RID-native computation. RID v3 must implement and verify its own numerical, tensor, and automatic-differentiation foundations. This audit informs that redesign; it does not certify V2 or V3 as fully dependency-independent.
