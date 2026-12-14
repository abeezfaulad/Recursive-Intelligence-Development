# RID v3 Package Boundary and V2 Dependency Audit

**Status:** Preliminary source/manifest audit; not a complete transitive dependency audit  
**Audited branch:** `research/rid-v3-phase1-implementation`  
**Purpose:** Preserve the unpublished RIDPy 2.0.0 V2 source-candidate contract while ensuring RID v3 becomes an independently installable, framework-owned runtime.

## 1. V2 distribution boundary

The repository root `pyproject.toml` is the RIDPy V2 distribution manifest:

- Distribution name: `ridpy`
- Version: `2.0.0`
- Required runtime dependency: `rfc8785==0.1.4`
- Optional extras:
  - `structural`: NumPy
  - `nn`: NumPy
  - `torch`: NumPy and PyTorch
  - `gnn`: NumPy, PyTorch, PyTorch Geometric, and scikit-learn
  - `dev`: test/build tools plus NumPy

V2 source inspection confirms that NumPy and PyTorch imports are lazy in the neural backend modules. The top-level `rid` API imports the `rid.nn` namespace and its PyTorch adapter module, but that adapter imports PyTorch only when its runtime is requested. The NumPy model imports NumPy inside its backend accessor. Optional GNN benchmark modules are also separated from the base dependency set.

This is intentional V2 behavior. Do not remove or rewrite V2 optional backends as part of V3 development.

## 2. V2 import inventory (initial search)

The source search identified:
- NumPy in the optional NumPy MLP backend and research/benchmark modules.
- PyTorch in the optional PyTorch MLP backend, interaction network, and optional GNN laboratory.
- PyTorch Geometric in the optional GNN laboratory.
- scikit-learn in the optional GNN dependency group.
- No source import hits for JAX, TensorFlow, or SciPy in the search results.

The repository's research and benchmark modules are not all part of the V2 core import path. This search is a discovery aid, not proof that every dynamic, aliased, generated, or transitive import has been found.

## 3. V3 runtime boundary

V3 must not import or depend on:
- the legacy `rid` V2 package;
- NumPy, PyTorch, TensorFlow, JAX, SciPy, Keras, scikit-learn, or PyTorch Geometric as core runtime computation providers;
- external automatic-differentiation or neural-network frameworks.

V3 owns tensor storage and semantics, numerical kernels, automatic differentiation, neural-network layers, optimizers, attention/transformer operations, training, and inference. Third-party tools may be used for development, independent testing, interoperability, and optional adapters, but not as required runtime foundations.

The current `prototypes/rid_v3` tree is deliberately separate from `src/rid`. The current source-import test statically scans V3 prototype Python files and a subprocess test blocks known forbidden imports while exercising tensor operations and backward. It now also blocks imports of the legacy `rid` namespace.

## 4. Packaging decision

Do not change the root V2 `pyproject.toml` or describe `ridpy==2.0.0` as a published release; it remains an unpublished source candidate.

Before a distributable V3 package is created:
1. Choose a separate distribution name and import namespace; do not assume they must be identical.
2. Create an isolated V3 build manifest and package source root.
3. Define the exact Python support range and build backend.
4. Keep V3 core runtime dependencies empty or limited to audited standard-library/native-runtime requirements.
5. Make optional interoperability adapters separate extras with clear import boundaries.
6. Build the wheel and sdist in a clean environment with all prohibited frameworks absent.
7. Inspect wheel metadata and generated SBOM; verify no prohibited direct or transitive runtime dependencies.
8. Test imports and representative operations in an environment where prohibited packages are unavailable.
9. Verify that importing V3 does not import V2 modules and importing V2 remains unchanged.

No V3 distribution name, package version, or release target is approved by this document.

## 5. Remaining audit work

The following are still required:
- Exhaustive branch-pinned scan of all V2 Python source and optional modules, including aliased and computed dynamic imports.
- Import-graph tracing for normal `import rid` and each optional extra.
- Resolve declared extras against the actual lockfiles and installed dependency graph.
- Review package build inclusion/exclusion rules so prototypes cannot accidentally ship in the V2 wheel.
- Implement a V3-only manifest and clean-install CI workflow.
- Generate and review a V3 runtime SBOM and license inventory.
- Independent review of the package boundary.

## 6. Conclusion

The available evidence supports keeping RIDPy V2 as-is: its core required dependency set is small, while NumPy/PyTorch-based model and research functionality is optional. It does **not** establish a completed repository-wide or transitive audit. V3's prototype code is separated and has a growing import guard, but a separately packaged V3 distribution does not yet exist.
