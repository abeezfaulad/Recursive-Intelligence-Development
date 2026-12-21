# RID v3 Package Boundary and V2 Dependency Audit

**Status:** V3 core package bootstrap and automated qualification implemented on a dedicated branch; repository-wide V2 transitive audit remains preliminary.  
**Audited package branch:** `rid-v3/core-package-qualification-remote`  
**Prototype baseline:** `8f02bbf34eec2aacf1374f616431dff061cd266d266880bf803a8ca9280c592b`  
**Purpose:** Preserve the RIDPy V2 distribution contract while qualifying an independently installable, RID-owned V3 tensor/autodiff core.

## 1. V2 distribution boundary

The repository root `pyproject.toml` remains the RIDPy V2 distribution manifest:

- Distribution name: `ridpy`
- Version: `2.0.0`
- Required runtime dependency: `rfc8785==0.1.4`
- Optional extras include the existing NumPy, PyTorch, PyTorch Geometric, and scikit-learn functionality.

Those optional backends are intentional V2 behavior. Do not remove or rewrite V2 optional support as part of V3 development. This package branch does not modify the root V2 manifest, `rid` namespace, V2 workflows, or publication configuration.

The V2 inventory below is historical discovery evidence, not a complete transitive or dynamic-import audit. The broader V2 audit remains open.

## 2. V2 import inventory (preliminary)

The earlier source search identified:
- NumPy in the optional NumPy MLP backend and research/benchmark modules.
- PyTorch in the optional PyTorch MLP backend, interaction network, and optional GNN laboratory.
- PyTorch Geometric in the optional GNN laboratory.
- scikit-learn in the optional GNN dependency group.
- No source import hits for JAX, TensorFlow, or SciPy in that search.

This does not prove that every dynamic, aliased, generated, or transitive import has been found. A complete V2 audit still requires branch-pinned import-graph tracing for the base install and each optional extra.

## 3. V3 runtime boundary

V3 core must not import or depend on:
- the legacy `rid` V2 package;
- NumPy, PyTorch, TensorFlow, JAX, SciPy, Keras, scikit-learn, or PyTorch Geometric as core runtime computation providers;
- external automatic-differentiation or neural-network frameworks.

The long-term V3 architecture owns tensor storage and semantics, numerical kernels, automatic differentiation, neural-network layers, optimizers, attention/transformer operations, training, and inference. The current `rid-v3-core` package is deliberately narrower: it contains the CPU typed-tensor and first-order autodiff foundation only. It does not claim that the full V3 AI runtime is complete.

## 4. Implemented package boundary

The research-stage distribution and import namespace are:

- Distribution: `rid-v3-core`
- Initial version: `0.1.0` (research-stage; not published)
- Import namespace: `rid_v3`
- Source root: `packages/rid-v3-core/src/rid_v3`
- Runtime dependencies: none
- Python CI matrix: 3.10, 3.11, 3.12, 3.13, and 3.14

The implementation uses a reviewed-copy strategy from the ten-module `prototypes/rid_v3` baseline. The frozen `SOURCE_MANIFEST.json` records Git blob SHA-256 identifiers. The parity checker verifies the package copy against the prototype source after only the documented internal namespace rewrite.

The separate package project includes its own build metadata, README, Apache-2.0 license, package tests, import/dependency audit, artifact-boundary audit, license inventory, and CycloneDX SBOM generation and verification.

The dedicated workflow builds wheel and sdist artifacts on every supported Python version, installs each artifact in a clean environment, checks import isolation, and runs the complete existing V3 qualification suite against the installed wheel. The temporary test-harness namespace adaptation does not modify repository prototype tests.

The package branch has passed the five-version matrix with 783 installed-wheel V3 qualification tests per Python version (3,915 executions), six package-level tests, clean wheel and sdist installations, and CycloneDX artifact/member hash plus root-reference verification. The adversarial suite adds 13 JVP/VJP adjoint-identity operation families, dtype promotion and integer/IEEE-754 edge cases, concurrent retained-backward accumulation, view-owner lifetime and graph-release checks, malformed RIDT validation, and v1/v2 serialization compatibility. The latest exact-head matrix on documentation commit `015448059bccbe5eb7f7217e7b587c4fc8d9b69b4d642248032fd357ae157b99` passed on Python 3.10–3.14 in [Actions run 50548520856](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/50548520856). No implementation defect was confirmed by this adversarial run; the one initial failure was a test assertion incorrectly calling scalar-only `Tensor.item()` on a rank-one tensor and was corrected in the test. The benchmark-enabled run [50544471958](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/50544471958) passed on Python 3.10–3.14. With 100,000 float64 elements and five repetitions per workload, the measured median peak engine-managed payloads were 800,000 bytes for persistent storage, 3,200,008 bytes for forward operations, and 4,800,024 bytes for forward plus backward. All workloads ended with zero temporary and pending reservations. These are logical payload figures only; Python object overhead, allocator capacity, and process RSS are excluded.

The package is not published to PyPI, and no release credentials or publishing workflow are configured.

## 5. Remaining qualification and reconciliation work

The following items remain open:

- Independent external review of the package boundary, API surface, numerical semantics, and resource-lifetime contract.
- Reconciliation with the separately reported local branch `rid-v3/core-package-bootstrap`; its reported commit `17cf00da0eae19585f9f441ca6a1b9ba324181e702a75c0c675acb3744abfd28` is not present in the remote repository (GitHub returned no commit for that SHA). The remote reconstruction must not be assumed to be byte-for-byte identical to the local bootstrap.
- Review of the generated SBOM and license/provenance inventory, including confirmation of contributor and source-license provenance.
- Squash the incremental PR history at merge time; do not merge until the review and local-bootstrap reconciliation are complete.
- Continue the broader V2 transitive/import audit separately without changing V2 behavior.

The package's 0.1.0 version and empty runtime dependency declaration describe this research package only. They do not establish stable API compatibility, production readiness, or completion of the full RID v3 architecture.

## 6. Conclusion

The isolated V3 core package now exists on a dedicated remote branch with a frozen source-copy boundary and a cross-version qualification workflow. The evidence supports the intended separation between `rid_v3` and RIDPy V2's `rid` namespace, while preserving V2's existing optional framework support.

This is a package/bootstrap milestone, not a stable RID v3 release. Do not publish or merge it until exact-head CI, independent review, package provenance review, and local-bootstrap reconciliation are complete. The broader V2 transitive audit also remains incomplete.
