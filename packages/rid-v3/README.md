# RID V3 Core — research distribution candidate

This directory builds a **separate, experimental Python distribution** named
`rid-v3-core`, importing as `rid_v3`. It does not modify the root RIDPy V2
manifest, package namespace, extras, or release configuration.

## Scope and public API

The distribution packages the current V3 CPU prototype layers:

- `Tensor`, `TensorEngine`, and float64 storage.
- `MemoryBudget`, `Reservation`, and allocation categories for persistent,
  autodiff, and temporary payload reservations.
- Elementwise arithmetic, reductions, dot, and rank-two matrix multiplication.
- First-order reverse-mode autodiff with engine-scoped synchronization and
  explicit workspace release.

The public import surface is exported from `rid_v3`. The package is not a
complete RID V3 runtime, production library, validated scientific result, or
stable public API. Higher-order autodiff, forward-mode autodiff, accelerator
backends, and broad tensor semantics are not included.

The runtime dependency set is intentionally empty and uses only the Python
standard library. No optional or development dependencies are declared by the
distribution. The build backend is setuptools; the CI build frontend and its
supporting tooling are separately pinned in `tools/build-requirements.txt`.
The CI records its complete build environment with `pip freeze --all`, and
includes those versions as build-scope-only SBOM components. They are not
runtime dependencies.

## Build locally

From this directory, use Python 3.10 or later for the audit tooling:

```bash
python -m pip install -r tools/build-requirements.txt
python -m pip freeze --all > build-dependencies.txt
python -m build --no-isolation
python tools/audit_dependencies.py
python tools/verify_artifacts.py dist
python tools/build_sbom.py dist
python tools/verify_sbom.py dist
```

## Isolation and supply-chain checks

CI installs the wheel with `--no-deps` in a fresh virtual environment,
checks exact wheel and sdist file allowlists, verifies empty runtime metadata,
and installs import guards for direct and `importlib`-based loads of V2 and
external numerical/ML runtimes. The CycloneDX SBOM contains hashes for the
actual wheel, sdist, and every wheel package member; a separate verifier
recomputes those hashes and checks the frozen build-environment inventory.

Static AST and metadata analysis plus runtime import guards provide
reproducible evidence for this distribution. They are not a proof against
arbitrary Python code execution or deliberate reflective bypasses.

## Memory and numerical limitations

Engine-owned tensors reserve their packed float64 payload and engine-managed
autodiff/workspace payloads against one shared logical budget. Scratch workspaces
have explicit release; persistent tensor payload reservations are released when
the allocation owner is finalized, so exact reclamation timing follows the
Python runtime garbage-collection semantics. The legacy
`Tensor.from_flat(..., engine=None)` path remains deliberately unbudgeted.
The budget does not measure process RSS, Python object/graph overhead,
allocator capacity/header overhead, or interpreter memory. The single-tensor
ceiling is also retained as a local allocation guard.

Float64 operations follow Python's binary64 behavior; this prototype does not
provide arbitrary-precision arithmetic or a formal error bound. Ordinary
ownership-reference reassignment is guarded, but that is an integrity
safeguard rather than a security boundary.

The package is a distribution experiment for Phase 0. Do not publish it or
describe it as a complete RID V3 runtime without the remaining review gates.


## Phase 0 verification status

The repository-level verification stack also includes exact-rational
rectangular matrix multiplication forward/VJP references, division VJP
boundary cases designed to expose avoidable intermediate overflow and
underflow, subnormal and large reduction cotangents, and deterministic
randomized scalar DAG comparisons against an independent dual-number oracle,
including trainable/trainable multiplication and division edges.
These are repository tests, not additional runtime dependencies or packaged
features.

An independent AI technical review of the earlier candidate returned
CONDITIONAL PASS for the first-order VJPs, graph behavior, engine-managed
payload budget, and V3 distribution boundary within their documented limits.
The review also identified audit-traceability and numerical-documentation
corrections that are being integrated. This is not a GitHub approval or human
specialist sign-off. All six configured workflows passed on integrated head
`c3b2fa3007463c9d435667a09709e9a90b7b9bb4ac9c8efae1f914aea0c84d93`.
The independent review covered its parent candidate, so a read-only follow-up
review of this exact integrated head remains pending before Phase 0 can close.
