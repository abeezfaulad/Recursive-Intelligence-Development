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

The repository-level verification stack includes exact-rational rectangular
matrix multiplication forward/VJP references, division VJP boundary cases,
subnormal and large reduction cotangents, and deterministic randomized scalar
DAG comparisons against an independent dual-number oracle. Each generated DAG
includes trainable/trainable multiplication and division edges. These are
repository tests, not additional runtime dependencies or packaged features.

The final independent AI technical review inspected PR #244 at exact head
`55030a7de1e715c2b1887a639b88317948c9e4a5696e628d5b45f26d73820320` and
returned **CONDITIONAL PASS**. It accepted the supported first-order VJP
formulas, graph lifecycle evidence, engine-managed logical-payload budget, and
V3 distribution boundary within their documented limits. It also verified all
six configured workflows on that exact head:

- Python compatibility: run 49357475692, Python 3.10–3.13 passed.
- Package build: run 49357475855, passed.
- Benchmark and tests: run 49357475801, 1,164 passed / 11 skipped.
- Optional GCN-GAT: run 49357475671, 2 passed.
- V3 storage prototype: run 49357475645, 326 passed and Ruff checks passed.
- V3 distribution isolation: run 49357475898, Python 3.10–3.13 passed.
- PyTorch backend sub-suite: 37 passed / 1 skipped.

The review identified SQLite timeout semantics and error-code precedence
qualifications. The follow-up closeout work documents that the 30-second Python
retry deadline is not a strict total constructor SLA, makes numeric SQLite
error codes authoritative when present, and adds retry-exhaustion cleanup,
error-classification, and synchronized WAL-boundary regression tests. The
closeout candidate at exact head
`8e72dc848ab71d7f6da10a2a2d0b6382692703f34191181f174e42e4a3a5e71b` passed
all six configured workflows: Python compatibility run 49369794536,
distribution isolation run 49369794520, benchmark/tests run 49369794429
(1,168 passed / 11 skipped), optional GCN-GAT run 49369794417 (2 passed),
storage prototype run 49369794544 (326 passed; Ruff checks passed), and
package build run 49369794482. The PyTorch backend sub-suite reported
37 passed / 1 skipped. Aggregate skip reasons are not individually attributed
by the workflow logs. A focused read-only independent re-review was completed on 15 December
2026. It returned **CONDITIONAL PASS** for the SQLite closeout and reconfirmed
the bounded Phase 0 foundations. The review verified the current PR head
`bff8a0574f9fe6d759b38c1fc28c384add2ef09c109cb9ff48f56d9594669957` and
all six exact-head workflow runs: Python compatibility 49370275241,
distribution isolation 49370275186, optional GCN-GAT 49370275069, package
build 49370275076, storage prototype 49370275229, and benchmark/tests
49370275257 (1,168 passed / 11 skipped; PyTorch backend 37 passed / 1 skipped).
The current head is a documentation-only follow-up on source/test candidate
`8e72dc848ab71d7f6da10a2a2d0b6382692703f34191181f174e42e4a3a5e71b`.

A separate independent package/supply-chain review remains outstanding before
formal Phase 0 acceptance, unless project governance explicitly accepts the
existing automated artifact/import/SBOM evidence and AI review as sufficient.
This review is an AI technical assessment, not a GitHub approval, human
specialist sign-off, or security certification. The package remains a
research distribution candidate, not a complete RID V3 runtime or stable
public API. PR #244 remains open, draft, and unmerged. No merge, release, or
tag is authorized.
