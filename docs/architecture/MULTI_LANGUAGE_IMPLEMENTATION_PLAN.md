# RID multi-language implementation plan

**Status (2026-12-08):** Rust and TypeScript finite-set FLIS kernel prototypes and a shared fixture exist. Release-candidate CI passed: Rust workspace tests, TypeScript shared-fixture tests, npm package dry-run, and the Python shared-fixture test within the full Python suite. This establishes only finite-set kernel fixture conformance, not full five-module feature parity or package publication.

The repository now contains a dependency-free Rust crate prototype at `crates/rid-core` and an initial Node.js/TypeScript-typed package at `packages/rid-ts`. Both implement exact finite-set FLIS and Shapley allocation for caller-supplied complete coalition-loss tables. A shared pair fixture is in `spec/v2/fixtures/flis-pair.json`. These are limited kernel prototypes, not complete ports of RID's five modules or neural training stack.  
**Principle:** one RID specification, multiple conforming language implementations. The Python implementation remains the research reference until another implementation passes the same conformance suite.

## Current conformance evidence (2026-12-08)

- Rust: `cargo test --workspace` passed (3 unit tests).
- TypeScript: `node --test` passed (5 tests), including the shared v2 FLIS fixture; `npm pack --dry-run` passed.
- Python: the shared v2 FLIS fixture test is part of the full test suite, which passed in the research-release workflow.
- These tests validate the finite-set FLIS kernel and fixture semantics only. They do not imply full RID module parity, identical RNG streams, published Rust/npm packages, or equivalent neural-training capabilities.

## 1. Language roles

| Layer | Initial language | Role | Release policy |
|---|---|---|---|
| Research/reference API | Python | Experiments, flexible research APIs, NumPy/PyTorch integration | Canonical reference behavior |
| Portable deterministic core | Rust | FLIS finite-set algebra, validated selection, typed state/proposal/evidence records, serialization, deterministic utilities | First non-Python implementation |
| Application SDK | TypeScript | Node.js/browser/server integrations, typed client API | Bind to the same versioned core contract |
| Native interop | C ABI generated from Rust | Stable integration point for C/C++ and other FFI-capable languages | Add only after Rust ABI is stable |
| Future adapters | Go, Java, C++ | Ecosystem-specific adapters if actual demand exists | Not part of the initial v2 release |

Do not independently reimplement the five-module orchestration in every language at first. Start with a small, language-neutral kernel and thin idiomatic SDKs. This limits semantic drift and reduces duplicated safety-critical logic.

## 2. Canonical module boundaries

The portable core should initially own only deterministic, language-neutral operations:

- Typed candidate, intervention, evidence-reference, evaluation, and decision records.
- Exact finite-set FLIS/Möbius dividends and Shapley aggregation.
- Deterministic finite candidate enumeration and ranking.
- Input validation, bounded-value checks, and decision/audit serialization.
- Versioned state/proposal schema and reproducibility metadata.

Keep these outside the portable kernel initially:

- Model training and autodiff (Python/PyTorch first).
- Dataset loaders and benchmark-specific generators.
- SQLite persistence implementation details (provide an interface and keep backend adapters idiomatic).
- GPU kernels and graph-library integrations.
- Neural uncertainty calibration and statistical procedures whose assumptions need explicit experiment-specific configuration.

The core must not silently turn an empirical estimate into a certified bound. Every statistical result must carry its assumptions, sample count, range, confidence level, and method as explicit metadata.

## 3. Cross-language contract

Create a versioned schema directory, for example `spec/v2/`, containing:

1. JSON Schema for all public records.
2. A formal definition of FLIS dividends and utility aggregation.
3. A deterministic ordering rule for candidate IDs and coalition members.
4. Numeric semantics (finite values only, rounding/serialization policy, tolerances).
5. Error codes and validation behavior.
6. Version compatibility rules.
7. Canonical conformance fixtures and expected outputs.

Use JSON as the initial interchange format. Do not assume JSON floating-point serialization alone guarantees bit-identical computation across languages. Specify comparison tolerances for floating-point outputs and exact equality for identifiers, ordering, integer counts, and rational/algebraic identities.

Randomness must be injected, never hidden in global state. For reproducible cross-language fixtures, specify a single PRNG algorithm and seed expansion procedure in the contract, then publish test vectors. Until that is implemented, do not promise that the Python, Rust, and TypeScript simulators reproduce identical random streams.

## 4. Repository layout target

```text
spec/
  v2/
    schema/
    fixtures/
    FLIS.md
    NUMERIC_SEMANTICS.md
crates/
  rid-core/
bindings/
  rid-c/
packages/
  rid-ts/
src/rid/                 # Python reference implementation
tests/
  conformance/
    fixtures/
    test_python_conformance.py
```

The layout is a target, not a requirement to move working code in one large refactor. Keep the existing Python package stable while introducing the contract incrementally.

## 5. Compatibility and versioning

- Version the language-neutral contract independently (for example `RID spec 2.x`).
- Each language package declares the exact spec version it implements.
- Keep package semantic versions independent but publish a compatibility matrix.
- A breaking schema or semantic change requires a major spec version.
- A language binding must not claim conformance until it passes every required fixture and validation test.
- Store golden fixtures as ordinary text files and run them in every language CI workflow.
- Preserve backwards-compatible readers for previously published state formats where feasible; never silently reinterpret persisted state.

Suggested distribution names are provisional and must be checked for availability before publishing: Python `ridpy`, Rust crate `rid-core`, and npm package `@rid-ai/core`. The package owner must verify namespace ownership and registry rules before reserving/publishing names.

## 6. Implementation sequence

### Phase A — freeze the contract

- Extract current Python public records and FLIS behavior.
- Define schema, error behavior, ordering, numeric semantics, and conformance fixtures.
- Add Python tests against those fixtures first.
- Explicitly document what is research-only and what is deterministic core behavior.

### Phase B — Rust core

- Implement the deterministic kernel in safe Rust.
- Use property-based tests for Möbius inversion, Shapley efficiency, permutation invariance where intended, invalid inputs, and overflow/finite-value handling.
- Run the same golden fixtures against Python and Rust.
- Expose a C ABI only after the Rust API and schema are stable.

### Phase C — TypeScript SDK

- Implement typed schema validation and ergonomic wrappers.
- Consume the same fixtures.
- Verify Node.js behavior first; browser support can follow if there are no runtime-specific dependencies.
- Avoid duplicating model training or scientific statistical claims in the TypeScript package.

### Phase D — broader bindings

- Add C/C++ or Go only when a concrete integration needs them.
- Prefer bindings to the Rust core over separate algorithm rewrites.
- Require the full conformance suite for every new language.

## 7. Release gates for each language

A language package is publishable only when it has:

- A documented supported compiler/runtime matrix.
- The same public schema and deterministic behavior as the reference.
- Full shared conformance fixtures and language-specific unit tests.
- Package build, clean install, import/use smoke test, and security/dependency review.
- API documentation and a compatibility statement.
- Reproducible release artifacts and provenance.
- No unsupported claims of numerical equivalence or performance superiority.

## 8. What “multi-language RID” means

RID becomes multi-language when independent clients can read and write the same versioned RID records and obtain conforming deterministic FLIS/selection results. It does not mean every training backend, graph framework, or five-module workflow has already been ported. State the implemented language coverage precisely in each release.
