# RID multi-language implementation plan

**Status (2026-12-09):** Python remains the research reference. Rust and TypeScript are finite-set FLIS kernel implementations only. The v2.0 shared corpus covers empty, singleton, pair, triple, and Unicode-order cases. Python, Rust and TypeScript tests now consume the same JSON files. TypeScript's coalition canonicalization has an explicit Unicode-scalar comparator. A same-runner benchmark harness is included for comparative measurements; its result must be read as kernel-level timing, not end-to-end RID performance.

**Principle:** one reviewed specification, several implementations. The language-neutral core must stay much smaller than the RID research framework.

## 1. Audit of the current implementations

| Area | Python reference | Rust prototype | TypeScript prototype |
|---|---|---|---|
| Source | src/rid/core/flis.py | crates/rid-core/src/lib.rs | packages/rid-ts/src/index.js |
| Public input | Mapping from iterable/hashable coalitions to losses plus ordered identifiers | Ordered Vec<String> and Vec<CoalitionLoss> | Ordered string[] and CoalitionLoss[] |
| Math | Exact subset Möbius transform; optional permutation/order-variance calculation | Exact subset Möbius transform | Exact subset Möbius transform |
| Result | Mapping-based improvements and interactions; no direct Shapley result | Ordered improvement and interaction rows; Shapley tuples | Ordered improvement and interaction rows; Shapley objects |
| Limits | No common 20-item cap; generic hashable IDs | Defensive cap of 20 | Defensive cap of 20 |
| Validation | Legacy Mapping API remains unchanged; new v2 wire adapter validates duplicate rows before Mapping construction and rejects non-finite arithmetic results | Checks duplicate/unknown members, completeness and finite arithmetic | Checks duplicate/unknown members, completeness and finite arithmetic |
| Serialization | `compute_flis_v2_json` parses raw JSON, rejects duplicate member names, returns RFC 8785 JCS bytes | `compute_flis_v2_json` parses typed raw JSON with duplicate/unknown-field rejection and returns RFC 8785 JCS text | `computeFlisV2Json` validates a parsed request object and returns RFC 8785 JCS text; raw duplicate-key detection must happen before object creation |
| Main difference | Broader legacy API, optional factorial order variance | Typed Rust API, string identifiers | Node ESM API; Unicode sort now follows the shared scalar ordering |

### Concrete audit findings

1. All three implementations use the same subset Möbius mathematical transform for exact finite-set FLIS.
2. Their direct function signatures and return types are not identical. Python accepts general hashable identifiers, accepts an optional ordered-loss mapping for order variance, and does not return Shapley allocations. Rust and TypeScript are string-ID kernels with a defensive 20-intervention cap.
3. Before this task, the Rust tests duplicated the pair example in source rather than loading the repository's JSON fixture. The original one-case corpus was too small to expose several ordering and boundary conditions.
4. JavaScript's default Array.sort() orders UTF-16 code units. That differs from Unicode scalar order for some supplementary-plane and BMP characters. The new comparator and Unicode fixture exercise this exact case.
5. The original multi-language CI ran Rust and TypeScript jobs but did not have a dedicated Python shared-fixture job. This change adds one.
6. Python's legacy public implementation remains unchanged. The new `compute_flis_v2` adapter validates list-form coalition rows before constructing a Mapping, rejects duplicate set-valued rows, enforces the portable string-ID and 20-intervention profile, checks finite binary64 outputs after the transform and Shapley allocation, and reports stable `FLISV2Error.code` values. The adapter is exported from `rid.core` and the stable `rid` API. Dedicated tests cover every shared fixture, duplicate rows, surrogate code points, boolean losses, and overflow-created non-finite results.

## 2. Stable language-independent core

The v2.0 portable core consists only of:
- An ordered finite universe of unique string intervention identifiers.
- A complete function L: 2^N -> R represented by one loss row per coalition.
- Improvement F(S) = L(empty) - L(S).
- Möbius interaction dividends Delta(A).
- Shapley allocation phi_i = sum over A containing i of Delta(A)/|A|.
- Deterministic validation, canonical coalition membership, output ordering, and finite binary64 numeric semantics.

The portable core explicitly excludes ASSE/SDPE/SFS/LKR/CKEE orchestration, autodiff, neural model training, graph-library adapters, dataset-specific code, SQLite implementation details, statistical confidence procedures, and claims about future-task transfer. These require separate portable contracts.

## 3. Canonical records and serialization

Normative request/result definitions are in spec/v2/FLIS.md. JSON Schema files are under spec/v2/schema/. A request has spec_version "2.0", operation "compute_flis", an ordered interventions array, and coalition_losses rows shaped as {coalition: string[], loss: number}.

The result wire envelope has spec_version, operation, and a result object with interventions, baseline_loss, improvements, interactions, and shapley_values. Python, Rust and TypeScript now expose adapters that map their idiomatic kernels to this snake_case envelope and serialize it using RFC 8785 JCS. The shared pair fixture is compared byte-for-byte in each language's tests. Do not normalize identifiers or infer causal meaning from a dividend.

All three adapters expose the stable FLIS v2 error codes and the common error envelope described by `spec/v2/schema/flis-error.schema.json`; each exposes a JCS error serializer. Python and Rust parse raw JSON and reject duplicate object member names. The TypeScript API accepts an already-parsed object, so applications that parse raw JSON must reject duplicate keys before passing it to this API. This is a documented parser-boundary difference, not hidden full input-parser parity.

## 3A. Current JCS conformance evidence (remediation branch)

The V2 remediation branch added a shared byte fixture at `spec/v2/fixtures/flis-pair.jcs`, error-envelope schema, and dedicated wire tests in Python, Rust, and TypeScript. The multi-language CI passed at commit `34af12232e5777fff2a91b0647316b440e34d4f3a934d6e3060da6e51fa6c900` (run [48384463692](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48384463692)); it ran the Python fixture tests, Rust suite, TypeScript suite, and same-runner timing job. A later multi-language pass at `c195a944a6fac0cc66e3a5a6211a59a256b8beab0b6d656f1d13e2027ef89efa` (run [48384647428](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48384647428)) also passed all three language tests and timing.

This proves tested finite-set FLIS wire-envelope conformance for the shared cases, not the entire input domain, bit-identical floating arithmetic, or translation of the five RID modules into Rust and TypeScript. Current remediation PR #135 remains a draft and unmerged.

## 4. Precision and deterministic behavior

Portable arithmetic is IEEE-754 binary64, finite-only, and follows the operation order in spec/v2/FLIS.md. The supported profile is 0–20 interventions. Compare floating outputs with absolute and relative tolerances of 1e-12 each by default; compare identifiers, intervention order, coalition membership, row order, and row counts exactly. This is approximate numerical equivalence, not bitwise identity. The exact finite-set kernel uses no RNG.

Randomness for other RID operations must be injected through a separately specified seed/PRNG protocol. Do not claim equal stochastic behavior across Python, Rust, and TypeScript from this deterministic FLIS work.

## 5. Conformance evidence and gates

The shared positive fixture corpus covers zero interventions, one intervention, a pair with non-zero interaction, a triple with a negative third-order dividend and non-lexical caller order, and Unicode identifiers where UTF-16 and Unicode-scalar sorting differ.

Python, Rust, and TypeScript load the same JSON fixtures. Rust uses integration tests with serde_json; Python and TypeScript discover all flis-*.json files. Existing unit tests also exercise invalid values, duplicates, unknown identifiers, and incomplete tables. Remaining conformance gates are:
- shared invalid-input fixtures, including reordered duplicate coalition rows and finite-input overflow;
- strict JSON Schema validation and canonical JCS serialization/round-trip tests;
- property tests for Möbius reconstruction and Shapley efficiency;
- an explicit Unicode whitespace/identifier conformance set;
- stable cross-language error codes and wire adapters;
- supported compiler/runtime matrix and clean install/use tests.

A conformance claim must identify the exact operation and suite passed. Passing these fixtures does not mean full five-module parity.

## 6. Performance protocol

benchmarks/multilang/ contains Python, Rust and TypeScript harnesses using the same deterministic loss-table generator, intervention sizes, warm-up count and repetition count. All three are run sequentially on a single GitHub-hosted runner. They time the kernel call on a prebuilt complete table; data generation, loss measurement, installation and compilation are excluded. Reports include median and p95 microseconds, runtime version, OS, architecture, warm-up count and sample count. The workflow uploads raw JSON and a comparison table.

Hosted-runner values are indicative, not a universal language ranking. The Rust/TypeScript APIs construct ordered row results and Shapley allocations; Python returns mapping structures and the Python harness derives no Shapley values inside the timed section. Therefore the calls are similar but not perfectly identical in output work. Treat differences as an engineering signal, not a scientific result. Repeat on a controlled machine before making performance claims.

## 7. API and versioning strategy

- Keep the Python ridpy API under its existing compatibility policy.
- Keep the portable spec version independent of Python package, Rust crate and npm package semantic versions.
- Add a v2 wire adapter before promising a common JSON API. Preserve legacy Python inputs and results.
- Breaking semantics, required fields or validation rules require spec v3. Backwards-compatible optional metadata may be added in a v2 minor revision.
- Maintain a compatibility matrix stating spec version, implemented operations, supported runtime, fixture coverage and release status.
- Do not publish or mark a package stable until fixture, invalid-input, property, packaging and provenance gates pass.

## 8. Staged roadmap and exact remaining port work

### Stage A — finite-set contract
- [x] State the mathematical core and scope boundary.
- [x] Define string identifiers, set semantics, ordering, binary64, tolerance, request/result records and error categories.
- [x] Add empty, singleton, pair, triple and Unicode positive fixtures.
- [x] Run Python, Rust and TypeScript test adapters against the shared positive fixture corpus.
- [ ] Add shared invalid-input fixtures and stable error-code adapters.
- [ ] Add schema-validation and canonical JCS round-trip tests.

### Stage B — Rust deterministic kernel
- [x] Implement the dependency-free mathematical kernel.
- [x] Load the same JSON fixtures through Rust integration tests.
- [ ] Add property-based tests for reconstruction, efficiency, permutation invariance and adversarial numeric cases.
- [ ] Add stable public error codes and a versioned serialization adapter.
- [ ] Document MSRV, supported targets and crate API stability.

### Stage C — TypeScript SDK
- [x] Implement the finite-set kernel and Node package entry point.
- [x] Apply Unicode-scalar canonicalization and test the Unicode fixture.
- [ ] Validate schemas and implement stable error codes/serialization.
- [ ] Add property tests and document Node/browser support separately.
- [ ] Stabilize package exports and semver policy before publishing.

### Stage D — Python conformance adapter
- [ ] Preserve the existing Python scientific API and numerical results.
- [ ] Add a strict string-ID v2 request adapter that validates the JSON profile.
- [ ] Convert existing mapping outputs to ordered v2 rows and derive Shapley allocations without changing the underlying FLIS calculation.
- [ ] Add overflow-result validation at the adapter boundary and round-trip serialization tests.

### Stage E — five-module portability
- [ ] Define stable records and contracts for ASSE, SDPE, SFS, LKR and CKEE.
- [ ] Port typed records, validation, deterministic ranking, evidence references and decision/audit interchange before orchestration.
- [ ] Implement Rust portable data structures and state-transition logic.
- [ ] Implement TypeScript client/SDK wrappers against the same records.
- [ ] Keep training/autodiff and dataset/graph adapters in Python until a separate scientific and performance case justifies another backend.
- [ ] Specify persistence interfaces and migration semantics; do not port Python SQLite internals as a shared storage implementation.

### Stage F — interop and additional languages
- [ ] Expose a stable C ABI from Rust only after core API and memory/ownership rules are reviewed; this is the preferred route for C/C++ bindings.
- [ ] Add Go only for a concrete server-side integration.
- [ ] Add Java/Kotlin only for a concrete JVM integration.
- [ ] Require the same schemas, full conformance suite, fuzz/property tests, benchmarks, packaging checks and compatibility statement for every port.

**Language order:** Python remains the research/reference implementation; Rust is first for a portable deterministic core; TypeScript follows as the application SDK. C ABI/C++ bindings are next only when required. Go and Java/Kotlin remain demand-driven. Do not start independent C++, Go or Java reimplementations now: they would multiply semantic drift before the core contract is stable.

**Not complete:** RID is not fully ported to Rust or TypeScript. Their current scope is the finite-set FLIS kernel only.
