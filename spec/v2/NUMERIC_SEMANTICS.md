# RID v2.0 numeric and serialization semantics

## Arithmetic domain

- Portable input and output scalars are IEEE-754 binary64.
- JSON numeric tokens are parsed into the host's binary64 number type.
- NaN and positive/negative infinity are invalid inputs and invalid outputs.
- Decimal input beyond binary64 precision is rounded by the runtime parser; v2.0 does not promise arbitrary-precision decimal arithmetic.
- Preserve the operation order in FLIS.md. Do not enable reassociation/fast-math transformations for the portable kernel.
- A finite input table that overflows during subtraction or the transform is rejected as NONFINITE_RESULT; it must not emit infinities or NaNs.

## Cross-language comparison

Compare each scalar using:

    abs(actual - expected) <= absolute + relative * max(abs(actual), abs(expected))

The shared fixtures default to absolute and relative tolerances of 1e-12. This is a numerical-conformance tolerance, not a claim of identical floating-point bit patterns. Structural fields are exact: IDs, input order, coalition sets, row order, and row counts.

## Canonical JSON

The interchange encoding is UTF-8 JSON with no byte-order mark. When a stable byte representation is required for hashing or provenance, use RFC 8785 JSON Canonicalization Scheme (JCS). Do not Unicode-normalize identifier values. Arrays are order-sensitive and must follow the ordering rules in FLIS.md. Canonical coalition members are sorted by Unicode scalar value. Normalize negative zero to positive zero in a canonical result representation.

The FLIS v2 wire adapters now emit the same RFC 8785 canonical response envelope:

- Python: `compute_flis_v2_json(raw_request)` returns UTF-8 `bytes`; `compute_flis_v2` remains the in-memory mapping API.
- Rust: `compute_flis_v2_json(raw_request)` returns the canonical JSON `String`.
- TypeScript: `computeFlisV2Json(request)` accepts a validated JavaScript request object and returns the canonical JSON `string`; `computeFlisV2` returns the in-memory envelope.

The byte-for-byte `flis-pair.jcs` fixture is checked in all three language test suites. The shared `flis-invalid-cases.json` corpus is also executed by Python, Rust, and TypeScript tests; each case fixes the expected stable error category. The common error envelope is defined by `schema/flis-error.schema.json`; each adapter exposes the stable error codes and a canonical error serializer. Python and Rust parse raw JSON and reject duplicate object member names. The TypeScript object API receives an already-parsed object, so callers that need duplicate-member rejection must reject duplicates during their JSON parsing stage before constructing the request object.

This establishes JCS response parity for the finite-set FLIS v2 envelope on the tested fixtures. It does not establish full five-module language parity, identical floating-point bits for all possible inputs, or identical raw JSON parser behavior.

## Determinism boundary

The exact finite-set operation is deterministic and consumes no random seed. This does not imply equal PRNG streams for RID experiments, identical BLAS or GPU reductions, reproducible model training, or identical performance across runtimes. Such behavior requires separate contracts and evidence.
