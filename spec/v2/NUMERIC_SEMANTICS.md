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

The current direct Python/Rust/TypeScript functions return in-memory values; they do not all implement the same serializer yet. JCS wire serialization is therefore a required adapter task, not a presently verified capability.

## Determinism boundary

The exact finite-set operation is deterministic and consumes no random seed. This does not imply equal PRNG streams for RID experiments, identical BLAS or GPU reductions, reproducible model training, or identical performance across runtimes. Such behavior requires separate contracts and evidence.
