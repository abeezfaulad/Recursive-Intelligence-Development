# RID specification v2

This directory defines the portable, language-neutral deterministic core. In v2.0 the only normative operation is exact finite-set FLIS over a complete coalition-loss table. It does not define the full five-module runtime, model training, data loaders, persistence engines, statistical inference, or the scientific guarantees of the wider RID research programme.

- [Finite-set FLIS contract](FLIS.md)
- [Numeric and serialization semantics](NUMERIC_SEMANTICS.md)
- [Input JSON Schema](schema/flis-request.schema.json)
- [Result JSON Schema](schema/flis-result.schema.json)
- [Canonical conformance fixtures](fixtures/)
- [Shared invalid-request error corpus](fixtures/flis-invalid-cases.json)

## Implementation status

| Implementation | Current surface | v2.0 conformance evidence |
|---|---|---|
| Python (src/rid/core/flis.py) | General hashable-ID mapping API; optional order-variance calculation; mapping-based interactions | Reference mathematics; shared valid fixtures run through a semantic adapter in pytest |
| Rust (crates/rid-core) | Typed string-ID finite-set kernel; ordered rows and Shapley allocations | Shared JSON fixtures are loaded by Rust integration tests |
| TypeScript (packages/rid-ts) | Node ESM kernel with TypeScript declarations; ordered rows and Shapley allocations | Shared JSON fixtures are loaded by Node tests |

The Python public API is intentionally not changed by this specification task. It is broader in identifier types, has no shared 20-item cap, exposes an optional factorial order-variance calculation, and does not return Shapley values directly. A future wire adapter must map its existing result to v2.0 request/result records without changing its scientific calculations.

All three adapters run the same shared invalid-request corpus and must return the same stable error code for each case; the corpus is in `fixtures/flis-invalid-cases.json`. The Rust and TypeScript packages remain finite-set FLIS kernel implementations, not complete ports of ASSE, SDPE, SFS, LKR, or CKEE. Passing the fixture corpus means only that this deterministic operation conforms on the tested domain. It is not evidence of full RID parity, identical training behavior, identical random streams, or scientific superiority.

## Change control

The spec_version is independent of each package's semantic version. A breaking change to the operation, record meaning, validation rules, ordering, or numeric semantics requires a new specification major version. Compatible new optional metadata may be added in a minor version. Every implementation must declare the exact specification version it supports and pass the entire shared fixture and invalid-input suite before claiming conformance.
