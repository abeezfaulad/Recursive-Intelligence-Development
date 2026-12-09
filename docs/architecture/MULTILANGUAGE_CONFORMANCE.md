# RID multi-language conformance contract

**Status:** contract proposal; no complete Rust or TypeScript port is claimed.
**Date:** 2026-12-09

## Objective

Provide one language-neutral mathematical meaning for RID primitives, then require Python, Rust, and TypeScript implementations to agree on shared fixtures and invariants. A port is not complete because it compiles or reproduces one demo.

## Implementation status

- Python is the reference research implementation.
- Rust and TypeScript finite-set FLIS kernels/prototypes exist, but full five-module ports and parity are not demonstrated.
- The exact public function surface and edge-case semantics must be inventoried from the source before freezing v2 contracts.

## Contract layers

### Layer A — Mathematical semantics
For each primitive, specify:
- mathematical domain and codomain;
- object/relationship identity and ordering semantics;
- exact equations and assumptions;
- empty, singleton, duplicate, and degenerate cases;
- whether the result is exact, approximate, or stochastic;
- complexity and memory bounds.

### Layer B — Numeric semantics
- Numeric type and precision for each language.
- Deterministic reduction/order rules where exact reproducibility is expected.
- Absolute and relative tolerance for floating-point outputs.
- Explicit NaN, infinity, overflow, underflow, and zero-denominator behavior.
- Seed and RNG semantics for stochastic algorithms.

### Layer C — Serialization and API semantics
- Canonical JSON or binary representation for shared fixtures.
- Stable field names, ordering, and version markers.
- Input validation and error categories.
- No language-specific implicit coercions that change mathematical meaning.

## FLIS finite-set parity suite (first candidate)

The initial parity scope should be the smallest exact finite-set FLIS primitive already implemented in all three languages. Before using it:
1. Audit and identify the exact Python, Rust, and TypeScript entry points.
2. Write the language-neutral definition and all preconditions.
3. Generate golden vectors from a simple exact reference implementation.
4. Include hand-computable cases and property-based cases.

Required fixtures:
- empty input and singleton input;
- two disjoint relationships;
- overlapping relationships;
- duplicate relationship identifiers;
- order permutation invariance (if the mathematics requires it);
- zero interaction and maximal interaction cases;
- integer-valued exact outputs;
- non-integer floating-point outputs with declared tolerances;
- invalid identifiers and malformed inputs.

Required properties:
- determinism for fixed input;
- invariance/equivariance properties implied by the definition;
- symmetry only where the mathematical definition proves symmetry;
- additivity or boundedness only where the theorem establishes it;
- no silent overflow or NaN propagation.

## Five-module parity matrix

| Module | Python reference | Rust | TypeScript | Gate |
|---|---|---|---|---|
| ASSE | Inventory required | Prototype/unknown coverage | Prototype/unknown coverage | Not complete |
| SDPE | Inventory required | Prototype/unknown coverage | Prototype/unknown coverage | Not complete |
| SFS | Inventory required | Prototype/unknown coverage | Prototype/unknown coverage | Not complete |
| LKR | Inventory required | Prototype/unknown coverage | Prototype/unknown coverage | Not complete |
| CKEE | Inventory required | Prototype/unknown coverage | Prototype/unknown coverage | Not complete |
| Finite-set FLIS kernel | Reference contract required | Prototype exists | Prototype exists | Experimental |

The table intentionally does not infer module coverage from repository directory names.

## Completion criteria

A language implementation is marked conformant only when:
- the language-neutral spec is frozen;
- every required fixture passes;
- property tests pass across randomized valid inputs;
- numerical tolerances are justified and measured;
- edge-case/error behavior matches;
- CI runs the same fixture set for all languages;
- build artifacts and supported compiler/runtime versions are pinned.

Until these conditions pass, label ports as experimental prototypes, not complete implementations.
