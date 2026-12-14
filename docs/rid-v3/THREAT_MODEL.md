# RID v3 Initial Threat Model — Numerical Core

**Status:** Initial engineering threat model; not a security certification  
**Scope:** Phase 0–4 Python CPU tensor, operation, and autodiff prototypes  
**Trust boundary:** Inputs supplied to constructors and operations are untrusted unless explicitly validated.

## 1. Assets

- Tensor descriptor invariants: shape, strides, dtype, rank, element count, and gradient metadata.
- Storage contents and allocation lifetime.
- Numerical results and deterministic error behavior.
- Autograd graph topology, saved values, and accumulated gradients.
- Repository source, build metadata, CI workflows, and future release artifacts.

## 2. Adversaries and failure sources

- Accidental caller misuse (wrong shape, dtype, axis, or gradient seed).
- Malformed or adversarial Python iterables (infinite, short, overlong, stateful, or exception-raising).
- Resource-exhaustion inputs (huge dimensions, excessive rank, oversized allocations).
- Floating-point edge cases (NaN, infinities, signed zero, overflow, underflow, cancellation).
- Dependency contamination (a prohibited ML framework imported directly or transitively).
- Bugs in graph traversal, VJP alignment, gradient accumulation, and graph cleanup.
- Malicious code executing inside the same Python process.

## 3. Mitigations implemented in this prototype

| Threat | Current mitigation | Residual limitation |
|---|---|---|
| Invalid dimensions and indices | Exact integer checks, non-negative dimensions, checked rank/index bounds | Python introspection can bypass normal APIs |
| Infinite/overlong input iterable | Consume at most numel + 1 values | A malicious iterator can still block or execute arbitrary code during next() |
| Excessive rank | Maximum rank 64; consume at most 65 shape items | Rank limit is a prototype policy |
| Oversized dense allocation | Maximum 256 MiB per tensor before consuming values | Does not cap aggregate process memory or guarantee allocation success |
| Caller mutates input list | Copy values into owned storage | Caller-supplied objects can execute code during iteration; accepted scalar types reduce conversion hooks |
| Storage lifetime | Weak descriptor keys with strong storage values | Not a security boundary against hostile Python introspection |
| Metadata mutation | Normal attribute assignment is rejected | object.__setattr__ and module-level introspection are available in Python |
| Division by zero | Deterministic ZeroDivisionError for either signed zero | Other floating-point non-finite results remain possible |
| Autograd graph misuse | Explicit graph release, retain option, shape checks, first-order-only scope | Needs deeper randomized DAG and failure-injection testing |
| External framework imports | Static AST check and subprocess import guard in V3 prototype tests | Does not yet prove future package transitive dependency closure |

## 4. Explicit non-goals

This prototype does not defend against hostile code already running in the Python interpreter, process-level memory exhaustion from many individually valid tensors, denial of service from arbitrary user iterators, native memory corruption, concurrent mutation, unsafe serialization, or supply-chain compromise. There is no mutable tensor API, view API, deserializer, plugin loader, or native extension in this scope.

## 5. Required follow-up controls

Before a public V3 release:
1. Define aggregate allocator budgets and an allocator abstraction.
2. Add property-based and fuzz testing for shape parsing, tensor constructors, operation shapes, and graph traversal.
3. Add failure-injection tests for iterators, allocation failures, and VJP exceptions.
4. Review the Python introspection boundary and document that Python-level encapsulation is not isolation.
5. Add clean package install, runtime import tracing, and complete transitive dependency/SBOM audits for the V3 distribution.
6. Threat-model serialization before accepting model/checkpoint files; use a versioned schema and safe parser.
7. Review concurrency, native extensions, and backend dispatch before those features are introduced.
8. Obtain independent security and code review before making security claims.

## 6. Release rule

A passing unit suite or this threat model does not establish that RID is secure, memory-safe, hardened against malicious in-process code, or production-ready. Each new subsystem must extend the threat model and add tests for its own trust boundaries.
