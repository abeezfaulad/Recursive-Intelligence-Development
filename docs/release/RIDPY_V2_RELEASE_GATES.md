# RIDPy v2 release gates

**Status:** v2 release is not authorized. This document is a release-readiness gate, not a release announcement.
**Date:** 2026-12-09

## Current release facts

- RIDPy v1.0.0 has been published.
- A `research-v2.1.0` prerelease exists; it is not the final v2.0.0 release.
- The latest validation CI commit `b3ab235ae9facf4e54de92227b7aba7d949558c51b28f232a33454e1881c0177` passed the seven configured workflow families on the temporary S1 validation branch. This does not certify every public API, every platform, or scientific claims.
- The research status across S1–S6 remains mixed, exploratory, conditional, or not passed. A package release must not imply that RID has demonstrated a general learning advantage.

## Release-blocking gates

### G1 — Research evidence
- Each claimed capability must be tied to a versioned protocol, dataset manifest, baseline, test result, uncertainty interval, and known limitations.
- No module may be described as validated if its only evidence is a synthetic smoke or conditional theorem.
- Negative and inconclusive results remain in the release notes.
- No overall superiority claim unless preregistered, untouched confirmatory experiments support it.

### G2 — Module inventory and status
For each of ASSE, SDPE, SFS, LKR, and CKEE, publish:
- precise mathematical definition and input/output contract;
- implementation status (stable, experimental, research-only, planned);
- invariants, failure modes, and complexity;
- unit/property tests and benchmark evidence;
- references to proofs and experimental reports.

Do not infer that a named module is implemented merely because it appears in the architecture diagram.

### G3 — Public API contract
- Enumerate exported names and mark experimental namespaces.
- Define types, validation, exceptions, numerical tolerances, determinism, serialization, and compatibility guarantees.
- Freeze a migration guide from v1.x to v2.
- Add contract tests for every stable export and deprecation tests for removed/renamed APIs.
- Keep internal research helpers out of the stable public API unless reviewed.

### G4 — Packaging and compatibility
- Clean-environment wheel and source install.
- Python 3.10–3.13 compatibility where declared.
- Core, optional graph, and research extras tested independently.
- Dependency constraints, platform support, license inventory, security scan, and provenance recorded.
- Reproducible build outputs and artifact checksums.
- Changelog, migration notes, API reference, examples, and rollback plan complete.

### G5 — Cross-language semantics
- Rust and TypeScript ports must implement the same frozen language-neutral contracts as Python.
- Shared golden vectors and property-based tests must pass before any port is called complete.
- Numerical tolerance, overflow, NaN, empty-input, ordering, and serialization behavior must match the spec.

## Current gate matrix

| Gate | State | Evidence / blocker |
|---|---|---|
| Research evidence | Blocked | S1–S6 not passed as broad scientific claims; S1 crosswalk and confirmatory protocol remain open |
| Five-module inventory | Pending | Complete API/implementation audit required |
| Public API contract | Pending | Stable/experimental boundary and migration guide not frozen |
| Packaging CI | Partial pass | Recent package build and Python compatibility workflows pass; broader platform and clean-install matrix still needed |
| Security/provenance | Pending | SBOM, dependency/security review, provenance and release artifact checklist required |
| Rust parity | Experimental | Finite-set FLIS kernel/prototype exists; complete module parity not demonstrated |
| TypeScript parity | Experimental | Finite-set FLIS kernel/prototype exists; complete module parity not demonstrated |
| Final v2 release | **Blocked** | Do not publish v2.0.0 until G1–G5 are reviewed and passed |

## Safe release sequence

1. Freeze public API and module-status inventory.
2. Complete module-level contract tests and research evidence mapping.
3. Complete the migration guide and deprecation policy.
4. Run clean package builds and supported-platform CI.
5. Pass Rust/TypeScript parity suite for every claimed port.
6. Generate release candidate artifacts with checksums and provenance.
7. Conduct final maintainer review; publish only with an explicit list of validated and unvalidated claims.

A successful build is necessary but not sufficient for a scientifically defensible RIDPy v2 release.
