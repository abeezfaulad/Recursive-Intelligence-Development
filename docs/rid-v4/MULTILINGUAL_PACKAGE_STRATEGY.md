# RID v4 — Multilingual Package Release Strategy

**Status:** Forward roadmap requirement; not a v3 implementation commitment  
**Target release family:** RID v4  
**Owner:** RID Architecture / RIDPy and future language bindings

## 1. Goal

RID v4 is intended to expand RID beyond a single-language distribution by releasing supported language packages. The purpose is to let developers use RID from more than one programming-language ecosystem while preserving one coherent architecture, documented semantics, and compatible behaviour.

“Multilingual packages” here means packages for multiple programming languages, not merely translated documentation or user-interface strings. Documentation localization may be pursued separately.

The exact languages, package names, publication registries, and release order are open decisions. They must be selected using demonstrated demand, implementation feasibility, ecosystem fit, maintenance capacity, and security considerations. Do not promise a language package before it meets the conformance bar.

## 2. Relationship to v3

RID v3 remains focused on establishing and validating RID-owned computational foundations: numerical semantics, tensor storage and operations, automatic differentiation, neural-network abstractions, transformer components, training, inference, and the supporting runtime.

RID v4 builds on stable, versioned contracts from that work. It must not distract v3 from correctness or force premature cross-language abstractions before the core semantics are understood.

V4 planning may define language-neutral specifications and compatibility requirements, but production language packages should be implemented only after the relevant v3 interfaces and semantics are stable enough to bind.

## 3. Shared-core principle

Multiple packages must not become independent, drifting reimplementations of RID.

The v4 architecture should define:
- a language-neutral semantic specification for public operations and data formats;
- a stable interoperability boundary for each supported subsystem;
- canonical serialization and wire-format rules where cross-language exchange is required;
- explicit version and capability negotiation;
- common error categories and documented language-specific error mapping;
- deterministic fixtures and conformance suites;
- security, provenance, and supply-chain requirements for each package.

Where practical, implementations should share a common engine or well-defined native core. Where a language-specific implementation is necessary, it must pass the same normative conformance suite. The architecture must state which components are shared, bound, or independently implemented; do not conceal that distinction behind a common API.

## 4. Candidate package ecosystems

Potential ecosystems to evaluate include:
- Python package distribution for RIDPy;
- Rust crate distribution;
- JavaScript/TypeScript package distribution;
- other ecosystems only when supported by concrete use cases and maintainable implementation plans.

This list is exploratory, not a commitment or release promise. Selection requires an ADR covering users, platform support, packaging, FFI/runtime boundary, build reproducibility, maintainers, and expected support burden.

## 5. Required v4 release gates

A language package is not release-ready merely because it installs or exposes similarly named methods. Each package must pass:

1. **Semantic parity:** shared fixtures cover tensor semantics, numerical edge cases, operation results, errors, serialization, and relevant runtime behaviour.
2. **Cross-language interoperability:** supported packages can exchange documented serialized artifacts without silent semantic changes.
3. **Version compatibility:** compatibility policy defines package/core versions, supported combinations, deprecations, and capability negotiation.
4. **Platform coverage:** supported operating systems, architectures, runtime versions, and installation paths are explicit and tested.
5. **Security and supply chain:** dependency review, provenance, reproducible build strategy where feasible, signing/attestation policy, vulnerability response, and release permissions are documented.
6. **Quality:** tests, static analysis, API documentation, examples, packaging checks, and independent review are complete.
7. **Maintenance:** every package has an owner, support policy, issue triage process, and clear status (supported, experimental, or deprecated).

A package that does not meet these gates must remain experimental or unreleased.

## 6. Release strategy

Use staged releases:
- **Specification stage:** freeze the language-neutral contracts and conformance fixtures for the selected subsystem.
- **Reference binding stage:** implement one additional language package against those contracts.
- **Parity stage:** run shared fixtures and cross-language interoperability tests in CI.
- **Ecosystem stage:** validate packaging, installation, documentation, security, and maintenance readiness.
- **Release stage:** publish only after review and explicit release approval.

Avoid releasing every language simultaneously. Prioritize a small number of well-supported packages and expand only when the maintenance model is proven.

## 7. Open decisions

The following remain unresolved until evidence is gathered:
- first additional language and its user demand;
- whether the package embeds, links, or remotely accesses a shared engine;
- native ABI and FFI boundary, if any;
- package names and registries;
- supported platforms and runtime versions;
- version synchronization versus independently versioned bindings;
- long-term maintainers and support commitments.

## 8. Non-goals and safeguards

- Multilingual packages do not imply separate forks of RID's architecture.
- API similarity alone is not proof of semantic compatibility.
- No package should claim feature parity while omitting documented operations or changing numerical semantics.
- No language package should make NumPy, PyTorch, TensorFlow, JAX, or an external autodiff framework a required foundation of the RID core.
- v4 is a roadmap target, not a claim that multilingual packages already exist.
