# Software, packages, and contribution guide

## Existing Python release
The repository already publishes RIDPy 1.0.0 on PyPI. Preserve that release and its tag. RID Research v2 is a research milestone, not permission to overwrite or silently retag v1.

The Python package is the reference implementation for the current research framework. Optional neural/GNN/data integrations have separate dependency extras. Use a virtual environment rather than system-wide pip on externally managed Linux distributions.

## Multi-language strategy
Use one language-neutral specification and conformance fixtures. Each implementation must pass the same semantic tests before it is called conformant.

| Language | Role | Publication status |
|---|---|---|
| Python | Reference research package (ridpy) | Existing 1.0.0 release; v2 release pending |
| Rust | Portable FLIS/core kernel candidate | Not yet independently verified/published |
| TypeScript | Node.js SDK candidate | Not yet independently verified/published |
| C ABI / WASM | Possible future interoperability layer | Not implemented |

Do not claim that a partial FLIS port is a full implementation of the five RID modules. Do not publish Rust or npm packages until package metadata, API parity, licensing, tests, docs, and clean-install workflows are verified.

## Conformance requirements
- Shared JSON fixtures define inputs, outputs, ordering, floating-point tolerance, and invalid-input behavior.
- Exact finite-set FLIS/Möbius results must agree across languages within declared numeric tolerance.
- Validate empty sets, singleton sets, pair and higher-order interactions, non-finite inputs, duplicate identifiers, and candidate-size/resource limits.
- Publish deterministic examples and explicit complexity notes.
- Version the language-neutral contract independently of implementation package versions.

## Development
- Preserve benchmark result directories and immutable protocol manifests.
- Run full Python tests, lint/type checks, build wheel and source distributions, inspect with twine, and install artifacts in a clean environment.
- Run Rust tests and clippy; run TypeScript typecheck, tests, build, and package archive inspection.
- Use a release candidate tag first. Publish only after CI and independent review pass.
- Record exact commit SHA, artifact hashes, package versions, and release notes.

Research claims need assumptions and falsifiable predictions. Experimental changes need a preregistered or clearly labelled exploratory protocol, untouched test data, reproducible seeds, and complete reporting.
