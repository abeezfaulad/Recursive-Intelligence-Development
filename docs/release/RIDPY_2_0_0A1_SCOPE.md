# RIDPy 2.0.0a1 — experimental prerelease scope

**Status:** candidate only; not published.  
**Package version:** `2.0.0a1`  
**Research-generation bundle:** `research-v2.1.0`

## Dependency compatibility and security

- Optional GNN/OGB/PyTorch extras target PyTorch `>=2.13,<2.14` and PyG `>=2.8,<2.9` pending broader compatibility testing. The 2.13.0 floor includes the fix version for PYSEC-2025-194 / CVE-2025-3000; it is above the affected range for GHSA-63cw-57p8-fm3p and avoids the PYSEC-2026-139 finding, whose last affected version is 2.10.0. PyG 2.8.1 compatibility with PyTorch 2.13.0 is being verified by the RID CI matrix; it is not claimed as an upstream PyG-supported combination until that verification completes.
- The release workflow audits the installed dependency set and separately audits normalized upstream `torch==2.10.0`, because the PyPI vulnerability service does not recognize the CPU wheel's local `+cpu` version suffix. It fails if either audit reports a vulnerability or if the normalized PyTorch record is absent/skipped.
- RIDPy itself is not a PyPI dependency and is not audited by pip-audit as an upstream package.

## What this prerelease contains

- The Python RID package and existing five-module research API.
- Exact finite-set FLIS and optional order-variance analysis.
- Conditional second-order FLIS approximation, including face-local deterministic remainder bounds when valid caller-supplied suprema are available.
- Experimental adaptive FLIS policy and optional PyTorch interaction proposal scorer.
- A language-neutral finite-set FLIS contract with Rust and TypeScript kernel prototypes.

## What it does not claim

- It is not a validated theory, production autonomous intelligence system, or PyTorch/TensorFlow replacement.
- It does not establish general future-task transfer, improved retention, calibrated safety, or superiority.
- S1–S6 remain NOT PASSED. The ToxCast development pilot is inconclusive and the confirmatory protocol is not frozen.
- Rust and TypeScript are finite-set FLIS kernel prototypes, not complete ports of ASSE, SDPE, SFS, LKR, and CKEE.
- FLIS derivative certificates are conditional on caller-supplied uniform derivative bounds; the software does not estimate or certify them.

## Required release checks

The exact tagged commit must pass the release workflow: test suite, version alignment, tag/version match, wheel and sdist build, Twine validation, exact-wheel clean install, optional GNN/OGB extras, and CLI checks. Release notes must preserve the experimental status and negative findings. The release is a prerelease software package only; scientific validation and production review are separate future gates.
