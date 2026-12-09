# RIDPy V2 remediation status

**Branch:** `remediation/ridpy-v2-blockers`  
**Remediation PR:** #135 (draft; targets the RIDPy V2 integration branch in PR #125)  
**Baseline integration commit:** `b47257bba746a8aa041dd32b91a15961534847e187402fcc34b7547bfb38eac1`

This record separates repository changes from external proof obligations. A software change must not be represented as scientific validation or legal clearance.

## Remediation implemented in this branch

| Review finding | Disposition | Evidence / boundary |
|---|---|---|
| RID-01 — five-module responsibility gap | **Addressed by narrowing claims** | README and architecture docs now state that ASSE ranks caller-supplied evaluations, SDPE stores unverified evidence references and human review, SFS evaluates caller-supplied samples rather than simulating tasks, LKR is local versioned persistence, and CKEE is descriptive rather than causal. The broader autonomous/predictive/causal capabilities are not claimed as implemented. |
| RID-04 — automatic research release | **Code fix implemented; integration pending** | `.github/workflows/research-release.yml` is manual, read-only, and non-publishing. Push-triggered release, tag movement, GitHub Release creation, and external benchmark-artifact download were removed. |
| TestPyPI publication path | **Code fix implemented; integration pending** | `.github/workflows/test-pypi.yml` builds and uploads a validation artifact only; it no longer publishes to TestPyPI. |
| RID-06 — unsafe GOOD-PCBA deserialization | **Mitigated in retained loader** | GOOD-PCBA loader and preflight entry points fail closed. Remaining private compatibility deserialization uses `weights_only=True` and has no unrestricted fallback. |
| RID-07 — retired dataset execution paths | **Partially addressed** | GOOD-PCBA loading/preflight and OGB experiment runner are disabled. Historical adapter/model code and research artifacts remain in source for provenance; this is not a legal clearance or a claim that every historical module was deleted. |
| RID-08 — stale OGB PyPI install job | **Code fix implemented; integration pending** | The OGB-extra job was removed from `.github/workflows/pypi-clean-install.yml`. |
| Release workflow safety test gap | **Code fix implemented; integration pending** | Tests inspect every workflow for GitHub Release publishing, PyPI publishing, forced tag updates, and release-asset overwrite mechanisms. |

## Exact-head verification

The remediation branch has had successful conformance runs at prior commits, including:

- `09b04d80eb2c40d877cc9f180ae9d969139c51cf8a6184da71cafb55c920a4eb` — full Python/Rust/TypeScript, package build, clean-wheel install, and integration-overhead benchmark.
- `d06be0fbfe3e74015cc21661091f3053e38aa20aad1358871634c5ff18685460` — full conformance plus the multi-language Python/Rust/TypeScript kernel test and benchmark workflow. Both passed.

Newer commits add JCS wire adapters, immutable action-pin enforcement, and a first SBOM/vulnerability audit workflow. Their exact-head runs are being executed separately; prior green runs do not certify these later changes. This record must be refreshed with the exact SHA, run URLs, and audit outcomes before any release decision.

A successful conformance workflow does not certify mathematical assumptions, research outcomes, legal rights, or security beyond the checks performed.

## Open blockers — not honestly closable by documentation or CI

| Review finding | Status | Required evidence |
|---|---|---|
| RID-02 — FLIS F-13 derivative-bound certification | **OPEN** | Independent model/domain-specific uniform third-derivative bound, or an explicitly limited conditional-certificate claim reviewed by a mathematician. The implementation can check arithmetic consistency but cannot prove a caller-supplied bound is true. |
| RID-03 — S1–S6 scientific acceptance | **OPEN** | Frozen protocols, rights-cleared datasets, preregistered baselines/ablations, confirmatory experiments, complete results including negative outcomes, reproducibility artifacts, and independent replication. No confirmatory pass is claimed. |
| RID-05 — V2 package version | **ALPHA CANDIDATE BUILD PASSED; STABLE RELEASE OPEN** | An unpublished `2.0.0a1` candidate is aligned across `pyproject.toml`, `rid.__version__`, and `CITATION.cff`. The wheel/sdist build, metadata validation, and isolated wheel installation passed in remediation CI. Stable `2.0.0` remains blocked pending the remaining gates and API compatibility review. |
| RID-09 — cross-language canonical serialization | **IMPLEMENTED FOR THE FINITE-SET FLIS V2 WIRE PROFILE; FULL LANGUAGE PARITY STILL OPEN** | Python, Rust, and TypeScript now expose the same snake_case result envelope, JCS response serialization, stable error codes, a common error schema, and byte-for-byte pair fixture tests. The TypeScript API accepts an already-parsed object; raw duplicate-key rejection is performed by the Python and Rust JSON-text adapters, and TS callers must reject duplicate keys before object construction. This is not five-module parity or a bit-identical floating-point guarantee. Exact latest-head workflow results are pending. |
| RID-10 — supply-chain hardening | **VULNERABILITY AUDIT PASSED; LOCKFILE HARDENING PARTIAL** | All workflow actions are immutable 40-character SHA pins; regression tests reject mutable refs and write-scoped contents/packages permissions. The exact candidate environment was scanned with read-only CycloneDX SBOM and vulnerability tools for Python `[dev,gnn]`, npm, and Rust. The inspected reports show zero known vulnerabilities in all three ecosystems. Rust `Cargo.lock` and TypeScript `package-lock.json` are committed and CI uses `cargo --locked` and `npm ci`; Python's JCS dependency is exact-pinned. The original setuptools 79.0.1 advisories were addressed by raising the build-system floor to 83.0.0 and scanning with setuptools 84.2.1. Full Python dev/optional-extra lockfile reproducibility and independent supply-chain assessment remain open. |
| RID-11 — branch protection | **OPEN / ADMIN EVIDENCE REQUIRED** | Repository administrator must provide ruleset/branch-protection evidence for required reviews/checks, force-push restrictions, and bypass policy. |

## Release decision

- **Software remediation branch:** implemented changes; exact-head conformance workflow passed.
- **RIDPy V2 stable:** NOT READY. PR #135 is draft and unmerged; integration into PR #125 is pending.
- **Research validated:** NOT VALIDATED. F-13 and S1–S6 remain open.
- **Dataset rights:** GOOD-PCBA and OGB remain unapproved for new RID experiments or redistribution. The fail-closed controls are operational safeguards, not legal opinions.
- **Publication:** no stable tag, GitHub Release, TestPyPI publication, or PyPI publication was performed.

Do not close the remaining research, licensing, or administrative gates based on the successful conformance workflow.


### Supply-chain audit finding and remediation

The first completed SBOM run `48384993323` produced CycloneDX artifacts. It found that the audit job's inherited `setuptools==79.0.1` component was affected by the 2026 GHSA/PYSEC advisories (the PYSEC-2026-3447 record appeared twice in the SBOM under alias IDs). The scan exited non-zero for Python; npm and Rust reported zero known vulnerabilities. This was a scanner/build-tool environment finding, not a vulnerability in the RID runtime package.

The remediation:
- Raise `build-system.requires` to `setuptools>=83.0.0`, which includes the upstream fix for the Unicode-normalization source-distribution exclusion issue.
- Upgrade `pip` and `setuptools` before the Python environment audit.
- Commit the generated `Cargo.lock` and `packages/rid-ts/package-lock.json`; use `cargo test --workspace --locked` and `npm ci` in CI.
- Pin the Python runtime JCS dependency to `rfc8785==0.1.4`.

The corrected scan is pending. Do not mark RID-10 passed until exact-head artifact review confirms the resolved setuptools version and all three reports have been reviewed.


### Latest exact-head conformance

At remediation head `6b4273d07ca1b059468c9436212f2def91c8360ff33afc0dc7c1ae101281c61a`, the complete conformance job passed in [run 48387906905](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906905). The job includes Python test suite, Rust `--locked` tests, npm `ci` + TypeScript tests, TypeScript package archive dry run, Python build and Twine check, clean wheel installation with package/import version equality, and the five-module integration-overhead benchmark.

The dedicated latest supply-chain run for this head is [48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943). It is still executing the Python `[dev,gnn]` SBOM/audit stage. Earlier completed supply scan [48386294143](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48386294143) reported zero Python, npm, and Rust audit findings on its recorded environment, with `setuptools==84.2.1`; however, its audited commit predates the latest lockfile and Rust SBOM workflow refactor. The current exact-head run, including the replacement Cargo-metadata SBOM generator, must complete before RID-10 is closed.


### Default-branch release control status

The default branch `main` still contains the legacy `v*` tag-push workflow that creates GitHub Releases and publishes to PyPI. The dedicated draft safety PR [#128](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/128) replaces that path with manual, non-publishing validation and removes research-tag mutation. Its exact-head CI completed successfully across seven workflows on commit `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d`.

PR #128 is still draft and unmerged. Therefore its protection does **not** apply to `main` yet. The default-branch tag-triggered publisher remains a live repository configuration risk until an authorized change is merged. This remediation run has not merged PR #128 or changed `main`.


### Completed supply-chain audit evidence

The complete read-only SBOM/vulnerability workflow passed at audited commit `6b4273d07ca1b059468c9436212f2def91c8360ff33afc0dc7c1ae101281c61a` in [run 48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943). I downloaded and inspected the published artifact `rid-v2-supply-chain-audit` (artifact ID `16327965367`).

- **Python:** pip-audit exit code 0; CycloneDX 1.4 SBOM contains 103 components and zero vulnerability records. The audited environment installed `.[dev,gnn]`, including `torch==2.15.0`, `torch-geometric==2.8.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `rfc8785==0.1.4`, `pip==26.3`, and `setuptools==84.2.1`.
- **npm:** npm audit exit code 0; zero info/low/moderate/high/critical findings. The CycloneDX 1.5 SBOM records `canonicalize==5.1.0`.
- **Rust:** cargo audit exit code 0; 14 locked dependencies and zero known advisories. The generated CycloneDX 1.5 BOM contains 14 components/dependency nodes and all dependency references resolve.

All three audit-exit-code files in the artifact contain `0`. This is a scan of the recorded dependency resolution and advisory database at the run date, not a guarantee against unknown vulnerabilities or future advisories. The Python development/optional-extra environment is captured in the artifact's `python-environment-freeze.txt`; a committed full Python lockfile is still outstanding, so reproducible Python environment resolution is not fully closed. The audit did not perform penetration testing or source-code security review.
