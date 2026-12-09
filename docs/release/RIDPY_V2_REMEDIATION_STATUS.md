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

The remediation conformance workflow completed successfully on the current reviewed candidate commit:

`09b04d80eb2c40d877cc9f180ae9d969139c51cf8a6184da71cafb55c920a4eb`

Workflow run: [48382030810](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48382030810)

The single conformance job passed:
- Complete Python test suite.
- Rust FLIS tests.
- TypeScript FLIS tests.
- TypeScript package archive dry run.
- Python wheel and source-distribution build and metadata validation.
- Clean isolated wheel installation.
- Five-module integration-overhead benchmark and artifact upload.

This verifies the recorded workflow execution at that exact commit. It does not independently certify mathematical assumptions, research outcomes, legal rights, or security beyond the checks performed.

## Open blockers — not honestly closable by documentation or CI

| Review finding | Status | Required evidence |
|---|---|---|
| RID-02 — FLIS F-13 derivative-bound certification | **OPEN** | Independent model/domain-specific uniform third-derivative bound, or an explicitly limited conditional-certificate claim reviewed by a mathematician. The implementation can check arithmetic consistency but cannot prove a caller-supplied bound is true. |
| RID-03 — S1–S6 scientific acceptance | **OPEN** | Frozen protocols, rights-cleared datasets, preregistered baselines/ablations, confirmatory experiments, complete results including negative outcomes, reproducibility artifacts, and independent replication. No confirmatory pass is claimed. |
| RID-05 — V2 package version | **ALPHA CANDIDATE BUILD PASSED; STABLE RELEASE OPEN** | An unpublished `2.0.0a1` candidate is aligned across `pyproject.toml`, `rid.__version__`, and `CITATION.cff`. The wheel/sdist build, metadata validation, and isolated wheel installation passed in remediation CI. Stable `2.0.0` remains blocked pending the remaining gates and API compatibility review. |
| RID-09 — cross-language canonical serialization | **OPEN** | Implement and test common canonical JSON/JCS wire adapters and structured error envelopes across Python, Rust, and TypeScript. Current parity is limited to the finite-set FLIS kernel and shared fixtures. |
| RID-10 — supply-chain hardening | **OPEN** | Immutable SHA-pinned third-party Actions, SBOM generation, dependency review/vulnerability assessment, and release-integrity evidence. |
| RID-11 — branch protection | **OPEN / ADMIN EVIDENCE REQUIRED** | Repository administrator must provide ruleset/branch-protection evidence for required reviews/checks, force-push restrictions, and bypass policy. |

## Release decision

- **Software remediation branch:** implemented changes; exact-head conformance workflow passed.
- **RIDPy V2 stable:** NOT READY. PR #135 is draft and unmerged; integration into PR #125 is pending.
- **Research validated:** NOT VALIDATED. F-13 and S1–S6 remain open.
- **Dataset rights:** GOOD-PCBA and OGB remain unapproved for new RID experiments or redistribution. The fail-closed controls are operational safeguards, not legal opinions.
- **Publication:** no stable tag, GitHub Release, TestPyPI publication, or PyPI publication was performed.

Do not close the remaining research, licensing, or administrative gates based on the successful conformance workflow.
