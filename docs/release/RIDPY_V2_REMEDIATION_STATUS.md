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
| RID-06 — unsafe GOOD-PCBA deserialization | **Removed from active runtime** | GOOD-PCBA loader and preflight modules were removed from `src/rid`; no unrestricted pickle-loading path is shipped in the V2 source tree. Historical code remains recoverable from Git history only. |
| RID-07 — retired dataset execution paths | **Runtime/package removal implemented; rights restriction remains** | All eight GOOD-PCBA/OGB adapter modules, their dataset-specific tests, the OGB workflow, and obsolete smoke trigger were removed from active source/test/workflow trees. Regression tests assert the modules cannot be resolved as `rid` imports. No dataset use is approved. |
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
| RID-02 — FLIS F-13 derivative-bound certification | **PARTIALLY CLOSED FOR AFFINE-LOGIT BINARY LOGISTIC LOSS; GENERAL CASE OPEN** | Added a proved uniform operator-norm bound computed from the intervention design matrix for mean binary logistic loss with affine logits. It is outward-rounded and regression-tested. It does not cover nonlinear logits, arbitrary neural/GNN losses, multiclass softmax, or different objectives; baseline gradient/Hessian and their numerical estimation-error bounds still require justified inputs. Independent mathematical review remains outstanding. |
| RID-03 — S1–S6 scientific acceptance | **OPEN** | Frozen protocols, rights-cleared datasets, preregistered baselines/ablations, confirmatory experiments, complete results including negative outcomes, reproducibility artifacts, and independent replication. No confirmatory pass is claimed. |
| RID-05 — V2 package version | **ALPHA CANDIDATE BUILD PASSED; STABLE RELEASE OPEN** | An unpublished `2.0.0a1` candidate is aligned across `pyproject.toml`, `rid.__version__`, and `CITATION.cff`. The wheel/sdist build, metadata validation, and isolated wheel installation passed in remediation CI. Stable `2.0.0` remains blocked pending the remaining gates and API compatibility review. |
| RID-09 — cross-language canonical serialization | **FINITE-SET FLIS V2 PROFILE IMPLEMENTED; FULL LANGUAGE PARITY OPEN** | Python, Rust, and TypeScript expose the common snake_case result envelope and JCS byte serialization. A shared invalid-request corpus is run by all three runtimes and checks matching error categories. TypeScript accepts parsed objects, so raw duplicate JSON keys must be rejected by its upstream parser. This is not five-module parity or bit-identical floating-point output. |
| RID-10 — supply-chain hardening | **VULNERABILITY AUDIT PASSED; LOCKFILE HARDENING PARTIAL** | All workflow actions are immutable 40-character SHA pins; regression tests reject mutable refs and write-scoped contents/packages permissions. The exact candidate environment was scanned with read-only CycloneDX SBOM and vulnerability tools for Python `[dev,gnn]`, npm, and Rust. The inspected reports show zero known vulnerabilities in all three ecosystems. Rust `Cargo.lock` and TypeScript `package-lock.json` are committed and CI uses `cargo --locked` and `npm ci`; Python's JCS dependency is exact-pinned. The original setuptools 79.0.1 advisories were addressed by raising the build-system floor to 83.0.0 and scanning with setuptools 84.2.1. Full Python dev/optional-extra lockfile reproducibility and independent supply-chain assessment remain open. |
| RID-11 — branch protection | **CONFIRMED BLOCKER: MAIN IS UNPROTECTED** | GitHub branch metadata for `main` reports `protected: false` and `protection.enabled: false`; the repository rulesets query returned an empty list. The protection endpoint is not writable through this integration and no branch-protection write tool is available. A repository administrator must enable required reviews/checks, disallow force-pushes, and restrict bypass before stable release. |

## Release decision

- **Software remediation branch:** code changes are implemented; conformance passed at prior exact heads. The latest source-tree-quarantine head is undergoing its own conformance and multi-language reruns.
- **RIDPy V2 stable:** NOT READY. PR #135 is draft and unmerged; integration into PR #125 is pending.
- **Research validated:** NOT VALIDATED. The third-derivative-bound component of F-13 is partially closed for affine-logit binary logistic loss only; general F-13 remains open. S1–S6 remain NOT PASSED.
- **Dataset rights:** GOOD-PCBA and OGB remain unapproved for new RID experiments or redistribution. Their runtime adapters, dataset-specific tests, and OGB workflow were removed from the V2 source/test/workflow trees. This is a software quarantine, not legal clearance.
- **Publication:** no stable tag, GitHub Release, TestPyPI publication, or PyPI publication was performed.

Do not close the remaining research, licensing, or administrative gates based on the successful conformance workflow.


### Supply-chain audit finding and remediation

The first completed SBOM run `48384993323` produced CycloneDX artifacts. It found that the audit job's inherited `setuptools==79.0.1` component was affected by the 2026 GHSA/PYSEC advisories (the PYSEC-2026-3447 record appeared twice in the SBOM under alias IDs). The scan exited non-zero for Python; npm and Rust reported zero known vulnerabilities. This was a scanner/build-tool environment finding, not a vulnerability in the RID runtime package.

The remediation:
- Raise `build-system.requires` to `setuptools>=83.0.0`, which includes the upstream fix for the Unicode-normalization source-distribution exclusion issue.
- Upgrade `pip` and `setuptools` before the Python environment audit.
- Commit the generated `Cargo.lock` and `packages/rid-ts/package-lock.json`; use `cargo test --workspace --locked` and `npm ci` in CI.
- Pin the Python runtime JCS dependency to `rfc8785==0.1.4`.

The initial setuptools finding was remediated. The completed scan below confirms setuptools 84.2.1 and zero known findings across Python, npm, and Rust for its audited dependency snapshot. This is a dated advisory scan, not a guarantee against unknown/future vulnerabilities; a full committed Python lockfile remains outstanding.


### Latest exact-head conformance

At remediation head `6b4273d07ca1b059468c9436212f2def91c8360ff33afc0dc7c1ae101281c61a`, the complete conformance job passed in [run 48387906905](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906905). The job includes Python test suite, Rust `--locked` tests, npm `ci` + TypeScript tests, TypeScript package archive dry run, Python build and Twine check, clean wheel installation with package/import version equality, and the five-module integration-overhead benchmark.

The complete supply-chain audit [48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943) passed and its Python/npm/Rust reports were inspected below. Newer commits add the logistic derivative helper, extra tests, and removal of retired data adapters; the exact-head supply scan for the latest source-tree-quarantine head is being rerun.


### Default-branch release control status

The default branch `main` still contains the legacy `v*` tag-push workflow that creates GitHub Releases and publishes to PyPI. The dedicated draft safety PR [#128](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/128) replaces that path with manual, non-publishing validation and removes research-tag mutation. Its exact-head CI completed successfully across seven workflows on commit `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d`.

PR #128 is still draft and unmerged. Therefore its protection does **not** apply to `main` yet. The default-branch tag-triggered publisher remains a live repository configuration risk until an authorized change is merged. This remediation run has not merged PR #128 or changed `main`.


### Completed supply-chain audit evidence

The complete read-only SBOM/vulnerability workflow passed at audited commit `6b4273d07ca1b059468c9436212f2def91c8360ff33afc0dc7c1ae101281c61a` in [run 48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943). I downloaded and inspected the published artifact `rid-v2-supply-chain-audit` (artifact ID `16327965367`).

- **Python:** pip-audit exit code 0; CycloneDX 1.4 SBOM contains 103 components and zero vulnerability records. The audited environment installed `.[dev,gnn]`, including `torch==2.15.0`, `torch-geometric==2.8.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `rfc8785==0.1.4`, `pip==26.3`, and `setuptools==84.2.1`.
- **npm:** npm audit exit code 0; zero info/low/moderate/high/critical findings. The CycloneDX 1.5 SBOM records `canonicalize==5.1.0`.
- **Rust:** cargo audit exit code 0; 14 locked dependencies and zero known advisories. The generated CycloneDX 1.5 BOM contains 14 components/dependency nodes and all dependency references resolve.

All three audit-exit-code files in the artifact contain `0`. This is a scan of the recorded dependency resolution and advisory database at the run date, not a guarantee against unknown vulnerabilities or future advisories. The Python development/optional-extra environment is captured in the artifact's `python-environment-freeze.txt`; a committed full Python lockfile is still outstanding, so reproducible Python environment resolution is not fully closed. The audit did not perform penetration testing or source-code security review.


### F-13: proved model-specific logistic-loss subcase

The remediation branch now exposes `binary_logistic_affine_third_derivative_bound(A)` in the public Python API. For
\\[\nL(x)=\frac1m\sum_{r=1}^m
\left[\log(1+e^{b_r+a_r^\top x})-y_r(b_r+a_r^\top x)\right],
\qquad y_r\in[0,1],
\\]\nthe third derivative tensor is
\\[\nD^3L(x)=\frac1m\sum_{r=1}^m
p_r(1-p_r)(1-2p_r)\,a_r\otimes a_r\otimes a_r,
\qquad p_r=\sigma(b_r+a_r^\top x).
\\]\nSince `max |p(1-p)(1-2p)| = 1/(6√3) < 0.1`, and
\\[\n|a_r^\top u|,|a_r^\top v|,|a_r^\top w|
\le \|a_r\|_2^3\le\|a_r\|_1^3
\\]\nfor unit Euclidean directions \\(u,v,w\\), a global bound is
[
\boxed{M_3=\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3.}
\\]\nIt is uniform over all (x\in\mathbb R^d), hence over the full Boolean intervention cube. The implementation treats finite input floats as exact binary64 values, accumulates positive terms with Decimal ceiling rounding, and rounds the final float upward. Invalid/ragged/overflowing inputs fail closed.

Tests cover the scalar coefficient maximum, outward rounding, zero design, invalid input, large-integer conversion overflow, and direct third-tensor contractions over multiple intervention points and unit directions. The conformance job passed at commit `02d79bef624fa40125214c931bdc52b2a77893bd1979dd635461dfa5a6c32e5c` in [run 48389800464](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48389800464), before the last additional contraction/overflow tests were added.

**Limitations:** this result only certifies the specified affine-logit binary logistic objective. It does not certify nonlinear intervention-to-logit mappings, arbitrary neural networks/GNNs, ReLU behavior across activation boundaries, multiclass softmax losses, or other objectives. The FLIS approximation still receives baseline gradient and Hessian values from the caller; their estimation/numerical errors must be independently bounded or derived. Thus general F-13 is not closed, and independent mathematical review of even this subcase remains required.


### Latest source-tree-quarantine head

The current PR #135 head at the time of this update is `2217b718228351c93f4069d52f1639f51c772581c0039cbad9ab145c68406372`. At this commit, the recursive source tree contains no GOOD-PCBA or OGB implementation module under `src/rid`, no dataset-specific GOOD-PCBA test module, and no OGB workflow. The release-safety tests assert that the retired imports are absent. The latest validation runs are queued:

- Remediation conformance: [48391296414](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48391296414)
- Multi-language conformance: [48391310817](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48391310817)
- Supply-chain audit: [48391296430](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48391296430)

The default branch remains unprotected. Direct branch metadata for `main` returns `protected: false`, `protection.enabled: false`, and required-status-check enforcement `off`; the repository rulesets API returns an empty list. This is a confirmed administrative blocker, not merely an API-permission uncertainty. No branch protection change has been made because no repository administration write tool is available.
