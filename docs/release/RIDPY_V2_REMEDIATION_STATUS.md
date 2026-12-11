# RIDPy V2 remediation status

**Branch:** `remediation/ridpy-v2-blockers`  
**Remediation PR:** #135 (merged into parent PR #125, subsequently merged into `main`)  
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

At remediation head `b8f1b45c63f26a395c2671026c432ba0583f1d346c83a46fc06ca6271c7b2cb7`, the full conformance run [48392666058](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392666058) passed. It reported **645 Python tests passed, 8 skipped**, Rust workspace tests passed, TypeScript tests passed, TypeScript package dry-run passed, Python wheel/sdist build and Twine checks passed, clean wheel installation passed, and the integration benchmark passed.

The shared FLIS valid and invalid fixture coverage had already passed all four multi-language jobs at commit `02d79bef624fa40125214c931bdc52b2a77893bd1979dd635461dfa5a6c32e5c` in [run 48389816108](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48389816108). That workflow passed the Python reference fixtures, Rust core, TypeScript SDK, and same-runner timing tests, including the shared invalid-request error corpus.

The latest PR head has since advanced to `d90a19858447fe0d4f7f1227c8a90d8c11d76c6b9588f505b4ed29fa4a28b5a9`. New exact-head conformance, multi-language, and supply-chain runs are queued/running; earlier green runs are not being substituted for these checks. The latest source code and report should be treated as pending those exact-head results.

A successful conformance workflow does not certify mathematical assumptions, research outcomes, legal rights, or security beyond the checks performed.

## Open blockers — not honestly closable by documentation or CI

| Review finding | Status | Required evidence |
|---|---|---|
| RID-02 — FLIS F-13 derivative-bound certification | **PARTIALLY CLOSED FOR AFFINE-LOGIT BINARY LOGISTIC LOSS; GENERAL CASE OPEN** | Added a proved uniform operator-norm bound computed from the intervention design matrix for mean binary logistic loss with affine logits. It is outward-rounded and regression-tested. It does not cover nonlinear logits, arbitrary neural/GNN losses, multiclass softmax, or different objectives; baseline gradient/Hessian and their numerical estimation-error bounds still require justified inputs. Independent mathematical review remains outstanding. |
| RID-03 — S1–S6 scientific acceptance | **OPEN** | Frozen protocols, rights-cleared datasets, preregistered baselines/ablations, confirmatory experiments, complete results including negative outcomes, reproducibility artifacts, and independent replication. No confirmatory pass is claimed. |
| RID-05 — V2 package version | **ALPHA CANDIDATE BUILD PASSED; STABLE RELEASE OPEN** | The default branch carries an unpublished `2.0.0a1` candidate. The release-preparation branch now aligns `pyproject.toml`, `rid.__version__`, and `CITATION.cff` at `2.0.0` and adds a V2 API compatibility policy; no stable V2 package has been published. |
| RID-09 — cross-language canonical serialization | **FINITE-SET FLIS V2 PROFILE IMPLEMENTED; FULL LANGUAGE PARITY OPEN** | Python, Rust, and TypeScript expose the common snake_case result envelope and JCS byte serialization. A shared invalid-request corpus is run by all three runtimes and checks matching error categories. TypeScript accepts parsed objects, so raw duplicate JSON keys must be rejected by its upstream parser. This is not five-module parity or bit-identical floating-point output. |
| RID-10 — supply-chain hardening | **VULNERABILITY SCANS PASSED AT PRIOR EXACT HEAD; LOCK COVERAGE IMPROVED, STILL PARTIAL** | All workflow actions are immutable 40-character SHA pins; regression tests reject mutable refs and write-scoped contents/packages permissions. The audited 3606e9b6 environment had zero known vulnerabilities reported by pip-audit, npm audit, and cargo audit. Rust `Cargo.lock` and TypeScript `package-lock.json` are committed and CI uses `cargo --locked` and `npm ci`; Python's JCS dependency is exact-pinned. Added `requirements/python-audit-py311-linux.lock`, a 103-distribution pinned CPython 3.11/Linux snapshot used by the supply-chain job. It improves repeatability for that audit environment but is not a cross-platform/full Python-version lock and does not include package hashes. Exact latest-head SBOM/audit and external security assessment remain open.
| RID-11 — branch protection | **CONFIRMED BLOCKER: MAIN IS UNPROTECTED** | GitHub branch metadata for `main` reports `protected: false` and `protection.enabled: false`; the repository rulesets query returned an empty list. The protection endpoint is not writable through this integration and no branch-protection write tool is available. A repository administrator must enable required reviews/checks, disallow force-pushes, and restrict bypass before stable release. |

## Release decision

- **Software remediation branch:** release-safety, dataset-runtime removal, FLIS wire conformance and scoped F-13 work are implemented. Conformance passed at `b8f1b45c...`; the current head's latest conformance, multi-language and supply-chain checks are pending.
- **RIDPy V2 stable:** NOT READY. PR #135 and parent PR #125 have since been merged into `main`; PR #143 completed the structural learner integration audit. Current stable package preparation is tracked in PR #144.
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

The initial setuptools finding was remediated. A 103-distribution version-pinned Linux/CPython 3.11 audit environment lock is now committed at `requirements/python-audit-py311-linux.lock` and used by the supply-chain workflow. This improves repeatability for that specific audit environment but is not a cross-platform or all-supported-Python-version lock and does not include package hashes. The exact-head supply-chain run using this lock is still pending; zero-vulnerability results from earlier dependency snapshots do not close the current scan.


### Latest exact-head conformance

At remediation head `6b4273d07ca1b059468c9436212f2def91c8360ff33afc0dc7c1ae101281c61a`, the complete conformance job passed in [run 48387906905](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906905). The job includes Python test suite, Rust `--locked` tests, npm `ci` + TypeScript tests, TypeScript package archive dry run, Python build and Twine check, clean wheel installation with package/import version equality, and the five-module integration-overhead benchmark.

The complete earlier supply-chain audit [48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943) passed and its Python/npm/Rust reports were inspected below. That report is a historical snapshot at its recorded commit; later changes added a scoped Python audit lock and removed the retired data adapters. The exact-head scan for the current source is still pending, so the earlier zero-finding result is not treated as the current verdict.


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

The remediation branch exposes binary_logistic_affine_third_derivative_bound(A) in the public Python API. For
\[
L(x)=\frac1m\sum_{r=1}^m
\left[\log(1+e^{b_r+a_r^\top x})-y_r(b_r+a_r^\top x)\right],
\qquad y_r\in[0,1],
\]
the third derivative tensor is
\[
D^3L(x)=\frac1m\sum_{r=1}^m
p_r(1-p_r)(1-2p_r)\,a_r\otimes a_r\otimes a_r,
\qquad p_r=\sigma(b_r+a_r^\top x).
\]
Since \(\sup_{p\in[0,1]}|p(1-p)(1-2p)| = 1/(6\sqrt3) < 0.1\), and
\[
|a_r^\top u|\,|a_r^\top v|\,|a_r^\top w|
\le \|a_r\|_2^3\le\|a_r\|_1^3
\]
for unit Euclidean directions \(u,v,w\), a global bound is
\[
\boxed{M_3=\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3.}
\]
It is uniform over all \(x\in\mathbb R^d\), hence over the full Boolean intervention cube. The implementation treats finite input floats as exact binary64 values, accumulates positive terms with Decimal ceiling rounding, and rounds the final float upward. Invalid, ragged, non-finite, or overflowing inputs fail closed.

Tests cover the scalar coefficient maximum, outward rounding, zero design, invalid input, large-integer conversion overflow, and direct third-tensor contractions over multiple intervention points and unit directions. A full conformance job passed before the last quarantine updates; the latest head has its own rerun recorded below.

**Limitations:** this result only certifies the specified affine-logit binary logistic objective. It does not certify nonlinear intervention-to-logit mappings, arbitrary neural networks/GNNs, ReLU behavior across activation boundaries, multiclass softmax losses, or other objectives. The FLIS approximation still receives baseline gradient and Hessian values from the caller; their estimation/numerical errors must be independently bounded or derived. Thus general F-13 is not closed, and independent mathematical review of even this subcase remains required.

### Latest source-tree-quarantine head

The current PR #135 head at the time of this update is `d90a19858447fe0d4f7f1227c8a90d8c11d76c6b9588f505b4ed29fa4a28b5a9`. The recursive source tree contains no GOOD-PCBA or OGB implementation module under `src/rid`, no dataset-specific tests, no OGB workflow, and no obsolete GOOD-PCBA trigger. Regression tests assert the retired import names cannot be resolved.

At the current head, the following exact-head runs have been started:

- Remediation conformance: [48392723326](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392723326)
- Multi-language conformance: [48392738891](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392738891)
- Supply-chain audit: [48392723305](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392723305)

The default branch remains unprotected. Direct branch metadata for `main` returns `protected: false`, `protection.enabled: false`, and required-status-check enforcement `off`; the repository rulesets API returns an empty list. The non-publishing stable validation workflow therefore fails closed unless a repository administrator both enables the required protection settings and configures the Actions secret `RID_PROTECTION_AUDIT_TOKEN` with read-only repository-administration access. The workflow uses that separate token only to query branch protection; it does not grant write access. No branch-protection change has been made because no repository administration write tool is available.


### Exact-head CI refresh — commit 524d35d

At current PR #135 head `524d35d32a6d725c66284c80a00235799753dfc6cfc988769638cf9968639309`:

- Full remediation conformance passed in [run 48392998729](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392998729): complete Python tests, Rust `--locked` tests, TypeScript tests, package archive check, Python wheel/sdist build, clean alpha-wheel install/version check, and module integration benchmark.
- Cross-language FLIS conformance passed in [run 48393012943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48393012943): Python/Rust/TypeScript shared wire/invalid-input fixtures and same-runner timing.
- Locked supply-chain audit [run 48392998926](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48392998926) is still in progress. It installs the committed 103-entry Python 3.11 Linux lock, generates SBOMs, and audits Python/npm/Rust. Do not mark the latest-head supply audit passed until artifacts are uploaded and inspected.

The stable-release preflight is intentionally blocked until `RID_PROTECTION_AUDIT_TOKEN` is configured with read-only repository administration access and main's protection rules satisfy the policy. This secret is not present in the repository by default; no token has been created or inserted by this remediation run. Main itself remains unprotected, so the default-branch publisher risk is still real until the dedicated safety PR #128 is authorized and merged.


## Current status reconciliation (2026-12-10)

This file records the historical remediation work and exact-head evidence above. Subsequent repository state:

- PR #135 and parent integration PR #125 are merged into `main`.
- PR #139's scientific validation bridge and PR #143's structural learner integration/audit are merged into `main`.
- PR #144 prepares stable `2.0.0` metadata, the V2 API compatibility contract, migration notes, and a guarded manual PyPI Trusted Publishing workflow. It does not create a tag or publish.
- The stable release remains blocked on administrator-configured branch protection and release-tag ruleset, the read-only `RID_PROTECTION_AUDIT_TOKEN` secret, the protected `pypi` environment, PyPI Trusted Publisher configuration, exact-head CI/review, and explicit owner authorization.
- S1–S6 remain NOT PASSED; general F-13 remains open; independent mathematical/security review remains outstanding.


## 2026-12-11 mainline reconciliation — current authoritative software status

This section supersedes earlier PR/branch snapshots above for current repository integration status. Historical research findings and limitations remain unchanged.

- **Main at the time of this snapshot:** `d8227203082eb256c06f675efdf02a4306d721ff31922cea26ba265a79ee5526`.
- **Integration at the time of this snapshot:** PR #169/#171 were merged; PR #173 was merged; PR #175 was still open; PR #161/#172 were stale. This is a historical record, not the current PR state.
- **Package metadata:** `pyproject.toml`, `src/rid/__init__.py`, and `CITATION.cff` are aligned at `2.0.0`.
- **Publication:** no `v2.0.0` tag, GitHub Release, or PyPI upload has been created. Public PyPI remains at `1.0.0`.
- **Administration:** main branch protection, a no-bypass immutable `refs/tags/v*` ruleset, the read-only `RID_PROTECTION_AUDIT_TOKEN` Actions secret, the protected `pypi` environment, and the PyPI Trusted Publisher identity remain owner/admin actions.
- **Research:** S1–S6 remain NOT PASSED; general F-13 remains open; independent mathematical and security review remain outstanding. A software release must be labelled experimental and must not claim validated research, superiority, or production readiness.

### Follow-up fixes

- PR #173 fixed the positive-subnormal multiplication underflow in the singleton FLIS uncertainty path. All four exact-head workflows passed before merge.
- PR #175 adds one-shot per-task retention upper bounds and revalidates the resulting decision at the store gate. Its sequential SQLite path is deliberately fail-closed pending durable task-identity and per-task evidence binding; see issue #176.
- PR #174 was closed unmerged after its base became stale. Its changes were ported to current main in PR #175.

### Remaining sequence

1. Resolve the current P1 correctness PR #181 with exact-head CI and adversarial review.
2. Keep issue #176 fail-closed until durable sequential per-task evidence is implemented.
3. Reconcile current release documentation and verify the release workflow's exact-SHA binding.
4. Verify GitHub branch/tag protections, PyPI environment and Trusted Publisher settings.
5. Recheck exact main SHA, package artifacts, clean installation and a non-publishing release workflow.
6. Only after all gates and explicit owner authorization, create the protected annotated `v2.0.0` tag and separately authorize publication.

No tag or publication is authorised by this status update.


## 2026-12-11 post-merge update — PR #175

- Current main: `954ab6ead812944628c38554f79245990394754512e5613b9dc96cab1fc4662c`.
- PR #173 (FLIS underflow correction) and PR #175 (one-shot task-wise retention gates) are merged. Each passed Python compatibility, benchmark/tests, PyTorch, optional GCN/GAT, and package-build workflows on its exact PR head.
- The task-wise evaluator preserves the aggregate gate and adds Bonferroni-adjusted per-task upper bounds. Sequential SQLite validation rejects this configuration until per-task IDs, observations, bounds, and budgets are durably reserved and recomputed inside the transaction; see issue #176.
- No V2 tag or PyPI publication exists. S1–S6 remain NOT PASSED; general FLIS F-13 and independent mathematical/security review remain outstanding.


## 2026-12-11 PR rebasing update

- The older PR #172 (release documentation) and PR #161 (Rust dependency update) were closed unmerged because their base commits were stale.
- Their work was ported to current main: documentation is now PR #179 and the `serde_json_canonicalizer 0.4.1` update is PR #180.
- PR #180 was merged after five exact-head workflows passed. PR #179 is superseded by this current documentation reconciliation because its status snapshots were contradictory. PR #181 contains the P1 FLIS and validated-retention corrections and is awaiting exact-head CI. PR #159 remains a draft research-branch proof register, not a release approval.


## 2026-12-11 current execution update

- Current main at the start of this documentation refresh: `a888ad64b787abe5870dd98987d6c2c816feae0c5e2b482e4f6aa8b6211b7471`.
- PR #173 and #175 remain merged. PR #180 is merged after five exact-head workflows passed.
- PR #183 merged the P1 correctness remediation: FLIS outward rounding, fresh task-wise validation, and extreme-alpha numerical stability. All exact-head engineering workflows passed before merge. PR #186 merged exact approved-SHA binding to the PyPI publisher.
- PR #179's original documentation patch contained contradictory historical snapshots and was superseded by the final documentation reconciliation (PR #188).
- Sequential SQLite task-wise retention remains fail-closed under issue #176. S1–S6 remain NOT PASSED; no research claim is upgraded.
- No V2 tag or PyPI publication is authorised.


## Post-PR #183 update

- Current main: `ef4b6cf8f4639f6768683343a0a9388d67bed36cd4d0e85cdf47d1785c0515cf`.
- PR #183 is merged. The merged fix covers FLIS positive-subnormal division/multiplication paths, fresh task-wise retention validation, and stable extreme-alpha handling.
- PR #186 merged exact approved-release-SHA binding. Set `RIDPY_V2_RELEASE_SHA` only after an exact release commit is selected and independently audited.
- Sequential SQLite task-wise retention remains fail-closed under issue #176. S1–S6 remain NOT PASSED. No tag or publication is authorised.


## Post-PR #186 update

- Current main: `069486daa2788c076aacfb005cf5754dbd00b4b013215e8eeb26ad8e73fa76b8`.
- PR #186 merged the exact approved-release-SHA check. The publisher now fails closed unless `v2.0.0` resolves to the owner-approved `RIDPY_V2_RELEASE_SHA` value.
- Administrator configuration and a non-publishing exact-tag test remain outstanding. No tag or publication is authorised.


## Final execution update — 2026-12-11

- Last code-bearing main commit before PR #199's documentation-only status refresh: `ab5e8e0f86f679928da5d90121dd34d2f92e7aff32cc253b2560f2ab83624eef`.
- PR #190 merged the synthetic query-custodian client contract and corrected the S1 benefit sign convention. The external custodian service and cryptographic deployment remain unimplemented.
- PR #192 merged stable alpha calculations for one-shot task-wise and sequential inference; PR #196 extended this to power planning and paired-cluster inference.
- PR #194 exported the query-custodian protocols. PR #198 merged runner-level candidate/measurement/query count, wall-clock, and process-CPU budgets, partial usage snapshots on budget failure, and a budget hash/value binding in the frozen selection artifact.
- The compute meter does not cover candidate generation before the runner, GPU/memory, child processes, peak RSS, energy, optimizer-step counts, or external infrastructure costs. A frozen study run manifest is still required.
- Sequential SQLite task-wise retention remains fail-closed (issue #176). S1–S6 remain NOT PASSED. No confirmatory dataset was accessed and no confirmatory experiment was run.
- No `v2.0.0` tag or PyPI publication is authorised. The exact release SHA secret, protected PyPI environment, Trusted Publisher configuration, and branch/tag protections require administrator verification. No independent human review is recorded.
