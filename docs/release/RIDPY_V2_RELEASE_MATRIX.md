# RIDPy V2 Stable Release Matrix

**Target:** `ridpy==2.0.0`  
**Snapshot date:** 2026-12-09  
**Snapshot base:** `main` at `2db2a9bb1e6d8be157bf7755321cd3497c47bbe850d0e6dc4662e9cca36c551e`  
**Decision:** NOT READY — publication prohibited.

Legend: `PASS (CI only)` means the exact PR head has the listed completed successful workflow runs. It does not mean independent review, scientific validation, merge approval, or release-gate completion.

## 1. Specialist PR matrix

| PR | Workstream | Branch | Exact head SHA | Changed files | CI result | Review | Status / next action |
|---|---|---|---|---:|---|---|---|
| #128 | Release workflow safety | `fix/rid-v2-release-evidence-immutability` | `2cbe0042fe4c73855eeb54ec5e6948de3f2b53d01439b0ff076d77200758677b` | 2 | 7/7 success | None recorded | First review candidate; verify owner approval and repository protections |
| #130 | FLIS numerical correctness | `fix/flis-local-certificate-audit` | `ecb9579683402f53ad473c1051ce2c0324998ade3a4eb61712a8263162557a2c` | 11 | 0/6 completed; 6 pending | Principal review comment posted | Derivative-error propagation/outward widening and Hessian-error symmetry audit added; F-13 remains open because caller-supplied third-derivative bounds and formal interval proof are unresolved |
| #129 | LKR atomic commits | `fix/atomic-retention-commits` | `50d09744e5e6146bff6cfb279b597fdfc2f12098974fc8cb28078524cd404f36` | 7 | 0/6 completed; 6 pending | Principal review comment posted | Added defensive snapshots, CandidateEvaluation/patch and initial-state validation, strict version validation; OGB smoke gated to manual dispatch |
| #127 | Cross-language FLIS | `task-7/multilanguage-conformance` | `3998d1b87c5fbb4b783ee2e287b1325c493672c5b60e8a2f49f6fa36ca4699c6` | 27 | 0/7 completed; 7 pending | Principal review comment posted | Python error mapping aligned to the wire contract; Rust/TS Shapley overflow checks included; full five-module ports remain out of scope |
| #125 | Five-module integration | `audit/rid-five-module-integration-2026-12-09` | `6d075e39a5ccd35f57b72bf61b01d77729b2c3f879773a3b45961c461b3db4ec` | 16 | 4/6 success; 2 pending | Principal integration comment posted | Integrated PR #129 transaction semantics; stale-evaluation tests cover memory and SQLite; OGB smoke gated to manual dispatch. Await 2 remaining checks |
| #126 | Scientific evidence protocols | `research/s2-s6-scientific-validation-2026-12-09` | `e40f13ba9cf5df1da74e2770bf60c9666f64658f7d8477b7cee1ad5cf7d5e9af` | 8 | 0/6 completed; 6 pending | Principal status comment posted | Tracker records GOOD-PCBA retirement, manual-only OGB smoke, and OGB rights still unverified; S1–S6 remain NOT PASSED |
| #131 | Release-control documentation | `integration/ridpy-v2-release-control` | `db842ddbcc4a0ef9439ff2e1734d059bb70ed5de17152fcdcef7212e4c8b63af` | 5 | 0/5 completed; 5 pending | None recorded | Updated matrix/blockers/log and manual-only OGB workflow; draft control PR |
| #124 | Package candidate | `release/ridpy-2.0.0a1` | `4d7cd002fedaaf3a94bded6ec5f66bf71d611da3c218c3fccda9168c9310592c` | 12 | 7/7 success | None recorded | Alpha candidate only; do not merge/publish. Create a new stable 2.0.0 candidate after integration |
| #132 | Software/data licensing boundary | `docs/apache-license-and-dataset-boundary` | `4cb68b57ce056375a2942908102a484350f156659f442385b61cd41ee73df1e2` | 4 | 0/6 completed; 6 pending | Principal review comment posted | Clarifies Apache-2.0 software vs data terms; obsolete license classifier removed for PEP 639 compatibility |
| #133 | GOOD-PCBA operational retirement | `chore/retire-goodpcba-ci-and-cli` | `d175e9a54871a3111112237da54ab1f029e1e0d7eb57e7295c298efddd4b0e24` | 6 | 0/5 completed; 5 pending | None recorded | Deletes active GOOD-PCBA workflows and package CLI entry points; draft, not merged |
| #134 | S1 experiment workflow safety | `research/gate-automatic-ogb-data-smoke` | `0ef95a29409813c563c89376fc80ddbfd27737ef3aa21c14d384265de971440e` | 1 | 4/6 success; 2 pending | Principal comment posted | PR runs core tests only; OGB data-smoke job is hard-disabled with `if: false` pending source-rights review and S1 preregistration |
| #67 | Dataset licensing/provenance | `docs/goodpcba-license-audit` | `ff8d953c5ac3ec070f1abf792b171ce074b35bf6852e868bc6512b3b7817df0f` | 2 | Not counted as release CI | None recorded | Historical source-term audit; no permission obtained or claimed. Dataset retired from active pipeline |

### Current exact-head CI status

- #124: 0/7 completed, 7 pending after the OGB rights gate was propagated (alpha candidate; not suitable for stable release).
- #125: 1/6 successful, 5 pending after OGB rights gate propagation; earlier package build and test checks passed on prior head.
- #126: 0/6 completed, 6 pending after OGB rights/artifact documentation and gate propagation.
- #127: 0/7 completed, 7 pending after OGB rights gate propagation; previous exact-head CI was 7/7.
- #128: 0/6 completed, 6 pending after OGB rights gate propagation; previous exact-head CI was 7/7 and release workflow is validation-only.
- #129: 0/6 completed, 6 pending after OGB rights gate propagation; previous exact-head CI was 3/6 with remaining checks pending.
- #130: 0/6 completed, 6 pending after Hessian-error symmetry and OGB rights gate changes; previous exact-head CI was 3/6.
- #131: 0/5 completed, 5 pending on the latest control-doc head.
- #134: 4/6 successful, 2 pending on the rights-gated head; PR validation passed and data-smoke remains skipped.
- #132: 0/6 completed, 6 pending after OGB rights gate propagation; previous exact-head CI was 6/6.
- #133: 0/5 completed, 5 pending after OGB rights gate propagation; previous exact-head CI was 5/5.


## 2. Confirmed file conflicts

| PRs | Shared paths | Required resolution |
|---|---|---|
| #125 + #127 | `src/rid/api.py` | Integrate one canonical export/API contract |
| #125 + #129 | `src/rid/engine.py`, `src/rid/lkr/sqlite_store.py`, `src/rid/lkr/store.py` | #125 now incorporates the transaction contract; verify identical behavior and combined concurrency/rollback tests |
| #125 + #130 | `src/rid/api.py` | Reconcile API exports and audit result schema |
| #127 + #130 | `src/rid/api.py`, `src/rid/core/__init__.py` | Reconcile FLIS v2 adapter and numerical audit exports |
| #124 + #132 | `README.md` | Replace alpha-candidate wording with stable release status while retaining the Apache/data licensing boundary |
| #124 + #133 | `pyproject.toml`, `.github/workflows/package.yml` | Preserve stable packaging metadata while removing retired GOOD-PCBA CLI checks |
| #124/#125/#126/#127/#128/#129/#130/#131/#132/#133/#134 | `.github/workflows/ogb-molhiv.yml` | Keep OGB data-smoke hard-disabled; re-enable only after source-rights review and S1 preregistration |

No PR in the matrix is approved for merge merely because its CI is green. Recompute conflicts after each integration commit.


## 3. Release gate matrix

| Gate | Requirement | Current status | Evidence / blocker |
|---|---|---|---|
| G1 Correctness | No known critical/high correctness defect | NOT VERIFIED | #130 review and full combined suite pending |
| G2 API | Stable API, exact version alignment, migration tests | BLOCKED | Main remains 1.0.0; alpha PR is not acceptable |
| G3 Integration | Five module contracts and persistence tests | BLOCKED | #125/#129 not merged or independently reviewed |
| G4 Numerical | Exact FLIS correct; approximation claims bounded | BLOCKED | #130 pending review; F-13 incomplete |
| G5 Compatibility | Supported Python and optional dependencies | PARTIAL | PR heads have compatibility CI; exact stable candidate absent |
| G6 Cross-language | Shared finite-set fixtures pass | PARTIAL | #127 kernel fixtures pass; no full module parity |
| G7 Security | Dependency/workflow audit and accepted residual risks | PARTIAL | PR #128 branch is now non-publishing and exact-head CI passed, but main still has the old tag-triggered publisher until the PR is integrated; repository/environment protections unverified |
| G8 Reproducibility | Exact-commit reproducible validation | BLOCKED | No final stable commit |
| G9 Documentation | Accurate docs and migration guide | BLOCKED | Stable 2.0.0 documentation not prepared |
| G10 Artifacts | Exact stable wheel/sdist, clean install, hashes | BLOCKED | Existing artifact evidence is for 2.0.0a1, not stable 2.0.0 |
| G11 Independent review | Reviewer other than integrator | BLOCKED | No submitted reviews on current specialist PRs |
| G12 Authorization | Explicit user approval | BLOCKED | Not granted |

## 4. Scientific evidence boundary

- S1: ACTIVE / NOT PASSED. GOOD-PCBA attempt 1 was not demonstrated on development data; do not reuse consumed confirmatory identities.
- S2-S6: NOT PASSED. PR #126 adds protocols and a tracker, not experiment results.
- ToxCast development pilot: inconclusive; do not access confirmatory labels until a frozen, adequately powered and independently reviewed protocol.
- FLIS approximation: certificates remain conditional on caller-supplied derivative bounds; F-13 outward rounding and derivative-estimation error remain incomplete.
- Rust/TypeScript: finite-set FLIS kernels only; no claim of full five-module ports or architectural parity.
- Synthetic findings: preserve negative results; no superiority or real-world transfer claim.

## 5. Dataset, license and distribution boundary

GOOD-PCBA is retired from active RID research and release validation. Do not run new experiments or redistribute, package, or publish its archive/extracted/derived data. Source-specific terms were not cleared; historical copies/artifacts must remain quarantined pending deletion/retention handling. PR #133 removes its active CI workflows and package CLI entry points but is not merged.

## 6. Release identity and publication controls

- Main currently reports package version `1.0.0` in `pyproject.toml`, `rid.__version__`, and `CITATION.cff`.
- PR #124's candidate version is `2.0.0a1`, which is prohibited for this mission.
- Target version is exactly `2.0.0`.
- Existing tags/releases `v1.0.0` and `research-v2.1.0` must not be moved or overwritten.
- Main's tag-triggered release workflow can still publish to PyPI because PR #128 has not been merged. Its updated branch removes the auto-publisher and provides validation-only behavior; no publishing job is re-enabled until protected environment settings are independently verified.
- Repository rulesets list was empty; branch protection read was forbidden (403). Both branch and tag protection remain unverified.
- Never push a `v2.0.0` tag or trigger publication before all gates and explicit authorization.

## 7. Integration order

1. #128 release workflow safety (branch hardened; main still needs integration).
2. #133 GOOD-PCBA retirement and #134 OGB automatic-experiment gate.
3. #130 FLIS numerical correctness (F-13 still open).
4. #129 LKR atomicity and #125 five-module transaction integration.
5. #127 language-neutral FLIS contract.
6. #126 evidence protocols and #132 licensing boundary; S1–S6 remain NOT PASSED.
7. Build a new stable package candidate at `2.0.0`, replacing rather than publishing the alpha path.
8. Run all gates against one exact commit and obtain independent review.
9. Obtain explicit user authorization before stable publication.

Update this matrix after each exact-head change, review, merge, validation run, or blocker transition.

 
## 8. Principal integration review log

- PR #131 — release-control documentation and manual-only OGB workflow PR; latest inspected head `7df72fbe5d2c4fe9152627b13a9b165ce9642cf2028992d79a423b324cb7f11a`; exact-head CI pending. Not merged.
- PR #128 — amended to validation-only; removed automatic tag-triggered publishing. Prior exact-head 7/7 CI passed; latest rights-gate head has 6 pending checks. No publisher is re-enabled; environment/repository protection settings remain unverified.
- PR #130 — added derivative-estimation uncertainty propagation, outward interval widening, and Hessian-error symmetry audit. Latest exact-head checks pending after OGB rights gate propagation. F-13 remains open.
- PR #129 — added defensive snapshots, evaluation/patch/initial-state validation, and strict version argument checks; latest exact-head checks pending after OGB rights gate propagation.
- PR #127 — aligned Python v2 error codes and added Rust/TypeScript Shapley overflow rejection; prior exact-head CI 7/7 passed; latest checks pending after OGB rights gate propagation.
- PR #133 — added GOOD-PCBA workflow/CLI retirement; exact-head 5/5 CI passed. Not merged.
- PR #132 — corrected PEP 639 classifier issue; prior exact-head CI 6/6 passed; latest checks pending after OGB rights gate propagation.
- PR #127 — review comment #7550597782 identifies overflow error-category mismatch in the Python adapter. Change requested; not merged.

No independent review has been recorded. PR #131 latest head `db842ddbcc4a0ef9439ff2e1734d059bb70ed5de17152fcdcef7212e4c8b63af` has five checks pending. PR #132 head `6d469a2` has 6/6 CI success. PR #133 has 5/5 CI success. PR #134 hard-disables OGB data smoke pending rights and S1 preregistration; prior PR CI passed validation and skipped the data-smoke job. Main remains `2db2a9bb1e6d8be157bf7755321cd3497c47bbe850d0e6dc4662e9cca36c551e`; no PRs have been merged. Re-fetch PR heads, comments and checks before continuing.


## 2026-12-09 — Live exact-head refresh after principal long run

The earlier matrix tables are historical snapshots. The following is the current inspected state for this run and supersedes their older SHA/CI rows where they differ.

| PR | Current inspected head | Workflow state | Integration state |
|---|---|---|---|
| #124 | `2d92eb2f2f11d2b7c56ab1a93d57a5ae24a5fb3b18f9c030fafa5b4f729e4fd1` | 7/7 completed success | Open; alpha only |
| #125 | `a2538004d401991134ae49bfab7d6f9e60536cd811d51737d9821678d4745e13` | 6/6 completed success | Open; integrated transaction work still needs combined review |
| #126 | `56a9a86c7f262ce8880a462de05b54db7d508763e013cfb5c8297c03b0116b70` | 6/6 completed success | Open; protocols only, S1–S6 NOT PASSED |
| #127 | `6eeca3a75d55e507c466604c7d6c3c6add8b2737576ab2f2763090359ff94b0e` | 7/7 completed success | Open; finite-set FLIS kernels only |
| #128 | `1a43b7d38b9276944dee04ba9555c72dca12f9472fbc35a41c2fb5e296ec2ff8` | No fresh exact-head run observed after regex fix | Open; GitHub reports mergeable=false; main still exposed |
| #129 | `24aa4fd244ba2abe568c99945150a020bef92cd9430d193440aafea0628c5a70` | 6/6 completed success | Open; combined review still required |
| #130 | `2f9e1a5882733193bdc783fa620a6c2a1de20908e3aea6785e3940c07457e6ea` | 6/6 completed success | Open; F-13 remains unresolved |
| #131 | `1352fcc13fc3d7fae707cf9382631dff54e69ce631d14a8c303a9b3a840346ef` | 6/6 completed success | Open; control docs only |
| #132 | `c8846f899586064d138edfa8102cb13dccdcf8197cba4844079513fc458b98fe` | 6/6 completed success | Open; data-rights boundary, not clearance |
| #133 | `4ead5b9c65f95584343475879dc2fa76db27eb146f8baeef94cc304884fe32aa` | 5/5 completed success | Open; GOOD-PCBA workflow/CLI retirement not merged |
| #134 | `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` | No fresh exact-head run observed after hard-disable simplification | Open; workflow now has only core tests, no OGB data path |

For #124–#127 and #129–#133, the associated OGB workflow's core validation passed and its data-smoke job was skipped on the inspected run. PR #128's workflow fix and PR #134's final simplification require new exact-head CI. The previous CI successes do not establish dataset rights, scientific acceptance, independent review, or stable release readiness.

The #128 release-validation workflow's CFF parser regex was corrected in its latest commit. Its package-version check intentionally still blocks until an exact stable 2.0.0 candidate exists: main metadata is 1.0.0 and #124 is 2.0.0a1. No stable candidate is present.

**Current decision remains NOT READY.** No PR merged, no stable tag created, no GitHub Release or PyPI publication. Main's old tag-triggered publisher remains active until an approved integration of the safety change. S1–S6 remain NOT PASSED; F-13 remains open; GOOD-PCBA and OGB data are not cleared for use.


## 2026-12-09 — Superseding workflow check update

- PR #128 latest head is now `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d`. It includes the CFF regex correction and removes the OGB manual/data-smoke job entirely. GitHub reports mergeable=true, but no check runs were yet associated with this newest commit at the last refresh.
- PR #134 latest head `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` removes the OGB dispatch and data-smoke path entirely. Its 10-check suite had 9 completed successes and 1 PyTorch backend check still in progress at the last refresh; no failure was recorded.
- The prior PR #134 check run on the preceding commit completed with core tests successful and the data-smoke job skipped. The current commit has no OGB data-smoke job at all.
- These are code/CI safety improvements only. They do not change the release decision: NOT READY, no merge, no tag, no publication. Main's old tag-triggered publisher remains until PR #128 is reviewed and integrated.


## Final live poll — 2026-12-09

- PR #134: exact head `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` now has **10/10 checks successful**, mergeable=true. Its workflow contains no OGB data job.
- PR #128: exact head `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d` has 1/11 checks successful and 10 pending at this poll, with no failures; mergeable=true. Do not treat as passed until all exact-head checks finish.


## 2026-12-09 — Parallel-run exact-head refresh

This section supersedes earlier status claims for the PRs listed below.

| PR | Exact head | Latest associated PR workflow runs | Current interpretation |
|---|---|---|---|
| #128 | `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d` | 7/7 completed successfully | Release workflows are validation-only/non-publishing. The branch also removes the OGB data path from `.github/workflows/ogb-molhiv.yml`; this overlaps with PR #134. |
| #131 | `60435efe39190afdf415effd28bb7129ad4c2469e8bb17ee27f6e778a9e8a152` | 6/6 completed successfully | Documentation/control PR only; its historical tables remain snapshots and this refresh supersedes old head/check counts for #128, #131, #133 and #134. |
| #133 | `4ead5b9c65f95584343475879dc2fa76db27eb146f8baeef94cc304884fe32aa` | 5/5 completed successfully | GOOD-PCBA workflows and package CLI entry points retired in this branch. This does not delete old local copies or historical Actions artifacts and does not establish source rights. |
| #134 | `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` | 7/7 completed successfully | OGB workflow has core tests only; no dispatch input, OGB data download, training, or data artifact upload. PR title/body corrected to match actual implementation. |

### Duplicate workflow path and safe integration order

PR #128 and PR #134 both contain the same final replacement of `.github/workflows/ogb-molhiv.yml`. This is a deliberate overlap discovered during the parallel-run refresh, not two distinct OGB implementations. Prefer integrating the dedicated OGB safety PR #134 before #128. After #134 is integrated, re-fetch #128's diff against the updated main and confirm the OGB workflow file is no longer a distinct change before considering #128. Do not merge either PR without explicit owner approval and independent review.

All four PRs remain open and draft. Green CI is not merge approval. No PR was merged, no tag was created or moved, and no release or PyPI publication occurred. The stable release decision remains NOT READY: S1–S6 are NOT PASSED, F-13 remains unresolved, no stable 2.0.0 candidate exists, and repository branch/tag protections remain unverified.


## 2026-12-09 — Principal remediation exact-head checkpoint

| PR | Exact head | Current check interpretation |
|---|---|---|
| #124 | `2d92eb2f2f11d2b7c56ab1a93d57a5ae24a5fb3b18f9c030fafa5b4f729e4fd1` | 7/7 completed success; alpha `2.0.0a1` only |
| #125 | `e273077df948c5d29ce5f38eba74fa6d7cb2f61cf7a56c12158d4d1c5e202c51` | Latest run set in progress; Python compatibility passed, OGB data access disabled |
| #126 | `56a9a86c7f262ce8880a462de05b54db7d508763e013cfb5c8297c03b0116b70` | 6/6 completed success; protocols only, S1–S6 NOT PASSED |
| #127 | `de4c3aefded405793b4fb424acd5a15515e9aa560f0b968402b88d27966d384d` | Python compatibility and multi-language core passed; remaining jobs in progress |
| #128 | `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d` | 7/7 completed success; validation-only release workflow |
| #129 | `24aa4fd244ba2abe568c99945150a020bef92cd9430d193440aafea0628c5a70` | 6/6 completed success; overlapping implementation retained for review |
| #130 | `947db5dfb182c1bcc838271e15917a159c16c0f4e2c0e9cc118e6c0f0c09026d` | Fresh exact-head checks in progress; previous failure was a faulty test fixture, corrected on this head |
| #131 | `288dc211f24f47792a4c273cb25e21a4cefcbe59ce2291abade8e98f5b08df80` | 6/6 completed success on inspected head; documentation only |
| #132 | `c8846f899586064d138edfa8102cb13dccdcf8197cba4844079513fc458b98fe` | 6/6 completed success; licensing boundary is not dataset clearance |
| #133 | `4ead5b9c65f95584343475879dc2fa76db27eb146f8baeef94cc304884fe32aa` | 5/5 completed success; GOOD-PCBA workflows/CLI retired in branch |
| #134 | `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` | 10/10 completed success; no OGB data path |

### Integration observations

- #125 now includes the atomic LKR transaction tests and uses the exact data-access-disabled OGB workflow from #134/#128.
- #127's current Python/Rust/TypeScript core job passed, but complete PR CI has not finished at this snapshot.
- #130's prior CI failures all came from the same invalid test fixture: a zero Taylor bound is correct when the third-derivative bound is zero, so a conservative claim of 42 must not be rejected. The fixture has been corrected to create a true underestimation.
- The PR branches remain unmerged. No stable 2.0.0 candidate exists; no independent review or authorization for publication is recorded.


## 2026-12-09 — Unified V2 integration branch status

PR #125 has been expanded into the principal unified integration candidate. Current head at this snapshot: `36879a154edb317b63737b1aa025af88f0f36085fa39075ed71ecaec7d277667` (60 changed files; draft; GitHub reports mergeable=true). It now includes the five-module implementation, LKR atomicity tests, FLIS v2 adapter/spec/schemas/fixtures, Rust and TypeScript finite-set kernels, Unicode conformance, FLIS numerical audit changes, licensing policy, GOOD-PCBA retirement, OGB data-access removal, and non-publishing release workflow.

| Specialist PR | Exact inspected head | Latest status | Integration disposition |
|---|---|---|---|
| #127 | `de4c3aefded405793b4fb424acd5a15515e9aa560f0b968402b88d27966d384d` | 7/7 successful | Carried into #125; finite-set FLIS only |
| #130 | `947db5dfb182c1bcc838271e15917a159c16c0f4e2c0e9cc118e6c0f0c09026d` | 6/6 successful | Carried into #125; F-13 remains open |
| #129 | `24aa4fd244ba2abe568c99945150a020bef92cd9430d193440aafea0628c5a70` | 6/6 successful | LKR concurrency and SQLite tests carried into #125 |
| #128 | `6d0ba1885f081492f7a44b59e89f8db59316180df8b5f6ae937837b10a4b4f1d` | 7/7 successful | Non-publishing release workflow carried into #125 |
| #132 | `c8846f899586064d138edfa8102cb13dccdcf8197cba4844079513fc458b98fe` | 6/6 successful | Apache/data boundary policy carried into #125 |
| #133 | `4ead5b9c65f95584343475879dc2fa76db27eb146f8baeef94cc304884fe32aa` | 5/5 successful | GOOD-PCBA workflows and CLI retirement carried into #125 |
| #134 | `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1` | 10/10 successful | OGB data workflow removal carried into #125 |

The #125 combined head has not yet completed CI. The latest push conformance workflow is queued; the latest PR workflow set was queued/in progress, with the OGB data-access-disabled validation job passing. The final public-API test commit was added after that check set, so only a fresh exact-head run can establish integrated status.

The V2 candidate removes the OGB optional extra and `rid-ogb-molhiv` entry point, removes GOOD-PCBA workflow/entry points, and contains no dataset download/training/upload workflow. No dataset-rights clearance is claimed. Main remains 1.0.0 with its old tag-triggered publisher until an authorized merge of the safety change. No independent review, stable 2.0.0 candidate, merge, tag, GitHub Release, or PyPI publication exists. S1–S6 remain NOT PASSED; F-13 remains open.


## 2026-12-09 — Unified PR #125 CI progress

Exact integration head: `36879a154edb317b63737b1aa025af88f0f36085fa39075ed71ecaec7d277667`.

Completed successfully on this exact head:
- RID Package Build.
- RID Benchmark and Tests, including the PyTorch backend.
- RID Optional GCN-GAT Lab.
- RID OGB MolHIV validation (core-only; no data access).
- Python FLIS reference fixtures.
- Rust FLIS core.
- TypeScript FLIS SDK.
- Push-triggered RID Five-Module Integration Audit conformance job.

Still running: the same-runner Python/Rust/TypeScript timing comparison. Do not call the combined PR fully green until this job completes. PR #125 remains draft/unmerged and has no independent review.
 

## 2026-12-09 — Final combined candidate head and CI queue

PR #125 latest exact head is `b47257bba746a8aa041dd32b91a15961534847e187402fcc34b7547bfb38eac1` (draft, open, GitHub reports mergeable=true). This head adds regression checks that prevent the V2 package from reintroducing OGB/GOOD-PCBA extras or console entry points and prevent tag-triggered publishing from returning.

- OGB data-access-disabled validation: passed.
- Python FLIS reference fixtures: passed.
- Remaining exact-head workflows (Python compatibility, benchmark/PyTorch, package build, optional GCN/GAT, Rust/TypeScript FLIS and timing): in progress/queued at the last poll; no failure recorded.
- Push-triggered five-module integration conformance passed on the preceding code-equivalent head; the latest commit is documentation/test-only and has its own push audit queued.
- The full prior code-equivalent head `36879a154edb317b63737b1aa025af88f0f36085fa39075ed71ecaec7d277667` passed package, benchmark/core, optional GCN/GAT, OGB-disabled validation, Rust, TypeScript, Python fixtures, same-runner timing, and push conformance. Its Python 3.10–3.13 matrix also passed. The newer head still needs its own exact-head CI completion.

No independent review is recorded. Main remains at 1.0.0 with the tag-triggered publisher; the V2 integration remains unmerged and unreleased. S1–S6 NOT PASSED; F-13 open; no dataset rights clearance.


## 2026-12-09 — Exact-head combined CI complete

PR #125 exact head `b47257bba746a8aa041dd32b91a15961534847e187402fcc34b7547bfb38eac1` now has all six pull-request workflow runs completed successfully:

- [x] RID Package Build — source and wheel built; metadata checked; wheel installed in isolated environment; wheel installed with GNN extras in a clean CPU environment.
- [x] RID Benchmark and Tests — automated tests, synthetic benchmark, few-shot structural transfer simulation, and exact-vs-approximate FLIS scaling audit completed; PyTorch backend install and tests passed.
- [x] RID Python compatibility — Python 3.10, 3.11, 3.12, 3.13 all passed.
- [x] RID Optional GCN-GAT Lab — optional dependency install, tests, and synthetic lab passed.
- [x] RID OGB MolHIV validation (data access disabled) — core-only validation passed; no OGB dataset access.
- [x] RID multi-language core — Python fixtures, Rust core, TypeScript SDK, same-runner timing comparison all passed.

GitHub reports PR #125 open, draft, unmerged, and mergeable=true. No reviews are recorded. These are engineering/CI results only; they do not establish dataset rights, scientific superiority, S1–S6 success, or closure of F-13. The integration is not approved for stable release.
