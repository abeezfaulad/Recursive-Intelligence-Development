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
| #130 | FLIS numerical correctness | `fix/flis-local-certificate-audit` | `0037925ff5dc26c1abd03f0fa9602838df4394b1b3de231a139e35b40d0d26be` | 11 | 6/6 success | Principal review comment posted | Derivative-error propagation/outward widening added; F-13 remains open because caller-supplied third-derivative bounds and formal interval proof are unresolved |
| #129 | LKR atomic commits | `fix/atomic-retention-commits` | `9c3e812d3484b874a0da05c810e649b10dd2fd8b3f966a641d869d240a43dd36` | 7 | 3/6 success; 3 pending | Principal review comment posted | Added defensive snapshots, CandidateEvaluation/patch and initial-state validation, strict version validation; OGB smoke gated to manual dispatch |
| #127 | Cross-language FLIS | `task-7/multilanguage-conformance` | `18d82979f0372726c30b4b591072c23b97c1db2ba6254e29c4df40795243527e` | 26 | 2/7 success; 5 pending | Principal review comment posted | Python error mapping corrected after first CI exposed two missed branches; rerun pending. Rust/TS Shapley overflow checks included; full five-module ports remain out of scope |
| #125 | Five-module integration | `audit/rid-five-module-integration-2026-12-09` | `0e2955a7c21b8e2447622a4420846ea6d6287927486143150e8f8d26b2ad527d` | 16 | 4/6 success; 2 pending | Principal integration comment posted | Integrated PR #129 transaction semantics; stale-evaluation tests cover memory and SQLite; OGB smoke gated to manual dispatch. Await 2 remaining checks |
| #126 | Scientific evidence protocols | `research/s2-s6-scientific-validation-2026-12-09` | `c25bde0bb44216ecf9d2dfae279fbb2c808a6ee872421a5c49eda1eccb386f10` | 8 | 3/6 success; 3 pending | Principal status comment posted | Tracker records GOOD-PCBA retirement and manual-only OGB smoke; S1–S6 remain NOT PASSED |
| #131 | Release-control documentation | `integration/ridpy-v2-release-control` | `5d4098d9b2817a06b5a63be728b10049985d49e118ab0faaddad55e16255871f` | 5 | 2/6 success; 4 pending | None recorded | Updated matrix/blockers/log and manual-only OGB workflow; draft control PR |
| #124 | Package candidate | `release/ridpy-2.0.0a1` | `4d7cd002fedaaf3a94bded6ec5f66bf71d611da3c218c3fccda9168c9310592c` | 12 | 7/7 success | None recorded | Alpha candidate only; do not merge/publish. Create a new stable 2.0.0 candidate after integration |
| #132 | Software/data licensing boundary | `docs/apache-license-and-dataset-boundary` | `6d469a223b5f6da6622c414d140069f6296ec9f0aea0992b5bdbbaf9b5eb66dd` | 4 | 6/6 success | Principal review comment posted | Clarifies Apache-2.0 software vs data terms; obsolete license classifier removed for PEP 639 compatibility |
| #133 | GOOD-PCBA operational retirement | `chore/retire-goodpcba-ci-and-cli` | `12d5103c61bea667037b7fd686cbf499a24a9ae12353157a4d0216a865c669dd` | 5 | 5/5 success | None recorded | Deletes active GOOD-PCBA workflows and package CLI entry points; draft, not merged |
| #134 | S1 experiment workflow safety | `research/gate-automatic-ogb-data-smoke` | `491a4f243a8d208290f0f928fd825ce68ccff50afe7660643f60c3924528379b` | 1 | 6/6 success | Principal comment posted | PR runs core tests only; OGB data smoke requires explicit manual dispatch and successful validation; data-smoke job skipped on PR |
| #67 | Dataset licensing/provenance | `docs/goodpcba-license-audit` | `ff8d953c5ac3ec070f1abf792b171ce074b35bf6852e868bc6512b3b7817df0f` | 2 | Not counted as release CI | None recorded | Historical source-term audit; no permission obtained or claimed. Dataset retired from active pipeline |

### Current exact-head CI status

- #124: 7/7 successful (alpha candidate; not suitable for stable release).
- #125: 4/6 successful, 2 pending on current head; package build and OGB manual-only validation passed.
- #126: 3/6 successful, 3 pending on the current docs/workflow-gate head.
- #127: 7/7 successful after correcting two error-code assertions and adding Rust/TypeScript Shapley overflow checks.
- #128: 7/7 successful; validation-only, non-publishing branch.
- #129: 6/6 successful.
- #130: 6/6 successful.
- #129: 3/6 successful, 3 pending on current input-validation head.
- #131: 6/6 successful at head `9f2cc2769dba90d4c82a7c3292f21fb02cf92b995dac3b7f71f2503a82d63855`.
- #134: 6/6 successful; PR validation passed and data-smoke was skipped.
- #132: 6/6 successful after PEP 639 fix.
- #133: 5/5 successful; GOOD-PCBA workflow/CLI retirement remains unmerged.


## 2. Confirmed file conflicts

| PRs | Shared paths | Required resolution |
|---|---|---|
| #125 + #127 | `src/rid/api.py` | Integrate one canonical export/API contract |
| #125 + #129 | `src/rid/engine.py`, `src/rid/lkr/sqlite_store.py`, `src/rid/lkr/store.py` | #125 now incorporates the transaction contract; verify identical behavior and combined concurrency/rollback tests |
| #125 + #130 | `src/rid/api.py` | Reconcile API exports and audit result schema |
| #127 + #130 | `src/rid/api.py`, `src/rid/core/__init__.py` | Reconcile FLIS v2 adapter and numerical audit exports |
| #124 + #132 | `README.md` | Replace alpha-candidate wording with stable release status while retaining the Apache/data licensing boundary |
| #124 + #133 | `pyproject.toml`, `.github/workflows/package.yml` | Preserve stable packaging metadata while removing retired GOOD-PCBA CLI checks |
| #124/#125/#126/#129/#131/#134 | `.github/workflows/ogb-molhiv.yml` | Keep the manual-only OGB data-smoke gate; no automatic real-data training on PRs |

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

- PR #131 — documentation-only control PR created on `integration/ridpy-v2-release-control`; exact head at creation `b43e9329459a0d4409b9ac6a3e2dab3fe07f3047afa6efa7cbdd946f5560fc7f`. Four associated workflows were in progress at last inspection. Not merged.
- PR #128 — amended to validation-only; removed automatic tag-triggered publishing. Exact-head 7/7 CI passed. No publisher is re-enabled; environment/repository protection settings remain unverified.
- PR #130 — added derivative-estimation uncertainty propagation and outward interval widening. First CI exposed an exact-float assertion; fixed and rerun pending. F-13 remains open.
- PR #129 — added defensive in-memory commit snapshots and strict version argument validation; exact-head 6/6 CI passed.
- PR #127 — aligned Python v2 error codes and added Rust/TypeScript Shapley overflow rejection; exact-head CI pending.
- PR #133 — added GOOD-PCBA workflow/CLI retirement; exact-head 5/5 CI passed. Not merged.
- PR #132 — corrected PEP 639 classifier issue; new CI pending.
- PR #127 — review comment #7550597782 identifies overflow error-category mismatch in the Python adapter. Change requested; not merged.

No independent review has been recorded. PR #131 head `9f2cc2769dba90d4c82a7c3292f21fb02cf92b995dac3b7f71f2503a82d63855` has 6/6 CI success. PR #132 prior CI failed because the obsolete Apache license classifier is rejected by modern setuptools; commit `6d469a2` removes it and needs a new CI result. PR #133 has 5/5 CI success. PR #134 gates the OGB real-data smoke behind explicit manual dispatch; exact-head CI 6/6 passed, with data-smoke skipped on PR. Main remains `2db2a9bb1e6d8be157bf7755321cd3497c47bbe850d0e6dc4662e9cca36c551e`; no PRs have been merged. Re-fetch PR heads, comments and checks before continuing.
