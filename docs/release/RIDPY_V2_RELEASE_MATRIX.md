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
| #130 | FLIS numerical correctness | `fix/flis-local-certificate-audit` | `c4aa38d46fc477595536be76b4065da35a96fca6c1a438a95360bdab58c319ee` | 10 | 6/6 success | None recorded | Review exact/approx behavior; F-13 incomplete |
| #129 | LKR atomic commits | `fix/atomic-retention-commits` | `b66626f4736a0f904801eeef0bf7fe4ac83fe085a7ce34127eef14315c20dd02` | 5 | 6/6 success | None recorded | Review with #125 overlapping store/engine changes |
| #127 | Cross-language FLIS | `task-7/multilanguage-conformance` | `419f7949d14de2cd1fff8d6910d2cd2e9664292064931c8aada45e8a11767176` | 26 | 7/7 success | None recorded | Review fixtures, schema and Python API overlap |
| #125 | Five-module integration | `audit/rid-five-module-integration-2026-12-09` | `3d64c967b008d1ea9ed16c06f15c893277f90c29225cb66211c29dfb30dcc753` | 13 | 6/6 success | None recorded | Review LKR, API and integration contract changes |
| #126 | Scientific evidence protocols | `research/s2-s6-scientific-validation-2026-12-09` | `65e4e0afac758842e11ddae90ffb9dda5e822eff9eabe048bec63e486a8106a3` | 7 | 6/6 success | None recorded | Review protocol integrity; S2-S6 remain NOT PASSED |
| #124 | Package candidate | `release/ridpy-2.0.0a1` | `4d7cd002fedaaf3a94bded6ec5f66bf71d611da3c218c3fccda9168c9310592c` | 12 | 7/7 success | None recorded | Reject as-is for stable target; replace alpha with stable 2.0.0 after integration |
| #67 | Dataset licensing/provenance | `docs/goodpcba-license-audit` | `ff8d953c5ac3ec070f1abf792b171ce074b35bf6852e868bc6512b3b7817df0f` | 2 | Not counted as release CI | None recorded | Relevant external blocker; source terms unresolved |

### Workflow runs by exact head

- #124: 48275328514, 48275328507, 48275328432, 48275328538, 48275328592, 48275328549, 48275328646.
- #125: 48273050740, 48273050632, 48273050582, 48273050600, 48273050683, 48273050583.
- #126: 48293375709, 48293375537, 48293375487, 48293375465, 48293375460, 48293375503.
- #127: 48273609176, 48273609250, 48273609186, 48273609226, 48273609202, 48273609215, 48273609381.
- #128: 48290777543, 48290777506, 48290777601, 48290777488, 48290777664, 48290777499, 48290777612.
- #129: 48291356881, 48291357077, 48291356905, 48291356834, 48291356895, 48291356811.
- #130: 48293341617, 48293341478, 48293341508, 48293341563, 48293341479, 48293341527.

## 2. Confirmed file conflicts

| PRs | Shared paths | Required resolution |
|---|---|---|
| #125 + #127 | `src/rid/api.py` | Integrate one canonical export/API contract |
| #125 + #129 | `src/rid/engine.py`, `src/rid/lkr/sqlite_store.py`, `src/rid/lkr/store.py` | Review transaction semantics and shared tests together |
| #125 + #130 | `src/rid/api.py` | Reconcile API exports and audit result schema |
| #127 + #130 | `src/rid/api.py`, `src/rid/core/__init__.py` | Reconcile FLIS v2 adapter and numerical audit exports |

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
| G7 Security | Dependency/workflow audit and accepted residual risks | PARTIAL | PR #128 and #124 evidence need independent audit; repo protections unverified |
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

GOOD-PCBA's exact source-specific assay terms remain unresolved (128 sources reported in the licensing audit). Do not include the archive, extracted data or derived tensors in source/wheel/sdist or release bundles until redistribution rights and attribution are independently cleared.

## 6. Release identity and publication controls

- Main currently reports package version `1.0.0` in `pyproject.toml`, `rid.__version__`, and `CITATION.cff`.
- PR #124's candidate version is `2.0.0a1`, which is prohibited for this mission.
- Target version is exactly `2.0.0`.
- Existing tags/releases `v1.0.0` and `research-v2.1.0` must not be moved or overwritten.
- Main's tag-triggered release workflow can publish to PyPI. PR #128's ancestry check does not by itself implement explicit owner authorization.
- Repository rulesets list was empty; branch protection read was forbidden (403). Both branch and tag protection remain unverified.
- Never push a `v2.0.0` tag or trigger publication before all gates and explicit authorization.

## 7. Integration order

1. #128 release workflow safety.
2. #130 FLIS numerical correctness.
3. #129 LKR atomicity.
4. #127 language-neutral FLIS contract.
5. #125 five-module integration.
6. #126 evidence and documentation reconciliation; incorporate #67 licensing status.
7. Build a new stable package candidate at `2.0.0`, replacing rather than publishing the alpha path.
8. Run all gates against one exact commit and obtain independent review.
9. Obtain explicit user authorization before stable publication.

Update this matrix after each exact-head change, review, merge, validation run, or blocker transition.

 
## 8. Principal integration review log

- PR #131 — documentation-only control PR created on `integration/ridpy-v2-release-control`; exact head at creation `b43e9329459a0d4409b9ac6a3e2dab3fe07f3047afa6efa7cbdd946f5560fc7f`. Four associated workflows were in progress at last inspection. Not merged.
- PR #128 — review comment #7550590819 identifies that the tag-triggered package workflow still automatically publishes; ancestry guard alone does not meet explicit authorization. Change requested; not merged.
- PR #127 — review comment #7550597782 identifies overflow error-category mismatch in the Python adapter. Change requested; not merged.

No independent review has been recorded. Re-fetch PR heads, comments and checks before continuing.
