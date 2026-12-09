# RIDPy V2 Initial Repository Audit

**Audit date:** 2026-12-09  
**Repository:** `abeezfaulad/Recursive-Intelligence-Development`  
**Default branch:** `main`  
**Audited main commit:** `2db2a9bb1e6d8be157bf7755321cd3497c47bbe850d0e6dc4662e9cca36c551e`  
**Target:** stable `ridpy==2.0.0`  
**Publication:** not authorized; no alpha, beta, or RC publication is permitted.

## 1. Repository state

- Repository is public; connected GitHub account reports admin, maintain, push, pull and triage permissions.
- Default branch is `main`.
- Main commit message: merge PR #93, “Prepare RID research v2.1 experimental release candidate”.
- Five workflow runs associated with the exact main commit completed successfully: Python compatibility, multi-language core, benchmark/tests, package build, and GOOD-PCBA adapter tests.
- Main package metadata remains `1.0.0` in `pyproject.toml`, `src/rid/__init__.py`, and `CITATION.cff`.
- Existing GitHub releases include stable package `v1.0.0` and experimental research bundle `research-v2.1.0`. The latter is not the Python package version.
- No `v2.0.0` tag/release was found in the inspected tag references/releases.
- No repository rulesets were returned. Branch-protection read returned HTTP 403 (resource not accessible); protection is therefore **unverified**, not confirmed absent.

## 2. Active pull requests

All PRs listed below were open and draft at audit time, based on `main` at the audited main SHA. Exact latest head commits and associated completed PR workflow runs are recorded in `RIDPY_V2_RELEASE_MATRIX.md`.

| PR | Scope | Head branch | Latest head | CI evidence | Initial disposition |
|---|---|---|---|---|---|
| #67 | GOOD-PCBA licensing/provenance audit | `docs/goodpcba-license-audit` | `ff8d953c5ac3ec070f1abf792b171ce074b35bf6852e868bc6512b3b7817df0f` | No review recorded; workflow evidence not used for approval | Relevant legal/provenance blocker; review before relying on it |
| #124 | RIDPy 2.0.0a1 package candidate | `release/ridpy-2.0.0a1` | `4d7cd002fedaaf3a94bded6ec5f66bf71d611da3c218c3fccda9168c9310592c` | 7/7 completed runs successful | Do not merge as-is: alpha version contradicts target |
| #125 | Five-module integration contracts | `audit/rid-five-module-integration-2026-12-09` | `3d64c967b008d1ea9ed16c06f15c893277f90c29225cb66211c29dfb30dcc753` | 6/6 successful | Review API and LKR overlaps |
| #126 | S2-S6 protocols/evidence tracker | `research/s2-s6-scientific-validation-2026-12-09` | `65e4e0afac758842e11ddae90ffb9dda5e822eff9eabe048bec63e486a8106a3` | 6/6 successful | Documentation/protocol work; no new experiment |
| #127 | FLIS cross-language contract | `task-7/multilanguage-conformance` | `419f7949d14de2cd1fff8d6910d2cd2e9664292064931c8aada45e8a11767176` | 7/7 successful | Kernel fixture parity only; review API overlap |
| #128 | Release workflow safety | `fix/rid-v2-release-evidence-immutability` | `2cbe0042fe4c73855eeb54ec5e6948de3f2b53d01439b0ff076d77200758677b` | 7/7 successful | Priority review; ancestry guard is not owner authorization |
| #129 | LKR atomic persistence | `fix/atomic-retention-commits` | `b66626f4736a0f904801eeef0bf7fe4ac83fe085a7ce34127eef14315c20dd02` | 6/6 successful | Review concurrent transaction and API interactions |
| #130 | FLIS numerical correctness | `fix/flis-local-certificate-audit` | `c4aa38d46fc477595536be76b4065da35a96fca6c1a438a95360bdab58c319ee` | 6/6 successful | Review math and public result contract; F-13 remains open |

No submitted independent review was recorded on PRs #67 or #124-#130 at audit time. CI success is not a review or merge approval.

## 3. Confirmed overlap

- #125 and #127 both modify `src/rid/api.py`.
- #125 and #129 both modify `src/rid/engine.py`, `src/rid/lkr/store.py`, and `src/rid/lkr/sqlite_store.py`.
- #125 and #130 both modify `src/rid/api.py`.
- #127 and #130 both modify `src/rid/api.py` and `src/rid/core/__init__.py`.

These files require combined diff review and ordered integration. Do not merge the PRs concurrently.

## 4. Package and release workflow findings

- Main is still package version `1.0.0`; the alpha candidate is isolated on PR #124.
- PR #124 changes package version, import version, citation version, README, changelog, package workflow and OGB workflow. It is not an acceptable stable release candidate without rework to exact `2.0.0`.
- Main `.github/workflows/release.yml` triggers on `v*` tags and creates a GitHub release and publishes to PyPI using Trusted Publishing. A tag push is therefore a publication-sensitive action.
- PR #128 adds a tag-commit ancestry check against `main`, but this is not a substitute for explicit release-owner approval or protected environment configuration.
- PR #128 changes the research release workflow to validation-only and removes forced tag movement and stale artifact reuse.
- No v2.0.0 tag or package release was found. No publication action was taken.

## 5. Scientific and mathematical status

- S1 is active and not passed. GOOD-PCBA attempt 1 was recorded as not demonstrating the effect on development data; consumed confirmatory identities must not be reused.
- S2-S6 remain NOT PASSED. PR #126 is protocol/evidence documentation and explicitly reports no new scientific experiment.
- The ToxCast pilot is inconclusive; no confirmatory label access is authorized absent a frozen and independently reviewed protocol.
- Issue #109 remains open: approximation certificates need independent mathematical review and evidence of validity/informativeness. PR #130 explicitly does not complete outward-rounded interval arithmetic or derivative-estimation error.
- FLIS exact implementation remains the reference. Conditional Taylor certificates must not be represented as universal learned-model guarantees.
- Rust and TypeScript implement finite-set FLIS kernel prototypes, not complete five-module RID ports.
- Synthetic results and software CI do not establish real-world transfer, superiority, or autonomous learning.

## 6. Dataset provenance and security

- PR #67 records GOOD-PCBA as unresolved for redistribution: the linked dataset license document was not independently inspected and 128 assay source terms remain unresolved. Do not bundle/redistribute the archive, extracted data, or derived tensors until rights are cleared.
- Issue #6 still requires independent PCBA source-license and attribution review.
- PR #124 describes a PyTorch security follow-up and a constrained optional dependency window; inspect exact artifacts and advisories during package review. Its own body notes the PyG/PyTorch pairing is not an upstream-declared supported combination.
- Repository-level branch protection and tag protection are unverified due permission limitations; the rulesets endpoint returned an empty list.

## 7. Open issues affecting release or claims

- #123 — multi-dataset evidence programme; no superiority claim until independent preregistered evidence.
- #109 — useful, valid FLIS approximation certificates; independent mathematical review required.
- #97 — S1 future-task few-shot evidence; active and not passed.
- #6 — GOOD benchmark source terms, licensing and attribution review remains pending.

## 8. Initial release decision

**NOT READY.** Do not publish or tag `v2.0.0`.

Immediate sequence:
1. Review and integrate release workflow safety (#128) after independent review and exact-head CI.
2. Review FLIS numerical fixes (#130), then persistence atomicity (#129), preserving exact mathematics and rollback guarantees.
3. Integrate cross-language contract (#127), then five-module contracts (#125), resolving shared API/export files.
4. Reconcile scientific evidence and provenance (#126, #67) without changing NOT PASSED states or redistributing restricted data.
5. Build a new stable package candidate at exactly `2.0.0`; do not publish PR #124's alpha.
6. Complete full exact-commit validation, independent review, release gates, and explicit user authorization.

This audit is a snapshot of GitHub state at the audit date. Re-fetch PR heads and checks before any merge or release decision.
