# RIDPy V2 Blocker Register

**Snapshot:** 2026-12-09  
**Release status:** NOT READY  
**Publication:** prohibited until all gates pass and explicit user authorization is received.

| ID | Severity | Blocker | Evidence | Exit condition |
|---|---|---|---|---|
| B-01 | Release-critical | No stable 2.0.0 integrated commit; main remains 1.0.0 and #124 is alpha | Main metadata and PR #124 | Build a new exact 2.0.0 candidate after integration |
| B-02 | Release-critical | No independent PR review | GitHub review submissions empty for #67 and #124-#130 | Independent reviewer reviews exact final diffs |
| B-03 | Release-critical | Main's tag-triggered release workflow can still publish automatically because PR #128 is not merged | Main `.github/workflows/release.yml`; PR #128 updated branch now validation-only and exact-head 7/7 CI passed | Integrate reviewed validation-only workflow; only add a publisher after a protected release environment with required reviewers is independently verified |
| B-04 | High | Branch/tag protection settings unverified | Rulesets list empty; branch protection endpoint 403 | Obtain admin-visible evidence and configure protections |
| B-05 | High | LKR and five-module PRs overlap in engine/store files | #125 branch now incorporates #129 atomic transaction contract and adds stale-evaluation tests for memory and SQLite; latest CI pending | Review combined diff and require full exact-head CI pass |
| B-06 | High | FLIS API changes overlap | #125/#127/#130 shared `src/rid/api.py`; #127/#130 share `core/__init__.py` | Resolve one canonical public API and test compatibility |
| B-07 | High | F-13 numerical certification incomplete | PR #130 body; issue #109 | Implement/explicitly scope outward rounding, derivative error and validity domain; independent math review |
| B-08 | High | Five-module integration not yet reviewed as a whole | PR #125 draft | Combined integration and persistence validation on exact commit |
| B-09 | High | Full cross-language parity not implemented | PR #127 scope | Keep claim limited to finite-set FLIS kernel; full ports not a software-release prerequisite unless API advertises them |
| B-10 | High | GOOD-PCBA is retired; historical source-specific terms remain uncleared | Issue #6 closed as not planned; PR #133 deletes active workflows and CLI entry points (5/5 CI, not merged) | Keep copies/artifacts quarantined; complete retention/deletion handling; do not reuse historical results |
| B-11 | High | S1 scientific evidence not passed | Issue #97 | Preserve NOT PASSED; no superiority claims |
| B-12 | Medium | S2-S6 are protocols, not passed experiments | PR #126 | Keep all status labels NOT PASSED; do not represent protocols as results |
| B-13 | Medium | ToxCast confirmatory protocol/power and label-access restrictions | Issue #123 and release-readiness report | Freeze independent-unit choice, power, exclusions, estimand and protocol before label access |
| B-14 | Medium | PyTorch/PyG compatibility is constrained and requires independent scrutiny | PR #124 body and package workflow | Verify exact supported matrix and clean install from stable wheel |
| B-15 | Release-critical | Stable artifacts and hashes do not exist for exact 2.0.0 commit | Existing artifacts refer to alpha head | Rebuild wheel/sdist from clean checkout and record hashes |

## Immediate stop conditions

- Any attempt to publish `2.0.0a*`, `2.0.0b*`, or `2.0.0rc*`.
- Any tag movement, deletion, overwrite, or force-push of shared branches.
- Any release action before user authorization.
- Any dataset redistribution before source terms are cleared.
- Any weakening of tests or unsupported scientific claim.
- Any merge without exact-head diff review and required independent review.

A blocker is closed only when its exit condition is evidenced in the repository or an independently verifiable administrative record. Code addition alone does not close a blocker.

 
## Additional blocker from principal code review

| ID | Severity | Blocker | Evidence | Exit condition |
|---|---|---|---|---|
| B-16 | High | Python FLIS v2 error-category mismatch was patched; cross-language exact-head CI pending | PR #127 commit `eb301b0` maps arithmetic-stage overflow to `NONFINITE_RESULT`; added normative-category tests. Rust/TS Shapley-overflow checks added in subsequent commits | Require exact-head CI pass and review full Rust/TS numeric edge cases |


## Current execution update — 2026-12-09

| ID | Severity | Current disposition | Evidence / next step |
|---|---|---|---|
| B-03 | Release-critical | **Partially mitigated on PR #128 branch; main remains exposed** | Updated branch is validation-only and 7/7 CI passed. Do not merge until exact diff review; repository/environment protections still require administrator verification. |
| B-07 | High | **Partially mitigated; still open** | PR #130 now propagates caller-supplied gradient/Hessian estimation-error bounds and widens interval endpoints/bounds. Exact-head CI rerun pending after a float-equality test correction. Caller-supplied third-derivative bounds remain unverified; no unconditional certificate claim. |
| B-10 | High | **Operationally retired; retention handling open** | Issue #6 closed as not planned. PR #133 removes three GOOD-PCBA workflows and package CLI entry points; 5/5 CI passed, not merged. Quarantine and delete/retain existing copies/artifacts under an approved data-retention process. |
| B-16 | High | **Code change committed; CI pending** | PR #127 Python adapter error codes aligned to spec; Rust and TypeScript now reject non-finite Shapley accumulation. Exact-head workflows queued/in progress. |
| B-17 | High | **Integration dependency** | PR #125 currently reads state before applying patches; must be reconciled with PR #129 `apply_transaction(expected_version=...)` so transforms and cumulative retention updates happen under the store lock/SQLite transaction. |


| B-18 | High | OGB MolHIV is not an approved replacement; upstream data rights are unverified and historical PRs auto-ran one-epoch smokes | OGB documentation describes MoleculeNet lineage but does not establish source-specific rights; ten small CI output artifacts are recorded in the PR #126 tracker | PR #134 now hard-disables the data-smoke job with `if: false`; it cannot run until an explicit reviewed code change follows source-rights review and S1 preregistration. Delete or allow expiry of historical artifacts under retention policy |


## 2026-12-09 — Principal long-run follow-up

- OGB data access has been removed entirely from the updated PR #134 workflow: no `workflow_dispatch`, no data-smoke job, no OGB download/training step, and no data artifact upload. Its latest commit is `41eb5860703d8074ee7b083e0a94afecf0c447babe4b817f7799585bf2a53bf1`. The preceding head's validation job passed and its data-smoke job was skipped; the new head has not yet produced a CI run.
- PR #128 stable release validation had a malformed raw-regex escape for parsing `CITATION.cff`; corrected on the branch at commit `1a43b7d38b9276944dee04ba9555c72dca12f9472fbc35a41c2fb5e296ec2ff8`. New exact-head CI has not yet run, and GitHub currently reports the PR as not mergeable. Main still remains exposed to the old tag-triggered publisher until an approved integration occurs.
- The release-validation workflow expects `2.0.0`, while the inspected main metadata remains `1.0.0`; the alpha branch is `2.0.0a1`. This is a deliberate release blocker, not a reason to change the version prematurely.
- Exact-head PR CI for #124–#127 and #129–#133 completed successfully on the inspected heads. Their OGB validation workflow's data-smoke job was skipped. PR #128's latest edited head and PR #134's latest edited head require fresh checks.
- No PR merged, no tag/release created, and no PyPI publication performed. S1–S6 remain NOT PASSED; F-13 remains open; GOOD-PCBA rights remain uncleared and its active research path is retired.
