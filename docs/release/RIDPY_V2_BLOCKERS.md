# RIDPy V2 Blocker Register

**Snapshot:** 2026-12-09  
**Release status:** NOT READY  
**Publication:** prohibited until all gates pass and explicit user authorization is received.

| ID | Severity | Blocker | Evidence | Exit condition |
|---|---|---|---|---|
| B-01 | Release-critical | No stable 2.0.0 integrated commit; main remains 1.0.0 and #124 is alpha | Main metadata and PR #124 | Build a new exact 2.0.0 candidate after integration |
| B-02 | Release-critical | No independent PR review | GitHub review submissions empty for #67 and #124-#130 | Independent reviewer reviews exact final diffs |
| B-03 | Release-critical | Tag-triggered release workflow can publish automatically | Main `.github/workflows/release.yml` | Require explicit approval through protected release environment/manual authorization; verify actual environment settings |
| B-04 | High | Branch/tag protection settings unverified | Rulesets list empty; branch protection endpoint 403 | Obtain admin-visible evidence and configure protections |
| B-05 | High | LKR and five-module PRs overlap in engine/store files | #125/#129 changed-file intersection | Integrate in order, add combined concurrency/rollback tests |
| B-06 | High | FLIS API changes overlap | #125/#127/#130 shared `src/rid/api.py`; #127/#130 share `core/__init__.py` | Resolve one canonical public API and test compatibility |
| B-07 | High | F-13 numerical certification incomplete | PR #130 body; issue #109 | Implement/explicitly scope outward rounding, derivative error and validity domain; independent math review |
| B-08 | High | Five-module integration not yet reviewed as a whole | PR #125 draft | Combined integration and persistence validation on exact commit |
| B-09 | High | Full cross-language parity not implemented | PR #127 scope | Keep claim limited to finite-set FLIS kernel; full ports not a software-release prerequisite unless API advertises them |
| B-10 | High | GOOD-PCBA source-specific licensing unresolved | PR #67; issue #6; 128 assay source terms | Independent source-term and redistribution clearance; keep data out of distributions meanwhile |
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
| B-16 | High | Python FLIS v2 adapter may misclassify finite-input arithmetic overflow as `INVALID_REQUEST` instead of `NONFINITE_RESULT` | PR #127 `src/rid/core/flis_v2.py` broad exception conversion versus `spec/v2/FLIS.md` error table; review comment #7550597782 | Preserve arithmetic-stage error category and add a regression test asserting the exact stable error code |
