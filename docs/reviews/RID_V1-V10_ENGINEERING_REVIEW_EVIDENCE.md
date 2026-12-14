# RID V1–V10 Engineering Review Evidence Packet

**Purpose.** This packet gives an independent reviewer a reproducible map of the ten RID V1–V10 engineering workstreams and the additional Phase 0 distribution work. It records the exact PR heads and CI evidence observed on 2026-12-14. It is an evidence index, not an approval, proof certificate, or release authorization.

## Review status and decision boundary

- V1–V10 are represented by PRs [#212–#221](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pulls).
- The isolated distribution / artifact audit is [PR #222](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/222), a supporting Phase 0 packaging workstream.
- All eleven PRs were observed open, draft, and mergeable; each was at zero commits behind its declared base at the last ancestry reconciliation.
- Exact-head Actions runs listed below completed successfully. This establishes that the configured automation passed for those commits; it does **not** establish independent review, mathematical correctness, scientific validity, production readiness, or release readiness.
- No independent submitted review or inline review thread was present in the last full review audit. Reviewers must inspect the actual diffs and evidence before any PR is marked ready or merged.
- No PR in this packet is authorized for merge by this document. Preserve draft state and stacked ancestry.

## At-a-glance index

| Workstream | PR | Scope | Exact head |
|---|---:|---|---|
| V1 | [#212](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/212) | Architecture / test isolation | `afa19393bb71fa2a3e52c9906346e7500b5e5f206eca6fe6a4f0f11b694a9218` |
| V2 | [#213](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/213) | Tensor arithmetic and initial reverse-mode autodiff | `906698e835ed169d44f38b9832760a67cbd959e96494920826f8c756f05cce04` |
| V3 | [#214](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/214) | Thread-safe memory-budget primitives | `feda567f270a96edb4c12b831fa26277d8a6e05863c6fe5c53de10b6a4446373` |
| V4 | [#215](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/215) | V-01 / V-02 mathematical and statistical validation | `f7ef2120ba3f018b16ef6c9049453dea6e94600af67bf3de4a4ec24dc053d08f` |
| V5 | [#216](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/216) | TensorEngine memory integration | `13a8d6f21835ee4685587c99749659f44b40cc934e605bb99f4c2362307285f8` |
| V6 | [#217](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/217) | Autodiff workspace accounting | `dce7d7664a3d492231de9bf8b6e746d06b85a28ff5803e2f56ac6bd5af48497f` |
| V7 | [#218](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/218) | Registry concurrency and backward execution | `655842b12c51058349974d21165194a6e73caace3d5953187b93cf71f0e55a8c` |
| V8 | [#219](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/219) | Deterministic workspace cleanup / failure atomicity | `d44aca247f78ef834059bb2f5db40aeac18cc5aecf3b58fb3252417e52d80598` |
| V9 | [#220](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/220) | Range-stable division VJP | `57ad843851aa5ae4db5bbebd29d93e34f70aa8b306436aaca28403096bd76d33` |
| V10 | [#221](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/221) | Engine ownership immutability | `5fdb10eb4c69922894014c13e512c7311d4aae6babf548d6691c34a900e9f576` |
| Phase 0 packaging | [#222](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/222) | Isolated distribution and artifact-bound dependency audit | `e66d3cc3bc981834186b4a58e6d7323b67b761555017e00e4860389ced9934de` |

## Exact-head CI evidence

Each URL below opens the exact workflow run observed for the corresponding PR head on 2026-12-14. All listed runs had conclusion `success`.

| PR | Workflow runs |
|---:|---|
| #212 | [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297160384) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297160281) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297160301) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297160598) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297160363) |
| #213 | [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297995594) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297995590) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297995706) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297995620) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49297995601) |
| #214 | [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298031883) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298032127) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298031873) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298032001) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298032011) |
| #215 | [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298512085) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298512322) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298512110) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298512020) |
| #216 | [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298061608) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298061657) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298061595) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298061618) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298061630) |
| #217 | [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298094525) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298094708) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298094589) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298094482) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298094821) |
| #218 | [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298124949) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298124958) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298124959) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298124919) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298125070) |
| #219 | [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298155252) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298155111) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298155276) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298155159) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298155120) |
| #220 | [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298190482) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298190494) · [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298190808) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298190642) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298190400) |
| #221 | [Storage Prototype](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298217152) · [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298216339) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298216449) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298216271) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298216400) |
| #222 | [Optional GCN-GAT Lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298250760) · [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298250949) · [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298250791) · [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298250844) · [Distribution Isolation](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49298250780) |

## Workstream review notes and reviewer checklist

### V1 — Architecture and test isolation ([PR #212](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/212))

**Change under review.** Removed the repository-root pytest `pythonpath = ["src", "."]` workaround and localized the repository-root import-path addition to `tests/rid_v3/conftest.py`. The intent is to keep prototype imports available to V3 tests without globally changing import behavior for the whole repository.

**Reviewer checks.**
1. Confirm the root `pyproject.toml` test configuration is restored to the intended baseline.
2. Run the complete suite from a clean checkout and from an installed-package environment.
3. Verify tests outside `tests/rid_v3` do not accidentally depend on the repository root being importable.
4. Confirm the V3 tests still import prototype modules only through the scoped fixture.

### V2 — Tensor arithmetic and reverse-mode autodiff ([PR #213](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/213))

**Change under review.** Initial native tensor arithmetic and reverse-mode autodiff implementation; branch carries the V1 import-isolation correction through a two-parent merge, not a rebase.

**Reviewer checks.**
1. Inspect tensor shape, dtype, storage ownership and broadcasting semantics against the documented contract.
2. Independently derive each implemented VJP and test scalar, vector, non-contiguous, boundary and repeated-use cases.
3. Verify graph lifetime, gradient accumulation and error behavior when backward is called more than once or after graph release.
4. Confirm the tests exercise numerical edge cases, not only happy-path arithmetic.

### V3 — Memory-budget primitives ([PR #214](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/214))

**Change under review.** Thread-safe memory-budget primitives establish reservations and accounting used by later tensor/autodiff integration.

**Reviewer checks.**
1. Verify reservation, commit, release and rollback behavior under normal and exceptional exits.
2. Check invariants under concurrent reserve/release calls, including over-budget rejection and no negative accounting.
3. Inspect lock scope and ensure callbacks or potentially re-entrant code do not execute while internal locks are held.
4. Treat stress tests as empirical evidence, not a proof of correctness under every scheduler or Python implementation.

### V4 — Mathematical/statistical validation V-01 and V-02 ([PR #215](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/215))

**V-01 numerical robustness changes.**
- Oversized numeric conversions that can raise `OverflowError` are normalized to the documented `ValueError` contract in ridge-certificate and structural-ridge input validation.
- Regression coverage includes oversized integer feature and target inputs.

**V-01 reviewer obligations.**
1. Check the exact mathematical statement being certified, all domain assumptions, and whether the implementation's rounding direction is conservative.
2. Re-derive the certificate from the source equations; verify units, norms, constants and finite-precision handling.
3. Distinguish a passing implementation test from a proof that the stated bound holds for every permitted input.
4. Check degenerate dimensions, zero scales, extreme magnitudes and invalid/non-finite inputs.

**V-02 integrity and retention changes.**
- Sequential decision configuration normalizes oversized numeric conversion errors.
- Retention-ledger validation now checks the supplied budget, rejects booleans and oversized values, requires a nonempty reference ID, and verifies persisted `remaining_budget` against recomputation.
- Frozen cumulative-retention configuration records cumulative budget, estimand digest and reference ID while retaining legacy configuration-shape compatibility.
- SQLite commit independently reconstructs outward-rounded paired loss differences from candidate/predecessor loss arrays with exact `Fraction` arithmetic; checks paired IDs against reserved old-task units; checks predecessor version and frozen estimand/reference; and validates the appended ledger against candidate ID, versions, state digests, sample-manifest digest, reference, estimand and budget.
- A regression test tampers with the derived old-task damage vector at the SQLite boundary and expects rejection.

**V-02 trust boundary — mandatory independent review.**
The database can validate internal consistency of the evidence submitted to it. It cannot establish that caller-supplied raw losses were honestly measured on the declared units, that the evaluator was honest, or that sampling was fresh, independent, representative, and correctly sourced. Those remain external provenance and evaluation obligations. Do not describe the SQLite ledger as proving those properties.

**V-02 reviewer obligations.**
1. Recompute paired loss differences and outward rounding independently.
2. Trace the frozen reference/estimand and sample-manifest digests from their origin to the commit boundary.
3. Inspect whether IDs, candidate/predecessor versions and state digests are bound to the correct records.
4. Require a separately documented source/licensing/provenance audit and sampling protocol before treating the scientific evidence as accepted.
5. Verify that tampered, missing, duplicated, reordered and mismatched observations fail closed.

### V5 — TensorEngine memory integration ([PR #216](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/216))

**Change under review.** Integrates tensor storage with the memory-budget primitives.

**Known limitation.** The no-engine tensor path remains unbudgeted. The accounting is not a universal process-memory cap.

**Reviewer checks.**
1. Verify allocation and release accounting against tensor storage lifecycle, including views, copies and failed allocations.
2. Check that engine-owned and non-engine-owned tensors cannot silently cross accounting domains.
3. Confirm budget exhaustion fails without leaving partially initialized tensors or leaked reservations.
4. Decide explicitly whether the unbudgeted no-engine path is acceptable for this phase; do not imply all tensor allocations are covered.

### V6 — Autodiff workspace accounting ([PR #217](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/217))

**Change under review.** Accounts for packed autodiff workspace payloads and tracks high-water usage.

**Known limitation.** This is logical payload reservation/high-water accounting, not process RSS. Python object, graph-node, allocator, interpreter and other runtime overhead are excluded unless explicitly represented by the accounting model.

**Reviewer checks.**
1. Independently verify the payload-size formula for every workspace kind and dtype.
2. Check reservation lifetime across successful backward, exceptions, graph release and repeated calls.
3. Ensure high-water values are monotone and are not confused with live bytes or RSS.
4. Review documentation and public names for claims that might overstate the memory guarantee.

### V7 — Registry concurrency ([PR #218](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/218))

**Change under review.** Synchronizes autodiff registries and backward execution; adds locks and concurrency stress coverage.

**Reviewer checks.**
1. Map every read/write of shared registries and verify all accesses obey the same synchronization discipline.
2. Inspect lock ordering for deadlock potential and ensure graph operations are linearizable where required.
3. Exercise concurrent backward, graph release, object finalization and exception paths.
4. Treat locks and stress tests as evidence, not formal thread-safety proof across every Python implementation or alternate runtime.

### V8 — Deterministic cleanup and failure atomicity ([PR #219](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/219))

**Finding addressed.** Gradient state was previously published before graph finalization (`_NODES.pop`, `_FREED.add`) completed. A failure during finalization could therefore leave partially published gradients.

**Change under review.** Stages copies of gradient, node and freed registries under the shared lock, prepares all mutations, then swaps registries only after staging succeeds. Adds locked weak-set copy/clear support and a failure-injection test that raises `MemoryError` during finalization, checks that no gradients are published and the graph remains usable, then retries successfully.

**Reviewer checks.**
1. Inspect that all externally observable registry state changes happen only after all fallible preparation has completed.
2. Verify rollback/cleanup of workspace reservations on every failure point.
3. Check aliasing: staged registry copies must not mutate the live registries before the final swap.
4. Run the failure-injection test and add fault points around every allocation or finalization boundary that can still fail.
5. Verify retry semantics and ensure no stale `_FREED` or `_NODES` entries survive.

### V9 — Range-stable division VJP ([PR #220](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/220))

**Change under review.** Stabilizes the denominator VJP for division and includes an exact-rational `Fraction` reference test over a grid spanning subnormal, normal and extreme binary64 exponents, including representational boundaries. The test checks ULP error for finite results and expected overflow/underflow behavior. The regression is carried into the integrated downstream V10 stack.

**Reviewer checks.**
1. Independently derive the denominator derivative for the exact forward operation and confirm sign, broadcasting and reduction behavior.
2. Recompute the reference with exact rational arithmetic and verify the exponent grid includes both sides of relevant representational transitions.
3. Check NaN, signed zero, infinities, subnormals, overflow and underflow separately.
4. Confirm the stated ULP bound is scoped to finite outputs and does not hide excluded cases.

### V10 — Engine ownership immutability ([PR #221](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/221))

**Change under review.** Makes engine memory-ownership references immutable against ordinary reassignment and integrates the V8 atomic graph-finalization and V9 division-grid regression coverage.

**Known limitation.** Ordinary reassignment protection is an integrity safeguard, not a security boundary against reflective or private-state mutation.

**Reviewer checks.**
1. Verify the protected references cannot be reassigned through supported public APIs.
2. Check copy, view, serialization, destruction and exception paths preserve the ownership invariant.
3. Confirm tests do not claim protection against arbitrary reflection or mutation of private implementation state.
4. Re-run the complete suite on the exact PR head and inspect the integrated downstream diff, not only the isolated PR delta.

## Supporting Phase 0 packaging audit ([PR #222](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/222))

This is additional to V1–V10, not an eleventh V-workstream.

**Scope.** Separate unpublished experimental distribution: distribution name `rid-v3-core`, import namespace `rid_v3`, version `0.1.0`; separate `packages/rid-v3/pyproject.toml`; no declared runtime or optional dependencies; pinned build backend; wheel/sdist allowlists; clean-install and direct/importlib import guards; CycloneDX SBOM with artifact hashes.

**Audit additions.**
- AST dynamic-import alias checks cover direct and aliased `importlib.import_module`, imported `import_module` aliases, `builtins.__import__` aliases, assignment aliases and reflective `getattr` aliases through imported `importlib`/`builtins` objects.
- Unresolved dynamic importer calls fail closed.
- Prototype parity verification compares packaged `autograd.py`, `memory.py`, `tensor.py`, and `ops.py` against prototype source after import rewrites; checks AST parity for `_validate_index` and `ArrayStorage`; and enforces an exact public export allowlist.
- Packaged autograd source is synchronized with the latest prototype, including atomic graph finalization; installed-package failure injection checks that behavior.

**Known limitation.** Static AST auditing is not a proof against arbitrary reflection, generated code or all runtime import mechanisms.

**Reviewer checks.**
1. Build wheel and sdist from a clean environment; inspect archive contents against the allowlists.
2. Install each artifact into a clean environment and test imports without repository checkout paths.
3. Verify the SBOM corresponds to the exact artifact hashes and does not omit transitive build/runtime components required by the declared packaging model.
4. Inspect dynamic import audit fixtures, especially fail-closed behavior for unresolved call targets.
5. Re-run parity verification and confirm every allowed source difference is intentional and documented.
6. Inspect the four Python-version distribution matrix and download the artifacts from the run to verify their hashes.

## Reproduction guide

Run commands from the repository root using the Python version supported by the workflow under review. First use a clean checkout of the exact head SHA recorded above.

```bash
git checkout <reviewed-branch>
git rev-parse HEAD
git diff --check
python -m pytest -q
```

For focused investigation, locate the tests in the PR's changed-file list and run the exact test module(s) directly:

```bash
python -m pytest -q <path-to-relevant-test-module>
python -m pytest -q <path-to-relevant-test-module> -k '<specific-regression-name>'
```

The commands above intentionally use placeholders for test paths/names rather than guessing names. Reviewers should obtain those paths from the PR diff and record the exact invocation and output in their review. Do not treat a local run on a different commit as evidence for the listed PR head.

**Previously recorded aggregate test evidence (2026-12-14).**
- PR #215 validation suite: 861 passed, 11 skipped; optional PyTorch backend: 37 passed, 1 skipped.
- PR #216 integrated suite: 1,032 passed, 11 skipped.
- PR #221 and #222 integrated suite: 1,086 passed, 11 skipped.
- PR #222 distribution isolation matrix passed on Python 3.10, 3.11, 3.12 and 3.13; four distribution artifacts were uploaded.
- These are historical run observations tied to the respective commits, not a guarantee that a later head has the same result. The exact-head workflow links above are the authoritative CI pointers.

## Independent review record — fill in during review

For each PR, the reviewer should record:
- Reviewed exact head SHA and date.
- Files and tests inspected.
- Mathematical derivations independently checked (where applicable).
- Reproduction commands, environment and complete result.
- Findings, severity and file/line anchors.
- Whether each finding is fixed and re-tested.
- Explicit remaining limitations and external evidence still required.
- Final review decision: approve, request changes, or comment.

Do not approve a stack based only on green CI. Review each PR's incremental diff and also inspect the cumulative stack where downstream behavior depends on earlier commits.

## Phase 0 exit criteria

Phase 0 must remain open until all of the following are true:
1. Independent reviewers have submitted reviews against the exact current heads of the relevant PRs.
2. V-01 mathematical assumptions and certificate derivations have been independently checked.
3. V-02 provenance, licensing, evaluator integrity and sampling obligations have separate auditable evidence; internal SQLite consistency checks are not substituted for these obligations.
4. Memory-accounting scope and exclusions are accepted and documented.
5. Concurrency, failure atomicity, numeric edge cases, ownership semantics and distribution isolation have been reviewed beyond CI.
6. Any requested changes are fixed on the appropriate branch, propagated through the stack without rewriting history, and re-tested.
7. The release/merge decision is made explicitly after review; this packet itself does not authorize it.

**Repository safety posture at packet creation:** keep PRs #212–#222 as drafts; do not merge, rebase, force-push, publish a release, or change `main` as part of this evidence-documentation task.


## Self-review findings — 2026-12-14

This section records a source-level self-review performed after assembling the packet. Findings are not independent reviewer approvals.

### SR-01 — Blocking: sequential commit path does not use its outward-rounded Hoeffding bounds

**Affected PR:** [#215](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/215)  
**Affected files:** `src/rid/engine.py`, `src/rid/core/evaluation.py`, `src/rid/core/sequential.py`, `src/rid/lkr/sqlite_store.py)  
**Severity:** Blocking for the V-02 claim that sequential commits are authorized by outward-rounded finite-sample bounds.

**Evidence from the current source path:**
1. `RIDFramework.evaluate_and_apply_sequential()` calls `sequential_hoeffding_bounds(...)` and receives outward-rounded `future_gain_lcb` / `old_task_damage_ucb` values.
2. Those two bound values are not used to construct the `CandidateEvaluation`. The method then calls `evaluate_candidate(... confidence_method="hoeffding")`.
3. The Hoeffding branch in `evaluate_candidate()` recomputes the radii and bounds with ordinary binary-float `statistics.fmean`, `math.log`, `math.sqrt`, and ordinary subtraction/addition.
4. `SQLiteKnowledgeStore.apply_sequential_transaction()` independently calls the same `evaluate_candidate()` implementation to authorize the commit. It therefore verifies agreement with the ordinary-float result, not with the separately computed outward-rounded result.

**Why this matters.** The exact-rational / Decimal outward-rounding path currently acts as a side calculation and alpha-allocation consistency check; it is not the numerical bound used by the commit gate. Ordinary floating-point evaluation can round a one-sided bound inward. Therefore the implementation does not currently establish the documented conservative numerical guarantee for the sequential commit decision, even though the dedicated helper's own tests pass.

**Required correction before V-02 can be accepted:**
- Make one shared, conservative Hoeffding-bound implementation produce the actual `CandidateEvaluation` bounds.
- Use that same specified calculation at the SQLite transaction boundary, independently recomputed from the raw observations and frozen configuration.
- Ensure the sequential alpha allocation used by both paths is no larger than its exact rational allocation.
- Add an end-to-end regression that compares the exact committed decision bounds with a high-precision/exact reference and demonstrates that the ordinary-float path cannot authorize a candidate rejected by the conservative bounds.
- Update the docs to describe only the guarantee actually enforced.

**Current disposition:** the implementation correction is committed and all four configured workflows passed on the exact PR #215 code-and-test head. The source-level discrepancy is resolved; genuinely independent review and the external sampling/provenance obligations remain outstanding. V-02 must not be described as independently certified. This finding does not invalidate the separate retention-ledger structural checks.

### Review coverage and limits

The source-level inspection covered the architecture/test-isolation change, tensor/autograd implementation, memory-budget primitives and integrations, sequential validation/retention path, division VJP, ownership immutability, and isolated distribution audit. The review found the explicit scope limitations already listed above to be important and correctly disclosed. This was not an exhaustive formal verification, security audit, independent scientific replication, or review by a second maintainer. No approval is issued by this self-review.


### SR-01 remediation implementation — 14 December 2026

**PR:** [#215](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/215)  
**Code-and-test head:** `3ed6afc0dc54964c83bcb64842f978142949b12fb2a2714f028f0a6baf3131a9`  
**Implementation commits:** `e1ea235` (shared evaluator mode), `7afc6d5` (engine wiring), `fe0f6fb` (SQLite recomputation), `7900f17` (end-to-end regression tests), `69c006f` (exact net-gain normalization), and `3ed6afc` (alpha-allocation property test).

**Correction details:**
1. The sequential mode of `evaluate_candidate()` now calls `sequential_hoeffding_bounds()` and puts its outward-rounded future-gain LCB and old-task-damage UCB directly into the returned `CandidateEvaluation`. The ordinary-float Hoeffding calculation remains the non-sequential path.
2. The sequential net-gain gate is computed from exact `Fraction` representations of the binary64 LCB, retention weight, UCB, and candidate cost. Conversion back to binary64 is directed downward, so the net-gain arithmetic cannot round a non-positive exact result upward through zero.
3. The engine passes the reserved round index, frozen familywise alpha, and persisted per-claim alpha to the sequential evaluator. The helper reconstructs the claim allocation from the exact rational schedule and requires exact equality with the persisted float.
4. SQLite now loads the durable familywise alpha as well as the persisted per-claim alpha and independently calls the same conservative calculation from the transaction's raw observations and frozen configuration. It rejects a non-accepted recomputation before writing the version/commit.
5. Regression coverage demonstrates the concrete former failure mode: with a budget equal to the ordinary-float damage UCB, the ordinary path accepts, while the outward-rounded sequential UCB is one representable float larger and causes the engine to abstain. A second test submits the old ordinary-float evaluation directly to SQLite and verifies that the storage boundary rejects it. A parameterized property test checks that stored per-claim alpha never exceeds the exact rational allocation.

**Exact-head CI result — success, 14 December 2026:**

- Code-and-test head: `3ed6afc0dc54964c83bcb64842f978142949b12fb2a2714f028f0a6baf3131a9`.
- All four configured workflows passed: [Python compatibility](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49316005020), [Optional GCN/GAT lab](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49316005014), [Package Build](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49316005100), and [Benchmark and Tests](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49316005033).
- Core/package test suite: **867 passed, 11 skipped**. Ruff correctness checks passed; source and wheel distributions passed build/metadata checks and isolated install checks.
- Optional PyTorch backend: **37 passed, 1 skipped**.
- Optional GCN/GAT lab: **2 passed**.
- Python compatibility matrix: Python 3.10, 3.11, 3.12, and 3.13 all passed.

These outcomes are tied to the exact PR #215 code-and-test head above. The documentation-only update to this reviewer packet has a separate PR #225 head and separate CI.

**Remaining boundary:** this fixes the implementation mismatch; it does not authenticate observation provenance, prove fresh/independent/representative sampling, verify cluster construction, or establish evaluator honesty. Those remain explicit external obligations. PR #215 remains draft and unmerged pending exact-head CI and independent review.
