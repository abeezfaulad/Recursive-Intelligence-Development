# RID v3 Pull Request Stack Audit — 2026-12-25

## Scope and decision

This audit covers the active RID v3 implementation chain (#285–#330), the earlier tensor/package foundation PRs (#250–#265), and the older architecture/research PR family visible in the repository. It is a repository-state and CI-lineage audit, not a claim that every historical PR has received a complete code-level review.

No PR was merged, closed, published, tagged, or released during this audit.

## Current implementation chain

The active distributed-training/recovery stack is now ordered as follows:

| PR | Phase | Base dependency | Purpose |
|---:|---:|---|---|
| #321 | 45 | #320 | Process-backed training, replay, candidate governance |
| #322 | 46 | #321 | Durable job/data contract |
| #323 | 47 | #322 | Resumable streaming input |
| #324 | 47 follow-up | #323 | Worker implementation identity |
| #325 | 48 | #324 | Strict distributed checkpoint manifest parsing |
| #326 | 49 | #325 | Crash-safe checkpoint writes and source-parity correction |
| #327 | 50 | #326 | Checkpoint preflight validation |
| #328 | 51 | #327 | Transactional checkpoint restoration |
| #329 | 52 | #328 | Integrated qualification regression repairs |
| #330 | 53 | #329 | Atomic multi-replica resume and package-boundary guard fixes |

### Dependency repair

PR #324 previously depended directly on #322, leaving PR #323 outside the later worker/checkpoint chain. PR #324 was retargeted to #323. GitHub subsequently reported #324 as mergeable, and the current #321–#330 dependency chain is linear.

## Exact-head CI findings

### Earlier green baseline

PRs #285–#305 had successful package qualification, storage qualification, and Python compatibility workflows on their recorded heads. PR #301–#305 also form the earlier serving/data/optimizer progression preceding the current recovery work.

### Regression cluster identified

The first failures appear at PR #306. The package suite's Phase 36 regression-metric fixture expected MAE 4/3 even though the supplied absolute errors are 0, 1, and 2, whose mean is 1.0. PR #307 and later branches also exposed a multimodal fusion ordering mismatch: the implementation emitted modality-major values while the expected batch contract is sample-major.

These failures propagated through later stacked PRs, including the Phase 39–49 series. PR #329 corrects the metric expectation, restores sample-major fusion alignment, and repairs related governance, replay-test, public-API and artifact-inventory checks.

### Package import guard regression

The Phase 53 CI initially exposed another issue in the clean installed-wheel import guard. The wrapper for Python's `__import__` receives `name` separately from its remaining positional arguments; the relative-import `level` is therefore `args[3]`, not `args[4]`. The incorrect index caused RID's own relative `.autograd` import to be mistaken for an external dependency.

PR #330 now fixes the guard in both the workflow's clean-wheel check and the standalone no-external-runtime test.

### Current Phase 53 CI snapshot

At the time of this audit, PR #330 head `599e97969ee663aa93d006e0b70528ceea1e73ca409b375ee9b9efe9a1def68c` was mergeable and its latest exact-head workflows were still running:
- Python 3.10 package qualification: passed.
- Python 3.11 package qualification: passed.
- Python 3.12, 3.13, and 3.14 package qualification: still running package-boundary tests; no failures reported at the latest poll.
- Standard-library storage qualification: the process-execution step was cancelled after preceding checks passed; that cancelled job was explicitly rerun and the new attempt entered the storage-comparison step.

No full green matrix is claimed until all five Python versions and the storage workflow complete successfully.

## Earlier tensor/package PR reconciliation

The older tensor-engine work is represented in the current implementation ancestry through the integrated qualification snapshot PR #262 and its later descendants:

- #250 native scalar dtype foundation
- #254 tensor package API facade
- #262 integrated tensor-engine qualification
- #264 empty-shape serialization fix
- #265 isolated native core distribution

PR #265's recorded exact-head workflows were successful on the recorded run. The current autodiff-runtime base is one commit ahead of #265's head, so #265 is part of the ancestry used by the newer implementation chain.

The following component PR heads are not direct ancestors of the current base, but their work is explicitly aggregated in PR #262's integration snapshot. PR #262's changed-file inventory includes their implementation, tests, documentation, and benchmark paths; its description also lists the combined feature set. They are therefore redundant standalone merge candidates unless a future comparison finds a component-specific change missing from #262:

- #251 independent CPU kernel conformance audit (test and workflow changes)
- #252 dtype/gradient/memory/serialization audit suite
- #253 tensor API contract documentation
- #255 batched-matmul profiling baseline
- #256 contiguous batched-matmul indexing optimization
- #257 independent batched-matmul conformance audit
- #259 JVP workspace failure-atomicity
- #260 constant-space slice metadata
- #261 direct-storage contiguous batched-matmul kernel and bounded scratch tiling
- #263 additional tensor-engine qualification tests

PR #262's recorded exact-head CI passed: Python 3.10–3.14 compatibility, 619 focused RID v3 + batched-matmul tests, and 1,526 full-repository tests with 11 optional Torch-dependent skips. Its benchmark and storage workflows also passed. This is historical exact-head evidence, not a claim about the current integrated head.

Operational recommendation: preserve these component PRs as historical evidence while the active chain is qualified. Do not merge them individually on top of the newer stack; first compare any desired component commit against #262 and current code. No component PR has been closed during this audit.

## Older research and architecture PRs

Commit ancestry against the current autodiff-runtime base distinguishes the earlier work:

- #224 (rectangular matmul VJP verification) and #246 (tensor shape/view/broadcast/indexing expansion) are direct ancestors of the current base.
- #212–#221, #222, #225, and #226 are divergent from the current base by commit ancestry. Some of their concepts may have been reconstructed or superseded in later snapshots, but they should not be assumed integrated solely from their titles.
- #227–#239 are FLIS mathematical/research branches and remain separate from the RID v3 core implementation chain.
- #215 is a separate main-based foundations validation PR.

These older architecture and research PRs need a dedicated recovery/knowledge audit against the RID architecture register before any merge or closure decision. Do not mix FLIS or other research work into the RID v3 core package stack without an explicit design decision.

## Review and governance status

- PRs #321–#330 are drafts and unmerged.
- No submitted reviews or inline review threads were returned for #321–#330 during this audit.
- Mergeability is not equivalent to passing CI or architectural approval.
- No merge, release, tag, PyPI publication, or deployment was performed.
- The project does not require a human-review gate; this audit records technical evidence and outstanding qualification rather than introducing one.

## Streaming recovery integration finding

A code-level inspection of the Phase 47 streaming loader found a qualification gap that is not exposed by the current Phase 34 loader tests:

- `StreamingDataLoader`'s `_StreamingSamplerState` persists configuration and epoch, but no within-epoch sample/batch cursor or acknowledged commit position.
- The streaming loader tests verify reiteration, sharding, and epoch serialization; they do not simulate interruption mid-epoch and prove exact-once continuation from the next committed batch.
- `ProcessBackedSynchronousTrainer` currently accepts only `BatchSampler` instances, whereas the streaming loader exposes its own `_StreamingSamplerState`. Therefore the streaming sampler cannot currently be attached directly to the process-backed distributed checkpoint path through the public constructor.

This is a real integration/qualification gap, not a demonstrated data-loss bug in the existing API: a caller may implement deterministic sequence-based replay in its `batch_provider`, but that contract is not enforced by the streaming loader or tested end-to-end. Before claiming one unified resumable distributed-training lifecycle, add a follow-up that defines a checkpointable sampler protocol and an explicit committed-cursor/acknowledgement boundary, then fault-inject a crash between batch delivery and optimizer-step commit to prove no batch is skipped or double-applied. Keep this separate from the current CI fixes.

## Remaining qualification work

1. Complete PR #330's Python 3.12–3.14 and storage workflows; repair any exact-head failures.
2. Verify the clean installed-wheel import check and public API contract across Python 3.10–3.14.
3. Run the complete package and repository test suites against the final integrated head, not only isolated phase tests.
4. Verify distributed checkpoint recovery, interrupted in-flight replay, worker crash recovery, replica synchronization, and candidate promotion/rejection together on the integrated stack.
5. Reconcile the divergent tensor audit/performance PRs (#251–#253, #255–#257, #259–#260, #263) against current code and record explicit superseded/ported/retained outcomes.
6. Reconcile older architecture and FLIS research PRs separately; preserve them until their status is evidenced.
7. Only after the integrated evidence is green should the PR stack be prepared for maintainer merge decisions. No release or publication is implied by passing CI.

## Limitations of this audit

The GitHub connector was used to inspect PR metadata, changed-file lists, review records, commit ancestry, workflow runs, and failure logs. It does not establish that every old branch has been semantically reviewed, and no local test suite was executed as part of this audit. All CI claims above are tied to the exact recorded workflow heads and timestamps.
