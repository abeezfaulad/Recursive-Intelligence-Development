# RID v3 release-readiness evidence ledger

**Assessment: NOT RELEASE READY.** This is a live evidence ledger for the Phase 55–59 work. It must be updated from exact-head CI and hardware results before any stable-release recommendation.

## Scope and isolation

- Target package: `packages/rid-v3-core`, import namespace `rid_v3`, experimental version `0.1.0`.
- RIDPy v2.0.0 root packaging, manifests, required dependencies, and release workflow remain out of scope and must remain unchanged.
- No mandatory PyTorch, TensorFlow, NumPy, CuPy, JAX, or external autodiff runtime.
- CPU TensorEngine remains the default execution path.
- No merge, tag, publish, or release is authorized by this evidence document.

## Implementation evidence

| Area | Current implementation | Evidence state |
|---|---|---|
| Streaming recovery | Stable source identity, indexed batches, acknowledged cursor, replay from committed boundary (Phase 55 / PR #332). | Python 3.10 and 3.11 checks passed on the recorded head; Python 3.12–3.14 were still running at last poll. Storage comparison was cancelled on that run. Re-verify through the integrated Phase 56 stack. |
| Distributed streaming transaction | Streaming replica group, commit callback after optimizer update and replica broadcast, cursor included in the same durable checkpoint (Phase 56 / PR #333). | Added integration and fault-path tests. Exact-head CI is pending; no green claim. |
| Native neural-network modules | Sigmoid, LeakyReLU, GELU approximation, Flatten; existing Linear, ReLU, Tanh, Module, Sequential, MSELoss and native optimizers (Phase 57 / PR #334). | Initial CI found an overly strict GELU approximation assertion; corrected to the actual approximation value. Re-run matrix pending. |
| Transformer stack | Existing embeddings, positional encoding, layer norm, attention and encoder; added cross-attention, causal decoder layer and decoder stack (Phase 58 / PR #335). | Initial CI found a syntax error in the export tuple; corrected. Re-run matrix pending. Numerical parity and performance remain research-reference scope. |
| Optional GPU | Standard-library CUDA Driver API adapter with explicit float64 vector-add/multiply PTX kernels (Phase 59 / PR #336). | CPU import/contract tests and optional real-device tests added. No CUDA hardware result recorded. Not integrated into TensorEngine storage or automatic operator dispatch; not full GPU acceleration. |

## Required release gates

1. All stacked PRs must have green exact-head package qualification on Python 3.10, 3.11, 3.12, 3.13 and 3.14.
2. Storage comparison and source-parity checks must complete successfully; cancelled or skipped jobs do not count as passing.
3. Wheel and sdist must build; contents, dependency audit, provenance, license inventory and CycloneDX SBOM must be verified.
4. Install the wheel and sdist in clean environments and run the complete installed-package suite.
5. Distributed recovery must pass process interruption/fault injection before and after the commit boundary, including worker failure, replica broadcast failure, checkpoint write failure, resume, and cursor replay.
6. Streaming recovery must reject source/shard/config drift and must require immutable source identity for durable distributed replay.
7. Transformer and neural-network additions must pass numerical, shape, gradient and invalid-input tests across the supported Python matrix.
8. CUDA qualification must run on an actual compatible NVIDIA device. If TensorEngine dispatch is not implemented, the release notes must describe CUDA as a low-level optional kernel adapter only.
9. Confirm root RIDPy v2.0.0 packaging and mandatory dependency set are unchanged.
10. Produce a final evidence bundle with commit SHAs, workflow run IDs, per-version outcomes, artifact hashes, dependency/SBOM reports, and known limitations.

## Explicit remaining limitations

- The native neural-network API is not yet feature-complete parity with PyTorch or another mature framework.
- The transformer implementation is a native research/reference encoder-decoder stack; no generation KV cache, fused attention kernels, broad benchmark suite, or production performance guarantee is claimed.
- CUDA currently exposes low-level vector kernels with host/device copies. It is not a device-backed TensorEngine and does not automatically accelerate existing RID operations.
- A green CPU CI matrix cannot substitute for real CUDA hardware qualification.

## Final decision

**HOLD.** Do not publish RID v3 as stable until every required gate above is backed by completed, successful evidence. The present version remains experimental and isolated from RIDPy v2.



## Phase 60 stack-integrity update

The implementation PR stack has been restacked in dependency order so each phase is based on the immediately preceding phase's current head:

- Phase 55 → Phase 56 → Phase 57 → Phase 58 → Phase 59 → Phase 60.
- The Phase 57–60 branches were rebuilt from their current parent trees while retaining only each phase's own changed files.
- This repairs the earlier stale-parent divergence. It does not itself constitute test evidence or approval to merge.
- Release status remains **HOLD / NOT RELEASE READY** until exact-head CI, artifact/build qualification, dependency and SBOM audits, clean-install tests, recovery fault-injection, and CUDA hardware limitations are resolved and documented.


## Final cumulative qualification trigger

The Phase 60 branch is the cumulative integration head. Its package and storage workflows must pass on the exact current head before this evidence ledger can be changed from HOLD. The branch intentionally remains a draft and no release artifact is authorized by this document.
