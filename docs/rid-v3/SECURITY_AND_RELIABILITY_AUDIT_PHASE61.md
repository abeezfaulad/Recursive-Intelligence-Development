# RID v3 Security and Reliability Audit — Phase 61

**Assessment: engineering audit in progress; not a penetration test or release approval.**

Audit target: cumulative RID v3 branch `rid-v3-release-evidence-phase60`, package `packages/rid-v3-core`, with the repository's V2 package boundary preserved.

## Scope inspected

- Process worker lifecycle, replay admission, and process-backed training.
- Authenticated remote worker TCP/JSON-RPC transport.
- Distributed checkpoint serialization, integrity checks, atomic writes, and restore preflight.
- Candidate training/governance lifecycle and durable ledger writes.
- Native NN input contracts and transformer mask/decoder paths.
- Optional CUDA Driver API adapter and resource lifecycle.
- Package build, dependency boundary, artifact audit, license inventory, and SBOM workflows.
- Repository security policy, Dependabot configuration, project documentation, and contribution/community files.

This is a targeted source review of the V3 integration and its release-critical boundaries, not a line-by-line certification of every file in the repository.

## Findings and corrections

### 1. Remote worker slow-client denial of service — fixed in source

The remote worker accepted a TCP connection and reserved a bounded worker slot before reading a complete request. The socket had no read deadline, so a client could send an incomplete frame and hold a concurrency slot indefinitely without authenticating.

Correction:
- Added a positive finite `request_timeout_s` configuration (default 10 seconds).
- Apply the socket timeout before the optional TLS handshake and retain it for request-frame reads.
- Added regression coverage for an incomplete unauthenticated frame and invalid timeout configuration.

The endpoint still requires TLS or a trusted network because HMAC authenticates messages but does not encrypt them.

### 2. Process-worker start-method portability — corrected; CI verification pending

The worker start-method policy changed during diagnosis of long-running process qualification jobs on Python 3.12–3.14. The available evidence did not establish that either the platform default or the earlier explicit `spawn` policy caused the stalls. The current design deliberately standardizes on `spawn` because the coordinator may already be multithreaded; exact-head CI must validate that choice.

Correction:
- Standardized process workers on an explicit `spawn` context. This avoids forking a potentially multithreaded coordinator and makes worker startup consistent across Python 3.10–3.14.
- Added verbose test output, faulthandler stack dumps, and a 45-second per-test timeout using the watchdog-thread method to the package and process/remote-worker qualification steps so a stalled test is terminated and identified rather than consuming the full job timeout.
- Process-worker context-manager teardown now uses non-blocking shutdown when the body raises, preventing a broken worker from blocking failure reporting.
- Both single-task `submit()` and batch `submit_many()` now synchronously reap completed futures before scheduler admission. This closes the immediate-resubmission race where `Future.result()` could return before its completion callback released the worker lease.
- Added direct regression coverage for immediate worker reuse and the configured `spawn` start method.
- The existing crash/recovery and process-backed training tests remain part of the regression suite.
- Exact-head CI must confirm that the prior timeouts are resolved before this is considered closed.
- The package workflow now includes Ruff correctness lint and a pinned pip-audit scan of installed build/test tooling.

### 3. Process-worker task identity collision — fixed in source; CI verification pending

The public single-task submission path did not validate task IDs or reject a task ID that was already active. Reusing an active ID could overwrite the coordinator's active-task record while the first worker still held a scheduler lease.

Correction:
- Require a non-empty task ID of at most 256 characters.
- Reject IDs already present in the active-task map before acquiring a new lease; batch submission preflights all active-ID conflicts before dispatching any task, avoiding partial batch admission.
- Added regression tests for duplicate active IDs, invalid identifiers, and batch preflight atomicity.

### 4. Pre-dispatch checkpoint failure left stale in-memory intent — fixed in source; CI verification pending

The process-backed trainer recorded a pending replay intent before dispatch, then wrote the pre-dispatch checkpoint. If that checkpoint write failed, no worker had run and no model update had occurred, but the in-memory pending intent remained and blocked a clean retry.

Correction:
- Clear the pending intent when the initial checkpoint write fails.
- Added a regression test proving model/coordinator state remains unchanged and a subsequent retry can succeed.

### 5. Checkpoint read size had a stat/read race — fixed in source; CI verification pending

The loader checked file size with `stat()` before calling `read_bytes()`. A file replaced or enlarged between those operations could exceed the configured size cap after the check.

Correction:
- Recheck the actual byte length immediately after reading and before JSON parsing.
- Added a regression test simulating growth between the size check and read.

### 3. GELU accepted non-floating tensors — fixed in source

GELU constructed floating-point constants using the input dtype without validating that the input was floating-point. Integer tensors could therefore be silently coerced and produce invalid activation semantics.

Correction:
- GELU now accepts only FLOAT32 and FLOAT64 tensors.
- Added a regression test asserting that integer input is rejected.

### 6. Streaming cursor could advance without a durable model checkpoint — fixed in source

The streaming trainer documented an atomic model/optimizer/sampler-cursor commit, but allowed `run_streaming()` when no checkpoint path was configured. In that configuration, the sampler acknowledgement could advance without a durable model/optimizer checkpoint.

Correction:
- `run_streaming()` now requires `checkpoint_path` before consuming or acknowledging any batch.
- It also requires an immutable, non-empty `source_id` on the sampler or its dataset so a resumed cursor cannot silently bind to a different stream.
- Added regression tests for missing checkpoint and missing source identity.

### 7. CUDA close/execute race — fixed in source; hardware test pending

CUDA operations checked the backend's closed state before acquiring the same lock used by `close()`. A concurrent close could therefore destroy the context between the initial check and the driver calls.

Correction:
- Recheck the closed state after acquiring the operation lock.
- Bind each backend instance to its creating thread and reject cross-thread use/close, matching CUDA driver context current-thread semantics.
- Actual driver/context behavior still requires a compatible NVIDIA hardware runner.

## Documentation and project hygiene

- Updated the root README to distinguish the implemented V3 experimental package from the original architecture roadmap.
- Updated the V3 package README with the NN, decoder/cross-attention, process training, and CUDA adapter scope and limitations.
- Corrected the transformer module docstring, which incorrectly said causal masks were absent.
- Kept repository-wide community standards in their dedicated [PR #339](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/339), avoiding duplicate files in the V3 engineering PR. That PR's SECURITY.md now states the verified public RIDPy version and explicitly says there is no paid bug-bounty programme or guaranteed response SLA.
- Kept V2 package metadata, required dependencies, manifests, and release workflows unchanged.

## Security and release limitations still open

- No paid bug bounty or guaranteed remediation SLA is offered.
- A source review and passing CI are not a penetration test or independent security certification.
- GitHub code-scanning and Dependabot alert inventories were not independently verified as part of this audit; do not infer that there are zero alerts.
- Remote worker TLS remains caller-configured. Do not expose an unencrypted endpoint to an untrusted network.
- Local process workers execute trusted picklable callables; they are not an OS security sandbox.
- CUDA remains a low-level optional vector-kernel adapter, not general TensorEngine GPU acceleration. No hardware pass is claimed.
- Checkpoint SHA-256 values are unkeyed corruption/integrity checks, not authenticity signatures: an actor able to rewrite a checkpoint can recompute them. Treat checkpoint files and their directories as trusted local state; do not use these hashes as protection against a malicious writer.
- Candidate promotion, distributed recovery, and training remain research APIs; callers remain responsible for workload-specific data provenance and idempotent side effects.
- V3 remains experimental version 0.1.0 and is not release-ready until all exact-head CI and documented evidence gates pass.

## Verification required before closing this audit

1. Full package qualification on Python 3.10–3.14, including clean wheel and sdist installs.
2. Full storage/process/recovery workflow without timeout or cancellation.
3. Numerical-gradient and end-to-end NN checkpoint/resume tests on the installed wheel across the matrix.
4. Artifact-content, source-parity, runtime-dependency, license-inventory, and CycloneDX SBOM verification.
5. Fault-injection evidence for process loss, interrupted writes, partial optimizer commits, replica broadcast failure, and replay boundaries.
6. Root RIDPy V2 package metadata, manifests, required dependency set, and release workflow unchanged.
7. Real CUDA hardware evidence before making any hardware-acceleration claim.

**Current decision: HOLD.** This document records source corrections, not completed qualification. Update the evidence only from exact-head workflow results.
