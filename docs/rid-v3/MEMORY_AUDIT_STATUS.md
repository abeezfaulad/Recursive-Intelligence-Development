# RID v3 Memory Audit Status

**Audit result:** The engine-managed payload accounting implementation has automated evidence for its declared scope. The broader Phase 0 memory gate remains open pending independent review and acceptance of the documented exclusions.

## 1. Accounting boundary

The budget is an explicit per-TensorEngine limit over logical RID-managed payload bytes. One shared limit covers persistent tensor storage, autodiff gradient tensors, temporary packed float64 workspaces, and pending reservations during allocation.

The invariant is that the sum of all four categories never exceeds the configured engine limit. Reservations are acquired before payload allocation/consumption, committed only after successful construction, and released or rolled back on failure. Snapshots include current category totals and a monotonic peak-reserved-byte high-water mark.

This is not a process RSS limit, a Python heap limit, or a guarantee over unrelated allocations.

## 2. Implementation evidence

The stacked V3 work implements:

- Thread-safe reservation, commit, rollback, release, and snapshots.
- Shared accounting across persistent, autodiff, temporary, and pending categories.
- Engine-owned tensor allocations whose reservation follows the storage owner.
- Engine ownership propagation through copies and native operations; mixed-engine operands are rejected.
- Gradient tensors charged to the autodiff category.
- Packed workspace payloads charged before allocation and explicitly released in success and exception paths.
- Failure-atomic gradient publication and allocation rollback.
- Concurrent reservation and registry stress tests.
- A repeatable 100,000-element benchmark with reported peak logical payload reservations of 800,000 bytes for storage, 3,200,008 bytes for forward operations, and 4,800,024 bytes for forward plus backward.

These figures are logical payload reservations, not RSS or total heap measurements. Exact-head workflow and test evidence is recorded in PRs #214, #216–#221, and #222.

## 3. Explicit exclusions and residual risks

The following are intentionally outside the current accounting guarantee:

- Python graph nodes, closures, traversal stacks, lists, sets, dictionaries, and object headers.
- Interpreter state, allocator metadata/capacity/fragmentation, and unrelated application memory.
- Caller-owned inputs before acceptance and detached Python lists returned to callers.
- Allocations made through Tensor.from_flat without an explicit TensorEngine.
- Native allocations outside the RID-owned storage/workspace path.

Persistent tensor reservations are released when their allocation owner is finalized; exact reclamation timing therefore follows Python runtime garbage-collection semantics. Temporary backward workspaces have explicit release, including failure paths.

The public API still permits the unbudgeted no-engine compatibility path. Callers receive aggregate payload accounting only when they consistently construct and operate on tensors owned by one TensorEngine.

## 4. Audit conclusion

**Pass within the narrow engine-managed logical-payload accounting scope:** the implementation has a single shared limit, pre-allocation reservations, lifecycle accounting, failure cleanup, concurrency tests, and reproducible high-water measurements.

**Not passed as a total-memory or Phase 0 safety claim:** the excluded Python/runtime overhead and no-engine path remain outside the budget; no RSS guarantee is made; independent review is still required.

The system must continue to describe this feature as an engine-managed payload budget. It must not claim complete process-memory protection, memory safety certification, or closure of the overall Phase 0 memory gate.
