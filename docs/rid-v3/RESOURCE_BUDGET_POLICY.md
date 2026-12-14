# RID v3 Resource Budget Policy — Design Proposal

**Status:** Partially integrated research prototype; graph/runtime overhead and legacy unowned allocations remain open  
**Applies to:** Research CPU tensor/autodiff runtime  
**Does not change:** RIDPy V2, the current per-tensor 256 MiB prototype ceiling, or any public package contract

## 1. Problem statement

The current prototype rejects an individual float64 tensor whose payload exceeds 256 MiB. This is a per-allocation guard, not an aggregate memory budget. Multiple individually valid tensors, gradients, saved graph values, and operation outputs can exceed any reasonable process-level resource target. Some operations also materialize Python lists, so the tensor payload ceiling does not bound their peak process memory.

A resource policy must distinguish a deterministic engine-managed budget from a guarantee about total process resident memory. Python object headers, allocator fragmentation, interpreter state, caller-owned inputs, and unrelated process allocations cannot be precisely controlled by this prototype.

## 2. Proposed accounting model

Introduce an explicit, thread-safe memory-budget object owned by a runtime/context. Do not introduce a hidden process-global budget.

The budget tracks **reserved engine-managed bytes**, divided into categories:

- **Persistent storage:** live tensor backing allocations, including leaf values and operation outputs.
- **Autodiff state:** engine-owned gradient buffers, saved values, and graph-owned buffers that remain live.
- **Temporary workspace:** operation scratch buffers and intermediate buffers whose lifetime is bounded by an operation.
- **Pending allocation reservations:** bytes reserved before an allocation begins but not yet committed to a live allocation.

The invariant is:

`persistent + autodiff + temporary + pending <= configured_limit`

All categories share one limit. Category counters are diagnostic subdivisions, not independent allowances.

### Explicit exclusions

The budget is not an RSS or total-process-memory limit. It does not claim to count:

- Python interpreter/runtime memory and allocator fragmentation;
- caller-owned input iterables or objects before the engine accepts them;
- detached Python lists explicitly returned to callers;
- unrelated application allocations;
- native-library allocations outside the RID allocator.

The API and documentation must call this an **engine-managed allocation budget**, never a process memory limit.

## 3. Reservation and allocation protocol

Every engine-owned allocation must follow one protocol:

1. Validate shape, dtype, element count, and byte-size arithmetic before consuming caller input.
2. Atomically reserve the maximum known engine-managed payload required for the allocation or operation.
3. If reservation would exceed the configured limit, fail before allocating or mutating visible engine state with a deterministic `MemoryError`.
4. Allocate into private, unpublished storage.
5. Populate and validate the private storage.
6. Commit the reservation to the appropriate live category only after successful construction.
7. On any exception, release the uncommitted reservation and discard private storage.
8. On object release, release the committed reservation exactly once.

Reservation and category transitions must be synchronized. The implementation must not rely on the GIL as its concurrency contract. A reservation token should be single-use and idempotent against cleanup paths; double release must be detected in tests or safely prevented by the token state machine.

For operations with multiple allocations, reserve the peak simultaneously live engine-managed payload before beginning. Prefer direct writes into preallocated output buffers and bounded scratch buffers over intermediate Python lists.

## 4. Tensor and graph lifetime

A tensor allocation owns a committed storage reservation for as long as the storage remains live. The reservation must be attached to the storage owner, not merely to a weak-key descriptor entry, so descriptor and storage lifetimes cannot diverge.

Autodiff graph nodes must account for any engine-owned saved values and gradient buffers. References that keep tensors alive also keep their storage reservations live. Releasing a graph must release only graph-owned resources; it must not release storage still owned by a tensor or another graph node.

Weak-reference callbacks and finalizers must not be the sole correctness mechanism for explicit graph teardown. They may be a last-resort cleanup path, but accounting must remain correct under explicit release, garbage collection, exceptions, and concurrent operations.

## 5. Temporary workspace and Python lists

The current operations frequently call `to_flat_list()`. These detached lists are not tensor storage and their exact heap footprint is implementation-dependent. Counting only eight bytes per float would materially understate their cost.

The preferred direction is to remove avoidable list materialization from engine internals:

- read from storage through bounded iterators or indexed loops;
- allocate output storage once;
- write each result directly to the output;
- use explicitly reserved scratch storage only when an algorithm requires it.

Where a temporary Python object container remains necessary, document that the engine-managed budget cannot exactly account for its interpreter overhead. Either replace it with a bounded packed buffer whose payload is accounted for, or record a conservative, platform-qualified estimate and test the peak-allocation behavior. Do not present an estimate as an exact RSS guarantee.

Detached lists returned through an explicit public conversion remain caller-owned and are outside the engine-managed budget; conversion must still validate the tensor's existing size ceiling before allocating the list.

## 6. Configuration and compatibility

- Keep the current 256 MiB per-tensor ceiling during this research phase.
- Do not silently add an arbitrary global default aggregate limit.
- A runtime context may accept an explicit engine-managed budget after the policy is reviewed.
- The behavior when no aggregate budget is configured must be explicit and documented; it must not be described as aggregate protection.
- A future default may be selected only from workload measurements, supported deployment targets, and an explicit resource policy decision.
- V2's root `pyproject.toml`, imports, dependencies, and package behavior remain untouched.

## 7. Required tests before implementation is considered complete

### Accounting invariants
- exact reservation at the limit succeeds;
- reservation exceeding the limit fails before backing allocation;
- concurrent reservations cannot collectively exceed the limit;
- commit, rollback, and release update the correct category exactly once;
- failed allocation and failed initialization leave counters unchanged;
- repeated cleanup cannot underflow counters.

### Lifetime
- multiple tensors coexist and are charged simultaneously;
- deleting one tensor releases only its own storage charge;
- graph retention keeps required saved values charged;
- graph release does not release externally live tensor storage;
- gradient buffers are charged and released correctly;
- garbage collection and explicit teardown do not double-release.

### Operations
- output and scratch peak reservations are made before work begins;
- allocation failure leaves inputs and existing gradients unchanged;
- exception paths release temporary reservations;
- large conversions and operations do not create unaccounted internal list copies;
- all existing numerical results and operation ordering remain unchanged.

### Concurrency and adversarial cases
- simultaneous allocate/release loops preserve non-negative counters;
- allocation failures injected at each construction stage roll back cleanly;
- shape/byte arithmetic overflow is rejected before reservation;
- budget exhaustion is deterministic and does not partially publish tensors or gradients.

## 8. Current prototype implementation boundary

`prototypes/rid_v3/memory.py` provides an explicit `MemoryBudget`, shared-limit accounting across persistent/autodiff/temporary/pending categories, atomic reservation, commit, rollback, idempotent release, and synchronized snapshots. Reservation construction is factory-controlled; token accounting fields cannot be reassigned through ordinary attribute writes; the `MemoryBudget` limit, lock, and accounting-map references are fixed after initialization; context rollback is atomic relative to commit. `tests/rid_v3/test_memory_budget.py` covers limit boundaries, category accounting, exception rollback, factory-only construction, field immutability, token lifecycle, cross-budget misuse, concurrent reservations, and commit/release/context-exit races.

`TensorEngine(memory_limit_bytes)` now owns a budget and constructs tensors through `engine.tensor(...)`. Its budget and autograd lock references are fixed at construction, and the tensor allocation owner refuses ordinary reassignment of its storage, engine, or reservation fields, preventing accidental detachment from the accounting owner. Engine-owned tensor storage reserves its float64 payload before consuming caller values, commits the reservation only after successful construction, and retains the reservation for the storage owner's lifetime. Copies and native operations preserve engine ownership; combining tensors from different engines is rejected. Backward-created gradient tensors are charged to the autodiff category, and failed gradient construction explicitly clears unpublished gradient tensors so their reservations are released without waiting for traceback collection. The binary64 storage representation is checked before payload allocation.

Native forward operations and VJP closures read saved operands directly from parent tensor storage rather than retaining detached full-tensor operand copies. The division VJP computes the denominator derivative using exponent-scaled float64 arithmetic for finite inputs, avoiding intermediate overflow/underflow when the final derivative is representable. Reverse-mode backward now uses internal packed `array('d')` workspaces for its seed, VJP contribution buffers, and accumulated numeric gradients. Each workspace reserves its exact logical float64 payload from the same engine budget in the temporary category before consuming values or allocating the payload, then releases that reservation when the workspace is reclaimed. These temporary charges coexist with persistent tensor and autodiff-gradient charges during backward. Workspaces expose an idempotent explicit release operation that clears the packed payload before releasing its reservation. Their engine, packed payload reference, reservation token, and release state also reject ordinary field reassignment, so accidental mutation cannot silently detach a live scratch buffer from its charge. VJP results contain one slot per parent. A non-differentiable parent must return `None`, avoiding an unused buffer allocation. Every differentiable parent must receive a fresh, distinct workspace that does not alias any currently live accumulated gradient buffer. This prevents cross-parent or upstream aliasing and premature release. Backward uses a `finally` path to release its seed, accumulated buffers, and any partially processed VJP results on both success and failure; paired and multi-buffer VJPs release earlier allocations if a later allocation fails. This cleanup does not rely on garbage collection timing, including when callers retain exception tracebacks. `MemoryBudget.snapshot()` now reports a monotonic `peak_reserved_bytes` high-water mark across pending and committed reservations, enabling repeatable measurements of the peak engine-managed logical payload reservation for benchmark workloads. This is a reservation-accounting high-water mark, not a process RSS measurement and not a count of allocator/header/object overhead.

Autograd registry access now has an explicit synchronization contract. Each `TensorEngine` owns a reentrant lock that serializes graph recording, backward passes, gradient reads, and gradient clearing for tensors owned by that engine. A module-level registry lock protects custom weak-key maps and their garbage-collection cleanup callbacks against concurrent access across different engines. Independent engines can therefore execute their graph work concurrently while registry container operations remain synchronized. Legacy tensors constructed without an engine use a shared fallback lock. This is correctness-oriented synchronization; it does not claim lock-free or parallel execution within one engine.

This integration remains deliberately partial. The legacy `Tensor.from_flat(...)` path without an explicit engine remains unbudgeted. Python object overhead and allocator capacity/header overhead are excluded; graph traversal's `order`, `stack`, `visited`, dictionaries, node objects, and other Python runtime bookkeeping are not charged. Public detached-list conversions remain caller-owned and outside the engine budget. The budget does not measure process RSS or total process memory. Callers only receive aggregate payload accounting when they construct tensors through one explicit `TensorEngine`; do not claim a total-process-memory guarantee or that the complete resource gate is closed.

## 9. Phase exit evidence

The memory gate is not closed by this document. Closure requires:

1. An independently reviewed resource policy and accounting boundary.
2. An implementation with auditable reservation ownership and failure cleanup.
3. Tests for the invariants above, including concurrency and failure injection.
4. Measurements showing peak engine-managed allocations for representative tensor and autodiff workloads.
5. Documentation that clearly distinguishes managed allocation accounting from process RSS.

Until then, the current per-tensor ceiling remains a local guard only, and aggregate memory safety remains an open Phase 0 gate.
