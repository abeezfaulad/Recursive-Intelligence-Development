# ADR-0001: Initial CPU Tensor Storage Strategy

- **Status:** Accepted for the Phase 0 CPU tensor prototype; not a permanent backend commitment
- **Date:** 2026-12-13
- **Scope:** RID v3 Phase 0 tensor storage only
- **Related:** `MASTER_ARCHITECTURE.md`, `PHASE_0_FOUNDATIONS.md`

## 1. Context

RID v3 requires a RID-owned tensor representation and CPU execution path. The core must not require NumPy, PyTorch, TensorFlow, JAX, or an external automatic-differentiation runtime. This ADR evaluates the first storage substrate; it does not select a permanent backend or promise performance.

The first implementation should optimize for transparent semantics, testability, safe ownership, and a small implementation surface. Native acceleration is a separate decision and must be justified by measured bottlenecks.

## 2. Decision under consideration

Build a storage-prototype comparison before accepting a production storage backend. The prototype will compare:

1. **Python `array.array`** with an explicit dtype-to-typecode mapping.
2. **Owned `bytearray` storage** with explicit `struct` packing/unpacking.
3. **Python list storage** as a simple semantic baseline, not presumed suitable for the final numerical backend.

Do not introduce Rust, C, C++, Cython, or another native extension in this phase. Revisit native storage only after the reference semantics and profiling harness exist.

### Initial hypothesis

`array.array` is the leading candidate for the first contiguous CPU prototype because it owns packed numeric elements and supports the buffer protocol without an external numerical framework. This is a hypothesis, not an accepted performance or portability conclusion. The prototype must test its dtype coverage, conversion behavior, byte order, alignment assumptions, and interoperability constraints.

`bytearray` plus `struct` offers explicit byte-level representation and control over encoding, but element-wise access may be expensive. A Python list is easy to reason about but stores object references and is expected to have materially different memory and numeric semantics. These expectations must be measured rather than treated as results.

## 3. Tensor descriptor contract

The public tensor descriptor should remain independent of the concrete storage implementation. At minimum, specify:

- `dtype`: a RID-owned dtype identifier with defined width, signedness, and floating-point format;
- `shape`: immutable tuple of non-negative dimensions;
- `strides`: immutable element-stride tuple, with rank equal to `shape`;
- `storage_offset`: non-negative element offset from the storage owner's logical start;
- `storage`: private reference to an owned storage object;
- `device`: initially CPU only;
- `requires_grad`: differentiation participation flag, owned by the tensor/autograd contract;
- `version`: mutation version used to detect invalidated saved values;
- `ownership/view` metadata: whether this tensor owns storage or is a view, and the parent/storage relationship needed to keep storage alive.

The descriptor must not expose raw mutable storage as a casual public API. Storage lifetime must be tied to strong ownership references; a view must keep its owner alive.

## 4. Initial supported storage semantics

For the first correctness prototype:

- CPU only.
- Contiguous owning allocations.
- Explicit dtype and checked conversion on construction.
- Scalar tensors and zero-sized dimensions only if their indexing and element-count rules are fully specified and tested.
- Read-only views may be explored after contiguous ownership works.
- No negative strides in the initial public contract.
- No overlapping mutable views.
- No implicit resize of storage while tensors or views reference it.
- No silent dtype reinterpretation.
- No implicit copying when an operation claims to return a view.
- Mutations, if exposed, must be explicit and increment a shared storage/version counter so autograd can detect stale saved values.

The initial prototype may support a narrower documented subset rather than pretending to support arbitrary tensor semantics.

## 5. Storage invariants

For shape (s=(s_0,\ldots,s_{r-1})), the logical element count is the product of dimensions, with the scalar rank-zero case defined as one element. A zero dimension produces zero logical elements.

For a strided view, validate that every reachable logical element maps to a valid storage element. The exact span calculation must handle empty tensors separately and reject invalid descriptors before access. The first prototype may restrict itself to contiguous storage and contiguous layouts to reduce the initial proof surface.

A tensor's shape and strides must not be mutable in place. Storage mutation and metadata mutation are separate concerns.

## 6. Prototype experiment

Implement a small, reproducible benchmark and correctness suite with no third-party numerical dependency.

### Workloads

- allocate and initialize vectors and matrices at several sizes;
- sequential read and write;
- element-wise addition and multiplication;
- scalar fill and copy;
- matrix multiplication using a transparent reference loop;
- conversion from Python sequences and back;
- memory footprint measurement where the platform exposes a reliable method.

Use fixed seeds and report Python version, OS, CPU, dtype, tensor shape, warm-up policy, repetitions, median, dispersion, and peak-memory method. Do not publish a single timing as a general performance claim.

### Correctness cases

- empty, scalar, vector, and matrix shapes;
- positive and negative values for signed dtypes;
- boundary values and overflow behavior;
- integer conversion and floating-point conversion policy;
- NaN and infinity behavior for floating-point dtypes;
- exact round-trip for supported integer values;
- tolerance-based round-trip for floating-point values;
- invalid dtype, shape, and buffer lengths;
- attempted resize while exported views exist, if the candidate exposes such behavior;
- storage lifetime after the original tensor reference is released.

### Acceptance rule

Choose a prototype storage candidate only after recording:
- semantic fit against the tensor contract;
- correctness and edge-case results;
- memory footprint;
- operation timings across representative sizes;
- implementation complexity and maintenance risk;
- portability limitations, including native byte order and platform-specific behavior.

If no candidate meets the contract, keep the storage interface abstract and revise the experiment. Do not hide an unresolved limitation behind a compatibility wrapper.

## 7. Dtype policy is a separate decision

This ADR does not finalize the dtype set or promotion table. The first prototype should begin with the smallest useful set supported consistently by the selected representation. Candidate initial types include signed integer and IEEE-754 floating-point types, but every claimed format must have an explicit width and conversion rule.

Do not assume Python `float` is equivalent to a particular RID dtype. Do not rely on host-native representation without documenting it. Cross-platform serialization must define byte order independently of in-memory storage.

## 8. Autograd and mutation boundary

Storage is a lower-level concern and must not import autograd. Autograd may retain tensor/storage references and version snapshots, but storage must not know about graph nodes.

An in-place mutation that changes a value saved for backward must be detectable. The initial policy should reject unsafe mutation during graph use rather than silently compute gradients from changed values. The exact API and exception type belong in the tensor/autograd contract.

## 9. Consequences and deferred work

This approach delays native optimization and provides a transparent correctness baseline. The selected storage is provisional for the Phase 0 reference tensor prototype; it does not commit the project to a systems language or a permanent optimized backend.

Deferred:
- GPU/device storage;
- multithreaded and parallel kernels;
- SIMD and native extensions;
- pinned or shared memory;
- memory mapping and zero-copy external interop;
- negative-stride and overlapping mutable views;
- sparse, quantized, complex, and mixed-precision formats;
- distributed storage.

Each deferred capability requires its own semantics, tests, and decision record.

## 10. Decision and evidence

The first controlled comparison is recorded in [STORAGE_EXPERIMENT_RESULTS.md](../STORAGE_EXPERIMENT_RESULTS.md), with the machine-readable artifact attached to [GitHub Actions run 49068999191](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49068999191).

For the next Phase 0 CPU tensor prototype, select `array.array('d')` as the provisional reference storage. It provides contiguous typed storage and the standard-library buffer protocol while using about one quarter of the reported memory of the Python-list baseline at one million elements. Its pure-Python elementwise loop was modestly slower than the list baseline; this ADR does not claim a speed advantage. The explicit byte-buffer candidate was materially slower for per-element access and arithmetic.

The prototype verifies the host binary64 parameters and 8-byte array element size. In-memory representation remains native-endian; portable serialization must be specified independently. The selection is limited to the reference storage layer. It does not preclude later native kernels or a different optimized backend.

## 11. Revisit conditions

Reopen this ADR if:
- the supported dtype set expands beyond the verified binary64 candidate;
- native-kernel integration exposes alignment, ABI, or buffer-lifetime constraints;
- additional supported platforms fail the representation checks;
- profiling shows storage access is a material bottleneck;
- a new candidate demonstrates a better semantic and operational fit under the same conformance suite.

## 12. Exit criteria

The Phase 0 reference-storage decision is **Accepted** based on the reproducible comparison and passing prototype correctness suite. The tensor descriptor and complete tensor implementation still require their own review and tests. No benchmark result alone can waive correctness or memory-safety requirements.
