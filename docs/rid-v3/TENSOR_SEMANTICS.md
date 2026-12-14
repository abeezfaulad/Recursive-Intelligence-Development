# RID v3 Tensor Semantics — Initial Contract

- **Status:** Initial implemented prototype contract; pending review and full Phase 0 gates
- **Scope:** CPU, dense, contiguous owning tensors
- **Normative language:** "MUST", "MUST NOT", and "SHOULD" express requirements for a future implementation, not existing RIDPy 2.0.0 behavior.

## 1. Purpose and boundary

This document defines the minimum semantic contract that a RID-owned tensor implementation must satisfy before optimization. It intentionally defines a narrow first release: dense CPU tensors with contiguous owning storage. Views, broadcasting, in-place mutation, devices, sparse layouts, and autodiff integration are separate extensions.

The contract is independent of the storage candidate in ADR-0001. No storage representation is selected here.

## 2. Tensor value model

A tensor is a typed, shaped sequence of scalar values. Its public logical value is determined by:
- a RID dtype;
- an immutable shape tuple;
- an immutable layout descriptor;
- a reference to an owned storage allocation;
- a storage offset measured in elements;
- a CPU device identifier in this phase.

The tensor descriptor MUST NOT expose a mutable reference to the underlying storage buffer. Public access must go through checked operations.

### 2.1 Shape and rank

A shape is a tuple of zero or more non-negative integers. Boolean values are not valid dimensions, even though Python treats `bool` as a subclass of `int`.

- Rank is the number of shape dimensions.
- A rank-zero tensor is a scalar and contains exactly one logical element.
- If any dimension is zero, the tensor contains zero logical elements.
- Negative dimensions and non-integral dimensions are invalid.

The element count is:

\[
\operatorname{numel}(s)=
\begin{cases}
1 & \text{if } \operatorname{rank}(s)=0,\\
0 & \text{if any } s_i=0,\\
\prod_i s_i & \text{otherwise.}
\end{cases}
\]

Implementations MUST detect integer-size overflow before allocation or address arithmetic, even if the host language uses arbitrary-precision integers; allocation limits and index widths remain finite.

## 2.2 Initial float64 input conversion policy

The first prototype accepts only exact built-in Python `int` and `float` values as tensor elements. Boolean values are rejected even though `bool` subclasses `int`. Strings, bytes, `Decimal`, complex values, arbitrary objects implementing `__float__`, and third-party scalar types are rejected rather than implicitly coerced. Python integers are converted to binary64; integers outside the representable finite range raise `OverflowError`. NaN and positive/negative infinity are accepted and preserved.

This deliberately narrow policy avoids hidden user-defined conversion behavior and accidental acceptance of textual input. Broader scalar interoperability requires a separately specified conversion protocol.

The constructor consumes no more than `numel + 1` items from an input iterable to detect excess values. It therefore rejects infinite iterables without attempting to exhaust them. A shape/value-count mismatch is reported as receiving at least the number of items consumed.

## 3. Initial layout

The first public tensor implementation supports only contiguous row-major owning allocations.

For a non-empty shape (s=(s_0,\ldots,s_{r-1})), canonical element strides are:

\[
\operatorname{stride}_i=\prod_{j=i+1}^{r-1}s_j,
\]

where an empty product is one. For a scalar, shape and stride tuples are both empty and the storage contains one element. Empty tensors have no reachable element; this prototype assigns an all-zero stride tuple to every empty shape so stride metadata cannot overflow merely because an unreachable suffix product is large.

The logical element at multi-index (i=(i_0,\ldots,i_{r-1})) maps to:

\[
\operatorname{offset}(i)=\operatorname{storage\_offset}
+\sum_{k=0}^{r-1}i_k\operatorname{stride}_k.
\]

For this initial scope, storage offset is zero and the owning allocation length equals `numel`. The general formula is recorded for future views, but arbitrary strided descriptors MUST NOT be publicly constructible yet.

## 4. Storage and ownership invariants

- Every owning tensor has exactly one storage owner.
- Storage lifetime is at least as long as the tensor that owns it.
- Storage cannot be resized after tensor construction.
- Shape, dtype, and layout metadata are immutable after construction.
- A tensor constructed from user-provided values owns its own storage unless an explicit future API says otherwise.
- No implicit aliasing of caller-owned mutable buffers is permitted.
- No mutable views or overlapping aliases are supported in the first implementation.
- Copy operations produce independent storage; they MUST NOT silently return aliases.
- All element access validates index rank and per-axis bounds before touching storage.

The current owner map uses weak descriptor keys and a strong storage value; the descriptor's lifetime therefore governs the allocation lifetime. This is API encapsulation, not a security boundary against hostile Python introspection. The future view model must preserve the storage owner by strong reference and validate the reachable storage span before constructing a view. Negative strides and overlapping mutable views remain excluded until separately specified and tested.

## 5. Dtype contract

A dtype is a RID-owned identifier, not a direct alias for a Python type or a host C type. Each supported dtype must define:
- bit width;
- signedness or floating-point format;
- representable range;
- construction conversion behavior;
- arithmetic result and promotion rules;
- overflow behavior;
- serialization byte order and encoding.

The first implementation supports only RID float64 backed by a verified 8-byte binary64 array. The prototype caps rank at 64 and each allocation at 256 MiB. Conversion and arithmetic rules are specified in [NUMERICAL_SEMANTICS.md](NUMERICAL_SEMANTICS.md). Do not claim float64 merely because Python's `float` is commonly binary64; verify the storage representation used by the candidate. Do not use host-native byte order for portable serialized data.

Implicit narrowing, silent wraparound, and platform-dependent promotion are prohibited unless an explicit dtype rule defines them.

## 6. Mutation and versioning

The current public tensor API is immutable at the value level. There are no in-place mutation APIs or views. If in-place mutation is later introduced, it must:
1. be an explicitly named operation;
2. increment a storage-level mutation version;
3. make all aliases observe the same version;
4. be detectable by autograd for saved values;
5. reject mutations that would invalidate values required by an active backward computation.

Storage must not import or depend on autograd. The autograd layer may snapshot storage versions and retain references to tensors/storage.

## 7. Validation requirements

Construction and access tests must cover:
- scalar, empty, one-dimensional, and multi-dimensional shapes;
- dimensions equal to zero and invalid negative dimensions;
- rank mismatch and out-of-range indices;
- bool dimensions and bool indices;
- integer allocation-size overflow and configured allocation limits;
- dtype conversion boundaries and invalid values;
- copy independence and ownership lifetime;
- no resizing after construction;
- exact integer round trips and tolerance-defined floating-point round trips;
- NaN, positive infinity, and negative infinity where supported.

Every failure must be deterministic and use documented exception types. Validation must happen before allocation when possible.

## 8. Non-goals for this contract

This contract does not define:
- broadcasting or views;
- negative or arbitrary strides;
- overlapping mutable aliases;
- GPU or accelerator devices;
- sparse, quantized, complex, or low-precision dtypes;
- mixed precision;
- kernel fusion, graph compilation, or parallel execution;
- automatic differentiation graph semantics;
- public NumPy/PyTorch interoperability.

Each extension requires a separate semantics proposal and tests. The storage comparison in ADR-0001 informs the backing representation but cannot relax this tensor contract.


## 9. Implemented prototype boundary

The current prototype additionally exposes immutable `requires_grad` metadata and a read-only `grad` property, plus `backward()` and `zero_grad()` entry points backed by the separate RID-owned autograd module. This does not yet make the tensor API stable or complete. See [NUMERICAL_SEMANTICS.md](NUMERICAL_SEMANTICS.md) for the operation and differentiation contracts.
