# RID v3 Numerical Semantics — Typed CPU Reference Contract

**Status:** Implemented research-prototype contract; subject to review and CI evidence  
**Scope:** CPU tensors using RID-owned `BOOL`, `INT32`, `INT64`, `FLOAT32`, and `FLOAT64` storage, plus validated read-only strided views.  
**Applies to:** `prototypes/rid_v3/tensor.py`, `dtype.py`, `kernels.py`, `ops.py`, and `linalg.py`

## 1. Supported values and conversion

- `BOOL` stores exact Python `bool` values; integer and floating dtypes reject booleans rather than treating them as numbers.
- `INT32` and `INT64` accept exact Python integers and reject values outside their signed storage ranges with `OverflowError`.
- `FLOAT32` and `FLOAT64` accept exact Python integers or floats. Float32 values are rounded to binary32 on storage; float64 values use Python binary64 scalars.
- Float32 conversion follows binary32 rounding, including overflow to signed infinity and underflow to zero or subnormal values. Float64 arithmetic follows Python's binary64 behavior.
- NaN and positive/negative infinity are accepted by floating dtypes and preserved through storage conversion; NaN payload-bit preservation is not promised.
- The prototype caps rank at 64 and a single tensor allocation at 256 MiB. Exceeding either limit fails before consuming the value iterable. This is an explicit prototype policy, not a process-wide memory guarantee.

## 2. Arithmetic and rounding

Elementwise results use the dtype selected by RID's promotion rules. Identical floating dtypes are preserved for elementwise operations; mixed integer/floating operations promote according to `promote_types`. In particular, `INT32` with `FLOAT32` promotes to `FLOAT64` to avoid silently narrowing the integer operand.

Reductions, dot products, and matrix contractions use `accumulation_dtype`: boolean and integer inputs accumulate into checked `INT64`; floating inputs accumulate into `FLOAT64`. Integer results outside the destination range raise `OverflowError` rather than wrapping. Float32 storage conversion rounds to binary32; float64 accumulation uses Python binary64 arithmetic.

- Reductions, dot products, and matrix products accumulate in deterministic left-to-right order.
- No compensated summation, parallel reduction, reassociation, or fused multiply-add is promised by the reference backend.
- Floating operations are evaluated with Python binary64 scalar arithmetic (and Python binary64 `math` functions for elementary operations); the result is then converted to the selected output dtype. `FLOAT32` therefore specifies binary32 storage and result conversion, not a promise of per-intermediate hardware binary32 rounding. Overflow, underflow, signed zero, and subnormal behavior follow that evaluation-plus-conversion sequence.
- NaN and infinity propagate according to the corresponding scalar arithmetic behavior; NaN payload-bit preservation is not promised.

The accumulation rule is intentionally simple and reproducible, not maximally accurate. For example, left-to-right float64 accumulation of `[1e16, 1.0, -1e16]` produces `0.0`; it is not replaced by a compensated or exact sum.

## 3. Elementwise operations

`add`, `subtract`, `multiply`, and `divide` support right-aligned NumPy-style shape broadcasting. Each result is newly allocated; operands are never mutated. Incompatible dimensions raise `ValueError`. Zero-length dimensions follow the standard rule that a dimension of one can expand to zero.

`negate` accepts one tensor and allocates a new result with the same shape.

Division by either positive or negative zero raises `ZeroDivisionError`. This is an intentional RID API rule rather than propagation of an infinity or NaN result for a zero divisor. Other non-finite inputs follow the scalar arithmetic used by the operation; results are then converted to the selected output dtype.

Shape mismatch raises `ValueError`; a non-tensor argument raises `TypeError`.

## 4. Reductions

`sum(tensor, axis=None, keepdims=False)` and `mean(...)` support either all elements or exactly one integer axis. Negative axes are normalized from the end. Boolean axes are invalid. Axis tuples are not supported yet.

- With `axis=None`, `sum` returns a scalar; `mean` returns a scalar.
- With one axis, that axis is removed unless `keepdims=True`, in which case its output dimension is one.
- `keepdims` must be an actual boolean.
- Empty sum groups return the additive identity: integer `0` for boolean/integer accumulation and floating `0.0` for floating accumulation.
- Mean of an empty group raises `ValueError`.
- If the output itself has zero elements, the empty output is valid because there are no reduction groups to evaluate.
- Accumulation is sequential and left-to-right: integer and boolean inputs use Python integer accumulation before checked `INT64` materialization, while floating inputs accumulate in Python binary64. Mean divides the accumulated result by the group's element count and returns `FLOAT64`.

Out-of-range axes raise `ValueError`; non-integer axes raise `TypeError`.

## 5. Vector dot and matrix multiplication

`dot(left, right)` accepts equal-length rank-one tensors and returns a rank-zero scalar. An empty vector dot product is zero in its accumulation dtype. Products are accumulated sequentially using RID's dtype-specific accumulation rules.

`ops.matmul(left, right)` accepts rank-two tensors only and requires matching inner dimensions. It returns shape `(rows, columns)`; a zero contraction dimension produces an all-zero output. The separate `linalg.matmul` entry point (exported as `batched_matmul` by the package facade) accepts vectors, matrices, and batches with NumPy-style right-aligned broadcasting of batch dimensions. Its shape rules are `(K,) @ (K,) -> ()`, `(K,) @ (..., K, N) -> (..., N)`, `(..., M, K) @ (K,) -> (..., M)`, and `(..., M, K) @ (..., K, N) -> broadcast(...), M, N`. Scalar operands are rejected; contraction dimensions must match. Zero-sized batch, row, column, and contraction dimensions are supported. Both paths preserve logical tensor indexing for non-contiguous and negative-stride views. Both use checked output conversion; floating contractions accumulate into `FLOAT64`, while boolean and integer contractions accumulate into checked `INT64`.

## 6. Autograd contract in the initial prototype

Reverse-mode differentiation records vector-Jacobian products for add, subtract, multiply, divide, negate, exp, log, sqrt, sum, mean, dot, matrix multiplication, tensor copy, shape transformations, materialized broadcasting, slicing, gather, and supported read-only views. Only first-order gradients are supported.

- Differentiation is opt-in through immutable `requires_grad=True` at tensor construction.
- A scalar output may call `backward()` with an implicit seed of one.
- A non-scalar output requires an explicit gradient tensor of exactly matching shape.
- Gradients accumulate across backward calls; `zero_grad()` clears a tensor's accumulated gradient.
- Graphs are released after backward by default. `retain_graph=True` preserves the graph for another backward pass and allows extending it with downstream operations before a later releasing backward pass.
- Backward computes all VJPs and allocates every replacement gradient tensor before committing the gradient registry. A VJP exception, malformed VJP result, or gradient allocation failure must leave gradient buffers and graph lifecycle state unchanged.
- Reusing a graph after it has been released raises `RuntimeError`.
- Tensors are immutable in this prototype, so in-place mutation/version counters are not yet part of the supported API.
- Forward-mode JVP is implemented as a separate analytic graph traversal for the currently supported elementwise, elementary, reduction, dot/matmul, shape-transform, broadcast, indexing, gather, copy, and read-only-view operations. It does not reuse VJPs or finite differences.
- `jvp(output, primals, tangents)` accepts equal-length tuples of primal and tangent tensors. Each tangent must match its primal shape and engine. The operation graph must have been recorded through at least one contributing primal with `requires_grad=True`; tangents may also be supplied for non-differentiable constants in that recorded graph. An unrecorded operation graph is rejected.
- JVP results are returned as a new tensor and do not mutate gradients or consume the reverse-mode graph. The graph's existing reverse-mode lifecycle rules still apply.
- Higher-order derivatives, custom VJPs, sparse gradients, writable views, in-place mutation, and gradient checkpointing are unsupported.

The implementation is an initial research prototype. Analytic fixtures, JVP–VJP adjoint-identity checks, and independent finite-difference checks are required before treating each derivative rule as validated. The adjoint identity is a cross-check between independently implemented forward- and reverse-mode paths; it is not a proof of either implementation.

## 7. Independent verification

Tests use hand-derived fixtures and Python-standard-library exact rational references (`fractions.Fraction`) for selected dot and sum workloads. Randomized inputs use fixed seeds. Gradient tests compare analytic results to hand-derived values and finite differences on smooth functions. These references do not import NumPy, PyTorch, TensorFlow, JAX, or SciPy.


## 8. Shape transformations, indexing, and views

The CPU reference prototype provides `reshape`, `flatten`, `permute`, `transpose`, `squeeze`, and `unsqueeze`. These return independent owning tensors and preserve logical row-major value order. Their reverse-mode rules reshape or inverse-permute upstream gradients.

Basic integer/slice indexing is exposed through `tensor[key]` and the explicit `slice_tensor(tensor, key)` operation. It supports integer indices, Python slices (including negative steps), omitted trailing axes, and one ellipsis. It rejects new-axis and advanced indexing. `gather(tensor, indices, axis)` selects explicit integer positions along one axis; repeated indices are supported and their reverse-mode contributions are scatter-added.

`broadcast_to` materializes a right-aligned broadcast as an independent tensor. Elementwise binary operations use the same broadcast rules automatically. Reverse-mode differentiation sums expanded contributions back into each original operand shape.

### 8.1 Read-only strided views

`Tensor._from_view` is an internal descriptor constructor. It retains the exact `_TensorAllocation` object that owns the backing storage, validates shape/stride rank and integer types, and proves the minimum and maximum reachable storage offsets are within the retained allocation. Empty views use a bounded boundary offset. Signed strides and zero strides are permitted for read-only descriptors.

Public prototype operations `permute_view`, `slice_view`, and `broadcast_to_view` create read-only aliases. They do not expose writable storage or in-place mutation. A view remains valid after the original Tensor descriptor is collected because it retains the allocation owner directly. `Tensor._read_flat`, `at`, `item`, `to_flat_list`, and `copy` operate in logical row-major order, independent of physical strides and storage offset. The `is_contiguous` property reports whether a descriptor is logically contiguous; empty tensors are treated as contiguous.

All view-producing operations record VJPs back to the source tensor. Slice and gather VJPs scatter-add into source positions; broadcast VJPs sum over expanded axes; permutation VJPs apply the inverse permutation.

Writable views, in-place mutation, overlapping writable storage, alias version counters, and storage-sharing reshape views remain unsupported. These require a separate mutation and aliasing contract and must not be inferred from the read-only view implementation.

## 9. Elementary functions and domain rules

The initial elementary set includes `exp`, `log`, and `sqrt`.

- `exp`, `log`, and `sqrt` evaluate through Python's binary64 `math` functions, then convert to the selected output dtype (`FLOAT32` remains `FLOAT32`; discrete inputs produce `FLOAT64`). Finite positive `exp` overflow is converted to positive infinity by the RID operation.
- `log` rejects zero and negative values with `ValueError`.
- `sqrt` rejects negative values with `ValueError`.
- The derivative of `sqrt` at exactly zero is undefined. Both JVP and VJP evaluation raise `ValueError` when a tangent or cotangent is propagated through that point; reverse-mode backward remains atomic if that VJP fails.
- NaN and infinity behavior follows the corresponding Python binary64 elementary function where defined, followed by the selected output dtype's storage conversion.

Comparison operations are not yet implemented. The `BOOL` tensor dtype is supported for construction, storage, serialization, and the documented boolean/integer arithmetic promotion rules.

## 10. Current explicit limitations

The reference tensor engine remains CPU-only and supports the five dtypes listed in Section 1. It has no writable views or in-place mutation, arbitrary advanced indexing, comparison operations, convolution, normalization, fused kernels, non-CPU device backends, or higher-order AD. Rank-generalized batched matrix multiplication is implemented by `linalg.matmul` as described in Section 5. Forward-mode JVP is present for the operation set enumerated in Section 6; unsupported or unrecorded operations must still be treated as unavailable.