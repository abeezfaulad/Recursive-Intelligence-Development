# RID v3 Numerical Semantics — CPU float64 Reference Contract

**Status:** Implemented prototype contract; subject to review and CI evidence  
**Scope:** CPU float64 owning tensors plus validated read-only strided views using verified IEEE-754 binary64 storage  
**Applies to:** `prototypes/rid_v3/tensor.py` and `prototypes/rid_v3/ops.py`

## 1. Supported values and conversion

- The only current dtype is RID `float64`, backed by an 8-byte `array('d')` after runtime verification of binary64 parameters.
- Tensor construction accepts exact built-in Python `int` and `float` values only.
- `bool`, strings, bytes, complex values, Decimal-like values, and arbitrary user-defined numeric coercion are rejected.
- An integer that cannot convert to a finite Python binary64 value raises `OverflowError`.
- NaN and positive/negative infinity are accepted and preserved as values.
- The prototype caps rank at 64 and a single tensor allocation at 256 MiB (33,554,432 float64 elements). Exceeding either limit fails before consuming the value iterable. This is an explicit prototype policy, not a process-wide memory guarantee.

## 2. Arithmetic and rounding

All current operations use Python binary64 scalar arithmetic and store each result as float64. The reference implementation is deterministic for a fixed input sequence and execution environment.

- Each multiplication is rounded to binary64 before a subsequent addition.
- Reductions, dot products, and matrix products accumulate in deterministic left-to-right order.
- No compensated summation, parallel reduction, reassociation, or fused multiply-add is performed.
- Overflow during floating-point arithmetic follows binary64 non-finite result behavior; it is not silently clamped.
- Underflow follows binary64 rounding, including subnormal values where supported.
- NaN and infinity propagate according to the host's verified binary64 arithmetic behavior.
- This contract does not promise preservation of NaN payload bits.

The accumulation rule is intentionally simple and reproducible, not maximally accurate. For example, left-to-right accumulation of `[1e16, 1.0, -1e16]` produces `0.0`; it is not replaced by a compensated or exact sum.

## 3. Elementwise operations

`add`, `subtract`, `multiply`, and `divide` support right-aligned NumPy-style shape broadcasting. Each result is newly allocated; operands are never mutated. Incompatible dimensions raise `ValueError`. Zero-length dimensions follow the standard rule that a dimension of one can expand to zero.

`negate` accepts one tensor and allocates a new result with the same shape.

Division by either positive or negative zero raises `ZeroDivisionError`. This is an intentional RID API rule rather than propagation of an infinity or NaN result for a zero divisor. Other non-finite inputs follow binary64 arithmetic.

Shape mismatch raises `ValueError`; a non-tensor argument raises `TypeError`.

## 4. Reductions

`sum(tensor, axis=None, keepdims=False)` and `mean(...)` support either all elements or exactly one integer axis. Negative axes are normalized from the end. Boolean axes are invalid. Axis tuples are not supported yet.

- With `axis=None`, `sum` returns a scalar; `mean` returns a scalar.
- With one axis, that axis is removed unless `keepdims=True`, in which case its output dimension is one.
- `keepdims` must be an actual boolean.
- Empty sum groups return the additive identity `0.0`.
- Mean of an empty group raises `ValueError`.
- If the output itself has zero elements, the empty output is valid because there are no reduction groups to evaluate.
- Accumulation is sequential left-to-right binary64; mean divides the accumulated result by the group's element count.

Out-of-range axes raise `ValueError`; non-integer axes raise `TypeError`.

## 5. Vector dot and matrix multiplication

`dot(left, right)` accepts equal-length rank-one tensors and returns a rank-zero scalar. An empty vector dot product is `0.0`. Products are rounded before sequential accumulation.

`ops.matmul(left, right)` accepts rank-two tensors only and requires matching inner dimensions. It returns shape `(rows, columns)`; a zero contraction dimension produces an all-zero output. The separate `linalg.matmul` entry point (exported as `batched_matmul` by the package facade) accepts vectors, matrices, and batches with NumPy-style right-aligned broadcasting of batch dimensions. Its shape rules are `(K,) @ (K,) -> ()`, `(K,) @ (..., K, N) -> (..., N)`, `(..., M, K) @ (K,) -> (..., M)`, and `(..., M, K) @ (..., K, N) -> broadcast(...), M, N`. Scalar operands are rejected; contraction dimensions must match. Zero-sized batch, row, column, and contraction dimensions are supported. Both paths preserve logical tensor indexing for non-contiguous and negative-stride views; the generalized path uses checked result conversion under RID dtype promotion.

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

- `exp` follows binary64 behavior; positive overflow produces positive infinity.
- `log` rejects zero and negative values with `ValueError`.
- `sqrt` rejects negative values with `ValueError`.
- The derivative of `sqrt` at exactly zero is undefined. Both JVP and VJP evaluation raise `ValueError` when a tangent or cotangent is propagated through that point; reverse-mode backward remains atomic if that VJP fails.
- NaN and infinity behavior follows the corresponding Python binary64 elementary function where defined.

Comparison operations and a boolean tensor dtype are not yet implemented. The float64 dtype is not used to disguise boolean results.

## 10. Current explicit limitations

The reference tensor engine remains CPU-only and float64-only. It has no writable views or in-place mutation, arbitrary advanced indexing, comparison/boolean dtype, batch matrix multiplication, convolution, normalization, fused kernels, device backends, or higher-order AD. Forward-mode JVP is now present for the operation set enumerated in Section 6; unsupported or unrecorded operations must still be treated as unavailable.