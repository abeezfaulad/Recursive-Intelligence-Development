# RID v3 Numerical Semantics — CPU float64 Reference Contract

**Status:** Implemented prototype contract; subject to review and CI evidence  
**Scope:** Dense, owning, contiguous CPU tensors using verified IEEE-754 binary64 storage  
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

`add`, `subtract`, `multiply`, and `divide` require two tensors with exactly equal shapes. Broadcasting is not implemented. They allocate a new result and do not mutate either input.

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

`matmul(left, right)` accepts rank-two tensors only and requires matching inner dimensions. It returns shape `(rows, columns)`. An inner dimension of zero produces an all-zero output. No vector promotion, batch dimensions, broadcasting, or fused kernels are supported.

## 6. Autograd contract in the initial prototype

Reverse-mode differentiation records vector-Jacobian products for add, subtract, multiply, divide, negate, sum, mean, dot, matrix multiplication, and tensor copy. Only first-order gradients are supported.

- Differentiation is opt-in through immutable `requires_grad=True` at tensor construction.
- A scalar output may call `backward()` with an implicit seed of one.
- A non-scalar output requires an explicit gradient tensor of exactly matching shape.
- Gradients accumulate across backward calls; `zero_grad()` clears a tensor's accumulated gradient.
- Graphs are released after backward by default. `retain_graph=True` preserves the graph for another backward pass and allows extending it with downstream operations before a later releasing backward pass.
- Backward computes all VJPs and allocates every replacement gradient tensor before committing the gradient registry. A VJP exception, malformed VJP result, or gradient allocation failure must leave gradient buffers and graph lifecycle state unchanged.
- Reusing a graph after it has been released raises `RuntimeError`.
- Tensors are immutable in this prototype, so in-place mutation/version counters are not yet part of the supported API.
- Higher-order derivatives, forward-mode AD, custom VJPs, sparse gradients, and gradient checkpointing are unsupported.

The implementation is an initial research prototype. Analytic fixtures and finite-difference checks are required before treating each derivative rule as validated.

## 7. Independent verification

Tests use hand-derived fixtures and Python-standard-library exact rational references (`fractions.Fraction`) for selected dot and sum workloads. Randomized inputs use fixed seeds. Gradient tests compare analytic results to hand-derived values and finite differences on smooth functions. These references do not import NumPy, PyTorch, TensorFlow, JAX, or SciPy.


## 8. Copy-based shape transformations

The CPU reference prototype provides `reshape`, `flatten`, `permute`, `transpose`, `squeeze`, and `unsqueeze`. These operations return independent owning tensors; they do not create aliases or views. Logical values are copied in row-major order. Axis and permutation arguments are checked, including rejection of booleans as integer axes. Empty tensors and scalar tensors follow the explicit shape rules exercised by the test suite.

All six operations preserve `requires_grad` and record first-order reverse-mode rules. Reshape-like operations preserve the flattened upstream gradient order. Permutation and transpose apply the inverse permutation to the upstream gradient. This is a deliberately conservative copy-based contract: view semantics, storage offsets, arbitrary strides, slicing, broadcasting, and mutation remain unsupported.
