# RID v3 scalar dtype contract

**Status:** typed CPU storage, reference operations and initial CPU kernel dispatch implemented; validation is in progress.

## Supported scalar types

| RID dtype | Representation | Bytes | Semantics |
|---|---:|---:|---|
| bool | canonical unsigned byte (0/1) | 1 | discrete |
| int32 | signed 32-bit | 4 | checked, no wrapping |
| int64 | signed 64-bit | 8 | checked, no wrapping |
| float32 | IEEE-754 binary32 | 4 | IEEE rounding and non-finite values |
| float64 | IEEE-754 binary64 | 8 | Python binary64 values |

Packed-array widths are validated at runtime. Unsupported host representations fail closed. Owning allocations reserve exactly `numel * itemsize` bytes. Views share their owner's allocation and dtype.

## Scalar construction and conversion

- bool accepts only Python bool; integer 0/1 coercion is not implicit.
- int32/int64 accept Python int but reject bool; out-of-range values raise OverflowError, never wrap.
- float32/float64 accept Python int and float, but reject bool and strings.
- float32 conversion rounds through IEEE binary32; signed zero, subnormals, NaN, infinities and overflow follow binary32 conversion.
- float64 conversion uses Python binary64; integer-to-float conversion overflow is explicit.

## Arithmetic promotion

- Same floating or integer dtype remains unchanged.
- bool arithmetic promotes to int64, preventing boolean result truncation.
- int32 mixed with int64 promotes to int64.
- float32 mixed with bool or float32 remains float32.
- Any integer mixed with float32 promotes to float64, avoiding silent loss of integer precision through binary32.
- Any operation involving float64 promotes to float64.
- True division of two discrete tensors produces float64.
- Integer result writes are range-checked and raise OverflowError; integer arithmetic never wraps.

## Accumulation and gradients

- bool, int32 and int64 reductions, dot products and matrix products accumulate in Python integer precision and materialize checked int64 outputs.
- float32 and float64 reductions and contractions accumulate in float64. Float32 elementwise results remain float32 when promotion selects float32.
- Mean and transcendental operations on discrete inputs produce float64; float32 transcendental operations produce float32.
- Gradients are defined only for floating tensors. Gradient workspaces and accumulated leaf gradients use float64, including for float32 primal tensors.
- Discrete tensors cannot set requires_grad=True.

## Tensor transformations

Reshape, flatten, permute, transpose, squeeze, unsqueeze, materialized broadcasting, slicing, gathering, and strided views preserve the source dtype. Copies preserve dtype and allocate a new payload; views retain the original allocation.

## Serialization

RIDT v2 stores dtype-tagged, fixed-width little-endian payloads for all five dtypes. Bool payload bytes are canonicalized to 0/1. The decoder continues to accept legacy RIDT v1 float64 streams. Shape, byte length, resource limits, dtype IDs, reserved flags and malformed bool payloads are validated before constructing the owning tensor.

## Remaining validation boundary

This is the typed CPU reference tensor layer, not yet a claim of a completed accelerated runtime. The independent conformance suite and all repository CI workflows must pass before this milestone is accepted. GPU/device kernels, vectorized execution, kernel fusion and performance tuning remain separate milestones. No external numerical or autodiff runtime is required.


## CPU kernel execution boundary

Elementwise operations dispatch through `prototypes.rid_v3.kernels`. The initial
`rid-cpu-reference` backend is deterministic, dependency-free, supports all
five RID scalar dtypes, and reads arbitrary validated tensor strides in logical
element order. Kernel outputs still pass through the Tensor constructor, so
dtype conversion, overflow checks, memory reservations and allocation limits
remain enforced by the tensor owner. The backend contract is intentionally small and exposes binary/unary scalar
iteration, grouped sum reduction, ordered contractions, dot, and rank-two
matmul, together with explicit device capabilities. The separate generalized
`linalg.matmul` path implements vector promotion and right-aligned batch
broadcasting while using RID-owned contraction and tensor semantics. No
accelerated backend is claimed or selected implicitly; unsupported devices
fail closed.


## Reduction and contraction kernel boundary

The reference CPU backend also exposes deterministic entry points for grouped
sum reductions, vector dot products, and rank-two matrix multiplication. The
separate `linalg.matmul` operation generalizes matrix multiplication to vector
promotion and broadcasted batch dimensions.
Reduction groups are sequences of logical flat indices; the backend preserves
the supplied group and element order and validates every index. Dot and matrix
kernels read through the tensor's logical flat accessor, so non-contiguous
views retain correct semantics. Public operations continue to own shape
validation, output dtype selection, checked tensor materialization, and
autodiff rules. The backend computes primal values only; JVP/VJP workspaces
remain in the operation/autodiff layer. Batched matmul in the separate
linalg.py module also uses the generic ordered-pair contraction kernel for its primal values.


## Contiguous CPU fast path and benchmark

For contiguous operands, the reference CPU backend iterates the owning packed
array directly from the view's storage offset. This avoids repeated logical
flat-index decoding (coordinate division and stride accumulation) for each
element. Bool payload bytes are converted back to Python bool values at the
kernel boundary. Non-contiguous and strided views retain the validated logical
index path, so the optimization does not change their semantics.

The microbenchmark harness at
`benchmarks/rid_v3/benchmark_cpu_kernels.py` compares dispatched contiguous
unary/binary kernels with independent scalar-reference loops, checks exact
output parity before timing, and reports environment details plus median/min/max
wall time. Run it from the repository root:

```bash
python -m benchmarks.rid_v3.benchmark_cpu_kernels --sizes 4096 65536 --warmups 2 --repetitions 7
```

Benchmark numbers are machine- and interpreter-dependent. No speedup claim is
made until measurements are collected on a named target environment. This
optimization is a Python-level contiguous fast path, not SIMD or native-code
vectorization.


## Reduction and dot-product fast paths

Contiguous full reductions and contiguous last-axis reductions pass ascending
logical index ranges to the CPU backend. The backend reads those ranges directly
from packed storage at the tensor's storage offset. Contiguous dot products use
the same direct-span strategy. Accumulation remains explicitly left-to-right;
these paths do not use pairwise, compensated, or parallel summation. Arbitrary
strides and non-contiguous views continue through the logical-index fallback.

The benchmark harness measures full reduction, dot-product, and small square
rank-two matmul dispatch against independent scalar loops and verifies exact
result parity before timing. Matrix cases use 8x8, 16x16, and 32x32 inputs.
It does not imply that the reference backend is SIMD-accelerated or that all
shapes benefit equally.
