# RID v3 scalar dtype contract

**Status:** implementation foundation, stage 1 (dtype metadata and scalar conversion).

## Supported scalar types

| RID dtype | Representation | Bytes | Semantics |
|---|---:|---:|---|
| bool | unsigned byte, canonical 0/1 | 1 | discrete |
| int32 | signed 32-bit | 4 | checked, no wrapping |
| int64 | signed 64-bit | 8 | checked, no wrapping |
| float32 | IEEE-754 binary32 | 4 | IEEE rounding and non-finite values |
| float64 | IEEE-754 binary64 | 8 | Python binary64 values |

Packed-array widths are validated at runtime. Unsupported host representations fail closed. Tensor memory accounting must use the selected dtype width rather than a fixed eight-byte assumption.

## Scalar construction and conversion

- bool accepts only Python bool; integer 0/1 coercion is not implicit.
- int32/int64 accept Python int but reject bool; out-of-range values raise OverflowError, never wrap.
- float32/float64 accept Python int and float, but reject bool and strings.
- float32 conversion rounds through IEEE binary32; subnormal underflow, signed zero, NaN and infinities follow binary32 conversion. Finite magnitudes beyond the binary32 range become signed infinity.
- float64 conversion uses Python binary64; integer-to-float conversion overflow is explicit.

## Promotion

- Same dtype remains unchanged.
- bool mixed with an integer promotes to that integer dtype.
- int32 + int64 promotes to int64.
- bool + float32 promotes to float32.
- integer + float32 promotes to float64 (int64 values beyond 2^53 may still round; float64 is the widest available floating type).
- Any operation involving float64 promotes to float64.
- float32 + float32 remains float32.

Integer true-division result typing and per-operation overflow policy are finalized with arithmetic-kernel integration.

## Accumulation and gradients

- bool, int32 and int64 reductions accumulate in int64 with checked overflow.
- float32 and float64 reductions accumulate in float64.
- Gradients are defined only for floating tensors. Gradient workspaces and accumulated leaf gradients use float64, including for float32 primal tensors.
- Discrete tensors cannot set requires_grad=True.

## Implementation staging

**Stage 1 — complete:** dtype descriptors, ABI checks, checked scalar conversion, promotion and accumulation/gradient dtype policies.

**Stage 2 — in progress:** owning tensor construction now accepts all five dtypes; packed storage uses the selected native array representation; tensor metadata and copies preserve dtype; engine memory reservations count exactly `numel * itemsize`; views retain their owner's dtype; discrete tensors cannot require gradients.

**Not yet complete:** arithmetic and reduction kernels still use the existing float64 computation path and generally produce float64 outputs. Dtype-aware promotion, checked integer arithmetic, reduction accumulation, serialization dtype tags, and broader autograd dtype rules are separate follow-on work. Do not infer full end-to-end dtype support from the storage milestone.
