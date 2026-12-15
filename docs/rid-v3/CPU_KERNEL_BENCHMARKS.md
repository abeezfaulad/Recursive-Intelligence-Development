# RID v3 CPU kernel benchmark record

## Baseline run

Source: GitHub Actions "Standard-library storage comparison" job for PR #250,
with the contiguous elementwise, reduction, dot, and matrix-kernel benchmark
enabled. The job ran on CPython 3.12.16, x86_64, Linux
`7.0.0-1020-azure`, glibc 2.43. Each median below is from two warmups and
seven timed repetitions. Times are medians, not guarantees.

### Contiguous vector kernels

| Operation | Elements | Dispatched median | Scalar `_read_flat` reference | Ratio |
|---|---:|---:|---:|---:|
| Binary | 1,024 | 111.7 µs | 690.9 µs | 6.19× |
| Unary | 1,024 | 66.9 µs | 697.3 µs | 10.43× |
| Sum | 1,024 | 71.8 µs | 352.4 µs | 4.91× |
| Dot | 1,024 | 96.4 µs | 697.8 µs | 7.23× |
| Binary | 8,192 | 933.6 µs | 5,522.8 µs | 5.92× |
| Unary | 8,192 | 547.5 µs | 5,545.5 µs | 10.13× |
| Sum | 8,192 | 528.0 µs | 2,941.7 µs | 5.57× |
| Dot | 8,192 | 738.9 µs | 5,624.3 µs | 7.61× |

### Rank-two matrix multiplication

| Shape | Dispatched median | Scalar `_read_flat` reference | Ratio |
|---|---:|---:|---:|
| 8×8 | 83.9 µs | 383.7 µs | 4.57× |
| 16×16 | 429.8 µs | 2,720.0 µs | 6.33× |
| 32×32 | 3.990 ms | 24.809 ms | 6.22× |

The scalar references intentionally use Tensor's logical flat-index accessor.
These comparisons quantify the benefit of the current contiguous backend path
against that accessor-heavy reference; they are not comparisons against NumPy,
BLAS, native SIMD, or another optimized numerical library. The benchmark used
float64 inputs and exact output parity checks before timing.

## Profiling findings

The 32×32 cProfile run attributes a substantial portion of dispatched
matmul-plus-materialization time to output construction and typed storage
conversion. In the profiled run, `Tensor.from_flat` and `ArrayStorage.__init__`
were prominent cumulative entries. Detached `to_flat_list` export also adds a
separate allocation and traversal. These are distinct costs and should not be
reported as kernel arithmetic time alone.

A 65,536-element storage-construction experiment measured these medians:

| Strategy | Median |
|---|---:|
| Production generator → typed storage | 10.961 ms |
| Intermediate list → typed storage | 11.765 ms |
| Experimental preallocated raw buffer | 10.882 ms |

The raw-buffer experiment was only about 0.7% faster than production in this
single run and does not preserve Tensor allocation reservation/ownership by
itself. It is not adopted. The intermediate list was slower and introduces
additional peak memory. No storage ownership shortcut is justified by this
measurement.

## Follow-up optimization

The contiguous rank-two matmul kernel now accumulates one output row at a time
while traversing each right-hand matrix row contiguously. For each output cell,
the reduction index still advances in ascending order, preserving the
left-to-right floating-point accumulation sequence. Scratch storage is bounded
by the output column count rather than the full output matrix. The strided
fallback remains unchanged.

This follow-up must be rebenchmarked on the latest commit before any new
performance claim is made. Correctness CI and the benchmark job are the
acceptance gates. These results do not establish SIMD/native-code acceleration
or final CPU performance qualification.
