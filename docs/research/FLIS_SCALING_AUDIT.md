# Exact FLIS scaling and Hessian approximation audit

Run the benchmark with:

```bash
rid-flis-scaling --max-interventions 10 --output-dir benchmark-results/flis
```

For (k) candidate interventions, exact finite-set FLIS requires all
(2^k) coalition losses. The benchmark records this count and wall-clock
runtime for a deterministic synthetic objective. It also requests singleton,
pair, and (where available) triple interactions from the second-order
Hessian approximation and checks the observed truncation error against the
routine's deterministic Taylor bound.

The synthetic objective is

[
L(x)=g^\top x+\tfrac12 x^\top Hx+
\beta\sum_{i<j<\ell}x_ix_jx_\ell,
\qquad x\in\{0,1\}^k.
]

The third derivative is constant. A conservative valid Euclidean operator
norm bound is

[
M_3=6|\beta|\binom{k}{3}.
]

The benchmark passes this analytically known bound to
`approximate_flis_from_loss_derivatives`. It does **not** estimate (M_3)
from data and does not claim that this bound applies to a neural network.
For a quadratic objective ((\beta=0)), singleton and pair interactions
are recovered exactly by the Hessian approximation. Triple interactions are
truncated to zero and are covered by the conservative bound.

## Interpretation

- The coalition count is exact and grows exponentially.
- The wall-clock profile is machine-dependent and is an algorithmic
  microbenchmark, not a runtime prediction for model-training callbacks.
- The Hessian routine avoids evaluating all coalitions for requested
  low-order interactions, but its certificate is useful only when the caller
  supplies a valid uniform third-derivative bound over the intervention cube.
- Higher-order interactions are not estimated by the second-order
  approximation; the returned error interval may be wide.
- The benchmark is not evidence of a practical speedup on real neural models.

The CI workflow runs the profile through ten interventions and uploads the
CSV/JSON artifacts. The implementation caps user-requested profiles at sixteen
interventions to bound memory and runtime.


## CI profile result (10 interventions)

The latest downloaded CI artifact (run 47919637387) produced the following machine-specific timings. Every requested approximation interval contained the exact interaction. Earlier CI runs showed different timings, as expected for a shared runner.

| Interventions (k) | Exact coalitions (2^k) | Exact runtime (s) | Maximum observed error | Maximum certified bound |
|---:|---:|---:|---:|---:|
| 1 | 2 | 0.0000337 | 0 | 0 |
| 2 | 4 | 0.0000405 | 1.4e-17 | 0 |
| 3 | 8 | 0.0001121 | 0.002 | 0.03336 |
| 4 | 16 | 0.0000987 | 0.002 | 0.13345 |
| 5 | 32 | 0.0002258 | 0.002 | 0.33363 |
| 6 | 64 | 0.0005657 | 0.002 | 0.66726 |
| 7 | 128 | 0.0018322 | 0.002 | 1.16770 |
| 8 | 256 | 0.0037447 | 0.002 | 1.86832 |
| 9 | 512 | 0.0102623 | 0.002 | 2.80248 |
| 10 | 1,024 | 0.0268622 | 0.002 | 4.00354 |

The nonzero error is the omitted cubic interaction. The certificate is valid
but increasingly conservative: by (k=10), the worst-case bound is about
four while the observed error is 0.002. This demonstrates correctness of the
bound, not tightness. It should not be used as a practical acceptance
certificate without a sharper derivative bound or a tighter local analysis.
