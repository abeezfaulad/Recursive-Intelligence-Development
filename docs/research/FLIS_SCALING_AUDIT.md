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
