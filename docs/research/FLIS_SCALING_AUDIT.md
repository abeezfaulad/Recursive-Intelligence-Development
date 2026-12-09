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


## Model-specific certified third-derivative bound: affine-logit binary logistic loss

A first model-specific certificate is now provided by
`binary_logistic_affine_third_derivative_bound(A)`. It applies only when the
binary cross-entropy objective has affine intervention logits

\[
L(x)=\frac1m\sum_{r=1}^{m}
\left[\log(1+e^{b_r+a_r^\top x})-
y_r(b_r+a_r^\top x)\right],
\qquad y_r\in[0,1].
\]

For \(p_r=\sigma(b_r+a_r^\top x)\), the third derivative tensor is

\[
D^3L(x)=\frac1m\sum_{r=1}^{m}
p_r(1-p_r)(1-2p_r)\,a_r\otimes a_r\otimes a_r.
\]

The scalar factor has the global maximum absolute value
\(1/(6\sqrt3)<1/10\). For unit vectors \(u,v,w\),

\[
\begin{aligned}
|D^3L(x)[u,v,w]|
&\le \frac1{10m}\sum_r
|a_r^\top u|\,|a_r^\top v|\,|a_r^\top w|\\
&\le \frac1{10m}\sum_r\|a_r\|_2^3
\le \frac1{10m}\sum_r\|a_r\|_1^3.
\end{aligned}
\]

Therefore a valid uniform operator-norm bound over the entire real intervention
space—and hence over \([0,1]^d\)—is

\[
\boxed{M_3=\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3.}
\]

The implementation treats input binary64 values as exact, accumulates the
non-negative certificate with Decimal ceiling rounding, and rounds the final
binary64 value upward. It rejects empty, ragged, boolean, non-real, non-finite,
or unrepresentable inputs. This gives a reproducible model-specific source for
the third-derivative bound instead of requiring a caller to guess one.

Example:

```python
from rid import (
    approximate_flis_from_loss_derivatives,
    binary_logistic_affine_third_derivative_bound,
)

# Each row is the affine coefficient vector for one sample's logit.
design = [[1.0, -2.0], [0.5, 0.25], [0.0, 1.5]]
m3 = binary_logistic_affine_third_derivative_bound(design)

# Supply derivatives of this same logistic loss at x=0.
# The gradient/Hessian and their estimation-error bounds remain the caller's
# responsibility; m3 is independently derived from the affine design.
approximation = approximate_flis_from_loss_derivatives(
    loss_gradient=gradient_at_zero,
    loss_hessian=hessian_at_zero,
    third_derivative_bound=m3,
)
```

**Scope limitation:** this certificate does not cover nonlinear intervention
logits, arbitrary neural networks, softmax multiclass objectives, or a changed
loss. It also does not automatically certify the supplied baseline gradient
and Hessian. Those must be computed for the stated objective, with numerical
estimation errors bounded or justified separately. The general F-13 blocker
therefore remains open; the affine-logit binary-logistic subcase now has a
proved, executable uniform third-derivative certificate pending independent
mathematical review.
