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

The third derivative is constant. For each distinct triple, the
symmetric tensor has six entries of magnitude (|\beta|). Its Frobenius norm
is a valid upper bound on the trilinear Euclidean operator norm, and is the
bound used by the benchmark:

\[
M_3=|\beta|\sqrt{6\binom{k}{3}}.
\]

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

The latest fully inspected CI artifact for the integration branch is from
run [48395150147](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48395150147),
auditing commit `af9b1a562e1ff9574c4f6b4959d4fc45d9e485ba08e5ec0c758530fdba7b31a7`.
Every requested approximation interval contained the exact interaction. The
artifact reports both the face-local certificate and the global fallback:

| Interventions (k) | Exact coalitions (2^k) | Exact runtime (s) | Maximum observed error | Face-local bound | Global fallback bound |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.0000378 | 0 | 0 | 0 |
| 2 | 4 | 0.0000498 | 1.39e-17 | 0 | 0 |
| 3 | 8 | 0.0000641 | 0.002 | 0.002 | 0.0136203 |
| 4 | 16 | 0.0001038 | 0.002 | 0.002 | 0.0272407 |
| 5 | 32 | 0.0002190 | 0.002 | 0.002 | 0.0430713 |
| 6 | 64 | 0.0005474 | 0.002 | 0.002 | 0.0609120 |
| 7 | 128 | 0.0012729 | 0.002 | 0.002 | 0.0805790 |
| 8 | 256 | 0.0030595 | 0.002 | 0.002 | 0.1019252 |
| 9 | 512 | 0.0071738 | 0.002 | 0.002 | 0.1248324 |
| 10 | 1,024 | 0.0174020 | 0.002 | 0.002 | 0.1492033 |

At ten interventions, the benchmark requests 175 singleton, pair, and triple
interactions. The face-local certificate is tight to the displayed precision
for the constructed cubic objective; the global fallback is about 74.6 times
larger. The exact coalition count still grows exponentially, while the
approximation evaluates the requested low-order interactions from the supplied
gradient/Hessian and derivative certificates.

This is a synthetic construction with analytically known derivatives. The
face-local bound is supplied from the exact structure of this polynomial, not
estimated from samples. The profile demonstrates containment and the benefit
of a tighter local certificate for this objective only; it does not establish
a practical speedup or a useful bound for arbitrary learned neural models.
Timings are machine-dependent. Earlier profile artifacts remain historical
and should not be mixed with this latest result.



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


## Direct-FTC follow-up profile (10 interventions)

A later run of the benchmark on PR #227, run [49303554433](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/49303554433), audited exact head df8e47d4bcea1ba86a3983af8442ecd122839674d9c922c6d19e6237f96a4c40. The new runner reports the historical Taylor-sum metric and the direct-FTC metric separately. The earlier table above remains a historical snapshot and is not rewritten.

| Interventions (k) | Exact coalitions (2^k) | Face-local max bound | Earlier Taylor-sum max bound | Direct-FTC max bound |
|---:|---:|---:|---:|---:|
| 3 | 8 | 0.0020000 | 0.0136203 | 0.0048990 |
| 4 | 16 | 0.0020000 | 0.0272407 | 0.0097980 |
| 5 | 32 | 0.0020000 | 0.0430713 | 0.0154919 |
| 6 | 64 | 0.0020000 | 0.0609120 | 0.0219089 |
| 7 | 128 | 0.0020000 | 0.0805790 | 0.0289828 |
| 8 | 256 | 0.0020000 | 0.1019252 | 0.0366606 |
| 9 | 512 | 0.0020000 | 0.1248324 | 0.0448999 |
| 10 | 1,024 | 0.0020000 | 0.1492033 | 0.0536656 |

For this constructed cubic objective, the direct-FTC global certificate is about 64% smaller than the older Taylor-sum certificate at each shown order, while remaining wider than the analytically available face-local certificate. Every requested interaction remained inside its selected certificate. This is an algorithmic and mathematical check on a synthetic polynomial with known derivatives; it does not certify a neural/GNN model or demonstrate a practical learning benefit. The benchmark artifact contains the full precision values and runtime measurements.
