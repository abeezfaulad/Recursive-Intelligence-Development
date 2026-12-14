# FLIS: Future Learning Interaction Signature

## Purpose

FLIS analyzes how combinations of structural interventions interact under a
chosen scalar evaluation loss. It separates individual improvement, higher-order
interaction, and sensitivity to intervention order.

It does not by itself prove generalization to unknown future tasks. That requires
a defensible task-sampling protocol and uncertainty analysis around measured losses.

## Definitions

Let N be a finite set of interventions. For every coalition C subseteq N, let
L(C) be the measured evaluation loss after applying C, with L(emptyset) the
baseline loss.

Define baseline-relative improvement:

~~~math
V(C) = L(\\varnothing) - L(C).
~~~

For each nonempty coalition B, define its Möbius interaction:

~~~math
\\Delta(B) = \\sum_{C \\subseteq B} (-1)^{|B|-|C|} V(C).
~~~

Positive values indicate synergy beyond lower-order terms; negative values
indicate antagonism. Zero means no interaction at that order for the measured
values. These are finite-set identities, not claims of mathematical novelty.

Möbius inversion reconstructs every coalition improvement:

~~~math
V(A) = \\sum_{\\varnothing \\ne B \\subseteq A} \\Delta(B).
~~~

## Order sensitivity

If each permutation pi of N applies every intervention exactly once from the same initial state, with identical intervention parameters and evaluation protocol, and has measured final loss L_pi, define:

~~~math
O(N) = \\operatorname{Var}_{\\pi \\sim \\mathrm{Uniform}(\\Pi(N))}[L_\\pi].
~~~

The implementation uses population variance over the complete set of supplied
permutations. Zero means all measured orders have identical final loss; it does
not imply identical intermediate trajectories.

## Computational cost

- Coalition interactions require all 2^n coalition losses for n interventions.
- Exact order sensitivity requires all n! intervention orders.
- The implementation is exact and does not silently approximate or sample.

For larger n, use a separately documented approximation procedure with sampling
assumptions, confidence intervals, and truncation-error bounds.

## Python API

~~~python
from rid.core import compute_flis

losses = {
    frozenset(): 10.0,
    frozenset({"A"}): 8.0,
    frozenset({"B"}): 8.0,
    frozenset({"A", "B"}): 5.0,
}
result = compute_flis(losses, ["A", "B"])
print(result.interactions[frozenset({"A", "B"})])  # 1.0
~~~

The returned `FLISResult` is a frozen snapshot: its intervention sequence is
a tuple and its improvement/interaction mappings are read-only copies. This
prevents callers from silently changing a computed result after the exact
Möbius analysis has completed.

The example means the two interventions together improve loss by 5, while
their separate improvements sum to 4; the pairwise interaction is +1.

## Assumptions and limitations

1. Coalition losses must use a comparable protocol: same task split, data,
   metric, and evaluation conditions.
2. The scalar loss must have a consistent interpretation across coalitions.
3. The current API requires complete coalition data and does not estimate uncertainty.
4. Results describe the supplied evaluation distribution; future-task transfer
   needs held-out tasks and distribution-shift testing.
5. The API does not decide whether an intervention should be accepted. Retention,
   cost, uncertainty, governance, and rollback gates belong to later components.


## Second-order derivative approximation with an error bound

Exact FLIS requires all coalition losses and therefore grows exponentially.
A local approximation can be computed from the loss gradient and Hessian at
the no-intervention baseline.

Represent interventions by binary coordinates x in {0,1}^n, and let L(x) be
a scalar continuous relaxation of the coalition loss. It must satisfy the
corner-matching condition L(1_C) = L(C) for every coalition C; otherwise its
derivatives need not approximate the finite-set FLIS table. The corner values
do not uniquely determine a smooth extension, so the extension construction
must be declared and the approximation is specific to that construction.
Assume L is C^3
on an open neighbourhood of the cube. Let g = grad L(0) and H = Hessian
L(0). The second-order
Taylor polynomial is

~~~math
P_2(x) = L(0) + g^T x + \\frac{1}{2}x^T Hx.
~~~

Because FLIS is defined on improvement V(x) = L(0) - L(x), the polynomial
predicts these Möbius interactions:

- Singleton {i}: -g_i - H_ii/2.
- Pair {i,j}: -H_ij.
- Any interaction of order three or higher: zero under the quadratic model.

These are approximations to the finite-set interactions, not identities for
a general nonlinear loss.

### Deterministic truncation bound

Assume the trilinear operator norm is defined by

~~~math
\\|D^3 L(x)\\|_{op} = \\sup_{\\|u\\|_2=\\|v\\|_2=\\|w\\|_2=1}
|D^3L(x)[u,v,w]|,
~~~

and is uniformly bounded on the full intervention cube:

~~~math
\\sup_{x \\in [0,1]^n} \\|D^3 L(x)\\|_{op} \\le M_3.
~~~

For a Boolean corner x_S with m active coordinates, the multivariate Taylor
remainder obeys

~~~math
|L(x_S)-P_2(x_S)| \\le \\frac{M_3}{6}\\|x_S\\|_2^3
= \\frac{M_3}{6}m^{3/2}.
~~~

The Möbius coefficient for a coalition B of size k is an alternating sum
over all 2^k corners. Applying the triangle inequality gives

~~~math
|\\Delta(B)-\\widehat{\\Delta}_2(B)|
\\le \\frac{M_3}{6}
\\sum_{m=1}^{k}\\binom{k}{m}m^{3/2}.
~~~

This is a deterministic truncation-error bound. It can be conservative,
especially for large k. It is rigorous only if the derivatives and the
uniform M3 bound are valid over the entire cube. A Hessian measured only at
the baseline does not by itself certify M3.

### Python API

~~~python
from rid.core import approximate_flis_from_loss_derivatives

approximation = approximate_flis_from_loss_derivatives(
    loss_gradient=[-2.0, -3.0],
    loss_hessian=[[2.0, -4.0], [-4.0, 3.0]],
    third_derivative_bound=0.0,
)
pair_estimate = approximation.interactions[frozenset({0, 1})]
pair_interval = approximation.interval({0, 1})
~~~

By default, the API returns singleton and pair estimates, avoiding an
exponential enumeration. Higher-order subsets can be requested explicitly;
their quadratic estimate is zero and their bound is still returned. The
API accepts derivatives and M3 from the caller: it does not compute
automatic derivatives, estimate the third-derivative bound, or convert
statistical uncertainty in estimated derivatives into a confidence interval.

The exact Möbius implementation remains the reference for small intervention
sets and for checking approximation error on fully evaluated coalitions.


### Higher-order interaction remainder

For requested interactions of order (k\ge3), a full-target-face bound (M_3) on the third-derivative operator norm also gives the direct-FTC remainder (2^{k-3}M_3). RID compares this with the earlier global Taylor-sum certificate and uses the tighter valid global bound. The face-local coordinatewise map is not extrapolated beyond the complete face identified by its key. See [the derivation and four-coordinate counterexample](FLIS_FACE_LOCAL_REMAINDER.md#6-direct-ftc-bound-for-every-higher-order-interaction).


### Full-target-face coordinate-partial certificates

For interactions of order at least three, callers may supply FullFaceThirdDerivativeCertificate records. Each record states a bound on one distinct third mixed partial over an explicitly listed complete face, along with its norm contract, proof method, provenance, and caller-provided verification state. It is applicable to a target coalition only when the declared face contains the full target coalition and the derivative multi-index is contained in that coalition. The resulting direct-FTC bound is (2^{k-3}M_{ijk,D}). The old coordinatewise triple-face mapping is never reinterpreted as a certificate for a larger coalition. This metadata is structurally audited but the library cannot prove the truth of a claimed supremum or authenticate an independent review.


### Local-only certification

third_derivative_bound=None selects local-only certification. Every requested
interaction must have a complete applicable certificate: singleton/pair
records use the coordinatewise partial map, and order-three-or-higher
interactions use a matching triple-face or typed full-target-face record.
One missing certificate raises an error for the whole request; no global
fallback is inferred or sampled. The audit records a null global bound and
checks that all selected methods are local. As with other certificates, the
caller remains responsible for proving the derivative supremum claims.


### Error-component separation

Results expose separate truncation, derivative-estimation, deterministic measurement,
sampling, distribution-shift, and floating-point enclosure fields. The legacy
absolute_error_bounds and interval() are deterministic and include truncation,
derivative-estimation, measurement, shift, and floating-point components, but
exclude statistical sampling uncertainty. sampling_interval() adds the supplied
sampling radius and records its caller-declared confidence level, method, and
provenance; coverage remains conditional on the external procedure. Measurement
and shift allowances are explicit caller assumptions, not automatically
validated by RID.


### Nonsmooth and smoothing regularity contracts

The legacy approximation API assumes a valid classical C3 extension and uniform
derivative certificates. It does not automatically treat ReLU objectives as
C3. The optional FLISRegularityCertificate distinguishes:
- certified smoothing, with a uniform objective-gap epsilon and an added
  Boolean-corner mismatch radius 2^k epsilon per order-k interaction;
- activation-region partitioning, with a direct per-interaction remainder and
  an explicit boundary-handling declaration;
- a direct nonsmooth theorem, with a direct per-interaction remainder.

Direct nonsmooth routes require complete coverage of the requested interactions
and cannot be mixed with C3 derivative certificates. Caller proof/provenance/
review fields are metadata only. RID does not derive region partitions, prove
nonsmooth theorems, or certify smoothing gaps for general neural/GNN models.
See the [regularity contract and ReLU-square kink example](FLIS_FACE_LOCAL_REMAINDER.md#13-regularity-contract-classical-c3-smoothing-and-nonsmooth-objectives).
