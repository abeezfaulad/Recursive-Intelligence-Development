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
the baseline does not by itself certify M3. For interactions of order k >= 3,
the implementation uses the strictly tighter direct-FTC bound in the next
section instead of this Taylor-sum bound.

### Direct FTC bound for interactions of order three or higher

For a requested interaction B with k = |B| >= 3, choose any three distinct
coordinates T = {i,j,l} within B. For each fixed R subseteq B \ T, applying
the three-coordinate fundamental theorem of calculus on the translated face
gives

~~~math
\Delta_T L(1_R) =
\int_{[0,1]^3}
\partial_{ijl}L(1_R + u_i e_i + u_j e_j + u_l e_l)
\,du_i\,du_j\,du_l.
~~~

The full B mixed difference is the alternating sum of these translated
third-order differences. It contains exactly 2^(k-3) such terms, each with
unit integration volume. Every integration point lies on the full B-face.
Since each coordinate vector has Euclidean norm one, the global M3 operator
bound also bounds the selected mixed partial. Therefore

~~~math
|\Delta(B)-\widehat{\Delta}_2(B)|
=|\Delta(B)|
\le 2^{k-3}M_3,\qquad k\ge3.
~~~

This requires the same C^3 and full-cube M3 assumptions as the Taylor-sum
bound above; it does not require a fourth derivative. It is strictly tighter
for every k >= 3. In fact, for the earlier Taylor-sum coefficient

~~~math
C_k = \frac{1}{6}\sum_{m=1}^{k}\binom{k}{m}m^{3/2},
~~~

we have C_k >= k*2^(k-1)/6, so C_k / 2^(k-3) >= 2k/3 > 1.

The Python implementation now uses the Taylor-sum global bound for orders
one and two, and the direct-FTC global bound for every order k >= 3. It then
takes the minimum with any valid local certificate available for the exact
target face.

For order four and higher, a caller can provide a domain-labelled
third-partial certificate using \`full_face_third_derivative_bounds\`. Each
key has the form \`(target_face_coordinates, derivative_coordinates)\`, where
the target tuple names the complete requested coalition face and the second
tuple names three distinct coordinates contained in that face. Its value must
bound the absolute derivative uniformly over the entire target face:

~~~python
higher_order = approximate_flis_from_loss_derivatives(
    loss_gradient=[0.0] * 4,
    loss_hessian=[[0.0] * 4 for _ in range(4)],
    third_derivative_bound=24.0,
    subsets=[(0, 1, 2, 3)],
    full_face_third_derivative_bounds={
        ((0, 1, 2, 3), (0, 1, 2)): 1.0,
    },
)
~~~

The resulting coordinatewise bound is 2^(k-3) times that face supremum.
It is compared with the global direct-FTC fallback. The pre-existing
\`coordinatewise_third_derivative_bounds\` input retains its original meaning:
its three-index key describes only the face spanned by those coordinates and
is used for the singleton, pair, and triple formulas. It is never reused as a
certificate over a larger target face. For example, for
L(x) = x0*x1*x2*x3, partial_012 L = x3 is zero on the triple face x3 = 0
but has supremum one on the complete four-face; the four-way dividend has
magnitude one.

All derivative suprema are still caller-supplied assumptions. The API
validates their keys and numeric values but does not prove that they are true
uniform suprema. Sampled maxima and pointwise autodiff probes remain
diagnostics, not certificates.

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
