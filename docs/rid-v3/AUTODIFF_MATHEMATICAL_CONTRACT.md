# RID v3 Automatic Differentiation — Mathematical Contract

**Status:** Formal reference specification for the first-order CPU prototype  
**Scope:** Real-valued, finite-dimensional tensors; dense float64; reverse mode; first derivatives  
**Implementation:** `prototypes/rid_v3/autograd.py` and `prototypes/rid_v3/ops.py`

This document defines the mathematical obligations of the implementation. It does not claim a novel differentiation algorithm or establish correctness merely by being written. Each primitive must be tested against analytic identities and independent numerical checks.

## 1. Spaces, shapes, and pairing

A tensor with shape ((n_1,\ldots,n_k)) represents an element of a finite-dimensional real vector space with (N=\prod_i n_i) coordinates. Its tangent and cotangent coordinates use the same shape. The pairing is the Euclidean/Frobenius inner product:

\[
\langle u,v\rangle = \sum_{i=1}^{N}u_i v_i.
\]

For a differentiable primitive (f:X\to Y), its differential at (x) is the linear map (Df(x):X\to Y). Its vector–Jacobian product (VJP) is the adjoint action:

\[
\operatorname{VJP}_f(x,g)=Df(x)^*g,
\qquad
\langle g,Df(x)h\rangle
=
\langle Df(x)^*g,h\rangle
\]

for every perturbation (h\) and output cotangent (g). This adjoint identity is the central local correctness condition.

## 2. Reverse-mode chain rule

For a composition (z=f(y)), (y=g(x)), the differential chain rule gives:

\[
D(f\circ g)(x)=Df(g(x))\,Dg(x).
\]

Taking adjoints reverses the order:

\[
D(f\circ g)(x)^*\bar z
=
Dg(x)^*\left(Df(g(x))^*\bar z\right).
\]

The engine stores local VJPs and propagates cotangents from output toward leaves. If a node has multiple downstream consumers, all cotangent contributions must be added before that node's VJP is applied. This is gradient fan-in, not an optional optimization.

For a scalar objective (L\), the default seed is (\bar L=1). For a non-scalar output (y\), the caller must supply a cotangent (g\) with exactly the same shape; backward computes the gradient of the scalar pairing (\langle g,y\rangle\).

## 3. Primitive VJP obligations

All elementwise formulas below use coordinate-wise multiplication and division. Let (g\) be the upstream cotangent.

### 3.1 Elementwise arithmetic

For equal-shaped (x,y\):

| Primitive | Forward | VJP w.r.t. (x) | VJP w.r.t. (y) |
|---|---|---|---|
| Add | (x+y) | (g) | (g) |
| Subtract | (x-y) | (g) | (-g) |
| Multiply | (x\odot y) | (g\odot y) | (g\odot x) |
| Divide | (x/y) | (g/y) | (-g\odot x/y^2) |
| Negate | (-x) | (-g) | — |

Division is differentiable only where every divisor coordinate is nonzero. The public forward operation rejects either signed zero. The derivative is understood over the real domain; float64 execution may overflow, underflow, or propagate non-finite values according to the numerical contract.

### 3.2 Sum and mean

For reduction groups (G_j\), with one output per group:

\[
y_j=\sum_{i\in G_j}x_i,
\qquad
\bar x_i=\bar y_j \quad(i\in G_j).
\]

For a non-empty mean group of size (m_j\):

\[
y_j=\frac{1}{m_j}\sum_{i\in G_j}x_i,
\qquad
\bar x_i=\frac{\bar y_j}{m_j} \quad(i\in G_j).
\]

With `axis=None`, there is one group containing all elements. With a single axis, each fixed coordinate tuple outside that axis defines a group. `keepdims` changes output shape only; it does not change the linear map. Empty sum groups have zero input coordinates and contribute no input gradient. Mean of an empty group is undefined and rejected.

### 3.3 Vector dot

For equal-length vectors (x,y\in\mathbb R^n\):

\[
s=x^Ty=\sum_i x_i y_i,
\qquad
\bar x=\bar s\,y,
\qquad
\bar y=\bar s\,x.
\]

The empty dot product is the scalar zero and has empty input gradients.

### 3.4 Rank-two matrix multiplication

For (A\in\mathbb R^{m\times k}), (B\in\mathbb R^{k\times n}), and (Y=AB\), with upstream (G\in\mathbb R^{m\times n}\):

\[
\bar A=GB^T,
\qquad
\bar B=A^TG.
\]

The reference kernel's loop implementation must be equivalent to these matrix formulas. If (k=0\), the output is zero and both input gradients are empty in their respective shapes.

### 3.5 Tensor copy

A copy is the identity map on values:

\[
f(x)=x,\qquad \operatorname{VJP}_f(x,g)=g.
\]

The copied descriptor owns independent storage, but its derivative links to the source tensor.

## 4. Graph accumulation and lifecycle

The graph engine must satisfy these invariants:

1. Each differentiable operation records its ordered parent tuple and a local VJP.
2. Every VJP returns exactly one cotangent per recorded parent.
3. Each cotangent has the corresponding parent's element count and numeric scalar values.
4. A parent's total cotangent is the sum of contributions from every reachable child.
5. Existing leaf gradients accumulate across separate backward calls until explicitly cleared.
6. Non-differentiable parents receive no gradient.
7. A released graph cannot be traversed again; retained graphs may be reused and extended under the documented lifecycle. If another previously constructed output graph still references a released intermediate, backward on that other root must fail explicitly before publishing gradients; it must not silently treat the missing intermediate as a leaf.
8. First-order only: gradient seeds cannot themselves require gradients, and VJP results are not recorded as a higher-order graph.

The backward transaction computes all VJPs, validates them, allocates replacement gradient tensors, and constructs replacement weak registries before publishing the new registry references while holding the registry lock. Readers and writers that cooperate by taking this lock cannot observe a partially published registry. A synchronous failure before publication must preserve the prior registry and graph lifecycle. Graph release occurs only as part of the successful publication.

The current implementation assigns the three module-level registry references in one Python tuple-assignment statement; Python does not guarantee that stores to separate global names are indivisible. The exception-safety guarantee therefore excludes asynchronous interruption (for example, `KeyboardInterrupt`) during that publication statement, as well as process termination. This is not a process-crash durability guarantee.

## 5. Differentiability and numerical caveats

The formulas describe derivatives over real arithmetic at points where the primitive is differentiable. The implementation evaluates them using float64. Consequently:

- A finite mathematical derivative may overflow to infinity or underflow.
- Forward reductions use sequential float64 accumulation. For example, `mean([1e308, 1e308])` currently returns positive infinity because the intermediate sum overflows before division, although the exact real-valued mean is `1e308`. This is a known forward numerical-stability limitation, not an incorrect mean VJP; no compensated or scaled reduction guarantee is provided.
- NaN inputs may yield NaN derivatives.
- The derivative of division is undefined at zero divisors, which the forward operation rejects.
- Finite-difference tests are diagnostics, not proofs; step-size cancellation and truncation error must be considered.
- Comparisons should use scale-aware absolute and relative tolerances.
- Non-smooth functions, complex differentiation, sparse tensors, broadcasting, views, in-place mutation, forward-mode AD, higher-order AD, custom derivative registration, and checkpointing are outside this prototype.

## 6. Verification obligations

Each primitive is to be checked at three levels:

1. **Analytic fixtures:** hand-derived gradients for small tensors, including shape/axis/empty cases.
2. **Adjoint identity:** for chosen (x,h,g\), compare (\langle g,Df(x)h\rangle\) with (\langle \operatorname{VJP}_f(x,g),h\rangle\). Where no forward-mode implementation exists, calculate the directional derivative independently using a high-accuracy central difference and report the step-size/tolerance.
3. **Composition checks:** compare complete graph gradients with independent finite differences on smooth scalar objectives, including shared subgraphs and repeated backward calls.

Randomized testing must use fixed recorded seeds, avoid singular points (notably zero divisors), cover multiple ranks/shapes, and preserve failing examples. Exact rational references are useful for selected finite inputs but do not establish all floating-point behavior.

## 7. Current evidence and limitations

The prototype currently has analytic fixtures for each implemented operation, central finite-difference tests for selected scalar and randomized composed graphs, deterministic randomized dot/sum checks against Python `Fraction` references, deep-graph traversal, shared-intermediate fan-in, graph-retention, malformed-VJP, VJP-failure, invalid-seed, and injected gradient-allocation-failure tests.

The suite now includes directional adjoint-identity checks for each implemented primitive and an axis-reduction VJP matrix spanning every positive/negative axis, both `keepdims` settings, and both sum and mean on a three-dimensional tensor. This is still not exhaustive over all possible shapes, empty-dimension combinations, property-based generation, fuzzing, higher-order derivatives, or independent code review. This document therefore specifies the verification target; it does not mark the target complete.
