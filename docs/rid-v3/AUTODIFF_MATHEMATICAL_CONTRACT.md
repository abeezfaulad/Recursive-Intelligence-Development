# RID v3 Automatic Differentiation — Mathematical Contract

**Status:** Formal reference specification for the first-order CPU prototype  
**Scope:** Real-valued, finite-dimensional tensors; dense float64; forward- and reverse-mode; first derivatives  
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
7. A released graph cannot be traversed again; retained graphs may be reused and extended under the documented lifecycle.
8. First-order only: gradient seeds cannot themselves require gradients, and derivative results are not recorded as a higher-order graph.

The backward transaction has a strong failure guarantee at the registry boundary: compute all VJPs, validate them, allocate all replacement gradient tensors, construct a replacement weak gradient registry, then commit by one reference assignment. A failure before that assignment must preserve the prior registry and graph lifecycle. Graph release occurs only after the gradient commit succeeds.

This is a single-threaded exception-safety guarantee, not a concurrency or process-crash durability guarantee.

## 5. Differentiability and numerical caveats

The formulas describe derivatives over real arithmetic at points where the primitive is differentiable. The implementation evaluates them using float64. Consequently:

- A finite mathematical derivative may overflow to infinity or underflow.
- NaN inputs may yield NaN derivatives.
- The derivative of division is undefined at zero divisors, which the forward operation rejects.
- Finite-difference tests are diagnostics, not proofs; step-size cancellation and truncation error must be considered.
- Comparisons should use scale-aware absolute and relative tolerances.
- Non-smooth functions, complex differentiation, sparse tensors, writable views, in-place mutation, higher-order AD, custom derivative registration, and checkpointing are outside this prototype. Right-aligned broadcasting and read-only views are supported and their JVP/VJP rules are covered by adjoint-identity tests.

## 6. Verification obligations

Each primitive is to be checked at three levels:

1. **Analytic fixtures:** hand-derived gradients for small tensors, including shape/axis/empty cases.
2. **Adjoint identity:** for chosen (x,h,g\), compare (\langle g,Df(x)h\rangle\) with (\langle \operatorname{VJP}_f(x,g),h\rangle\). Where no forward-mode implementation exists, calculate the directional derivative independently using a high-accuracy central difference and report the step-size/tolerance.
3. **Composition checks:** compare complete graph gradients with independent finite differences on smooth scalar objectives, including shared subgraphs and repeated backward calls.

Randomized testing must use fixed recorded seeds, avoid singular points (notably zero divisors), cover multiple ranks/shapes, and preserve failing examples. Exact rational references are useful for selected finite inputs but do not establish all floating-point behavior.

## 7. Current evidence and limitations

The prototype currently has analytic fixtures for each implemented operation, central finite-difference tests for selected scalar and randomized composed graphs, deterministic randomized dot/sum checks against Python `Fraction` references, deep-graph traversal, shared-intermediate fan-in, graph-retention, malformed-VJP, VJP-failure, invalid-seed, and injected gradient-allocation-failure tests.

The suite includes reverse-mode directional finite-difference checks and an axis-reduction VJP matrix spanning every positive/negative axis, both `keepdims` settings, and both sum and mean on a three-dimensional tensor. A separate JVP–VJP adjoint test now exercises every registered primitive family, including broadcasted binary operands, materialized broadcast, copy-based shape transforms, negative slicing, repeated gather indices, and read-only permutation/slice/broadcast views. Deterministic randomized adjoint checks add coverage for broadcast shapes, composed views/indexing, and reductions. These tests are strong regression evidence, not proof; remaining limits include exhaustive shape coverage, broad fuzzing, higher-order derivatives, and independent external review. Do not mark the verification target complete until exact-head CI passes.


## 8. Forward-mode JVP contract

For a differentiable primitive (f:X\to Y), the Jacobian-vector product is the differential applied to an input tangent:

\[
\operatorname{JVP}_f(x,v)=Df(x)v.
\]

It propagates tangent vectors from graph leaves toward the output. For a composition (z=f(y)), (y=g(x)):

\[
\operatorname{JVP}_{f\circ g}(x,v)
= Df(g(x))\left(Dg(x)v\right).
\]

The local JVP and VJP must satisfy the same adjoint identity:

\[
\langle u,\operatorname{JVP}_f(x;v_1,\ldots,v_n)\rangle
=
\sum_{i=1}^{n}
\langle \operatorname{VJP}_{f,i}(x,u),v_i\rangle.
\]

This identity is a cross-check between two independently implemented derivative paths; the JVP implementation must not be defined by calling the VJP or by finite differences.

### 8.1 Primitive tangent rules

Let (\dot x,\dot y) denote input tangents. Elementwise formulas are coordinate-wise:

| Primitive | JVP |
|---|---|
| Add | (\dot x+\dot y) |
| Subtract | (\dot x-\dot y) |
| Multiply | (\dot x\odot y+x\odot\dot y) |
| Divide | (\dot x/y-x\odot\dot y/y^2), where (y\ne0) |
| Negate | (-\dot x) |
| Exp | (\exp(x)\odot\dot x) |
| Log | (\dot x/x), where (x>0) |
| Sqrt | (\dot x/(2\sqrt{x})), where (x>0) |

Sum and mean apply the same linear reduction to the input tangent as the primal operation applies to the input values. Dot and matrix multiplication use:

\[
\operatorname{JVP}_{\mathrm{dot}}(x,y,\dot x,\dot y)
=\dot x^Ty+x^T\dot y,
\]

\[
\operatorname{JVP}_{\mathrm{matmul}}(A,B,\dot A,\dot B)
=\dot A B+A\dot B.
\]

Copy, reshape, flatten, permutation, transpose, squeeze, unsqueeze, slicing, gather, and read-only view transformations apply their corresponding value-index mapping to the tangent. Broadcasting expands tangent values using the same source-coordinate map as the primal broadcast. Its reverse-mode adjoint reduces expanded cotangents back to the source shape.

### 8.2 API and graph constraints

The research prototype entry point is `jvp(output, primals, tangents)` in `prototypes.rid_v3.autograd`.

- `primals` and `tangents` are non-empty tuples of equal length.
- Every tangent has the corresponding primal's shape and TensorEngine.
- Primal tensors must be graph leaves and ancestors of the requested output.
- The operation graph is recorded through the existing `requires_grad=True` mechanism; at least one contributing primal must therefore require gradients. Tangents may also be supplied for non-differentiable constants that participate in the recorded graph.
- Tangents cannot require gradients. Higher-order differentiation is not implemented.
- JVP returns a new tensor. It does not publish reverse-mode gradients or consume/release the recorded graph.

### 8.3 Verification obligations

JVP rules require analytic fixtures and directional finite-difference checks on smooth functions. Where both JVP and VJP are implemented, tests should additionally verify the adjoint identity using independent tangent and cotangent vectors. Shape/index/view transformations require exact tangent-index mapping tests, including negative slices, repeated gather indices, zero-stride broadcasts, and empty dimensions. CI passing is software-test evidence, not a proof or independent mathematical review.

The current prototype includes analytic and directional finite-difference checks for elementwise chains, dot, and matrix multiplication, plus propagation tests for shape transforms, indexing, gather, materialized broadcasting, and read-only views. The exact supported set and any unsupported graph path must remain explicit in the implementation and numerical-semantics documentation.
