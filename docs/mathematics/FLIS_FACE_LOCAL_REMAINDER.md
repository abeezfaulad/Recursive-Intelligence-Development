# Face-local Taylor remainder certificates for FLIS

**Scope.** This note derives deterministic error bounds for the second-order Taylor approximation implemented in `rid.core.flis_approx`. It is conditional on the stated uniform derivative bounds. It does not estimate those bounds, prove that a learned model satisfies them, or establish predictive utility.

## 1. Setup and sign convention

Let (L:[0,1]^d\to\mathbb R) be three times continuously differentiable. For a subset (S\subseteq[d]), let (1_S\in\{0,1\}^d) be its indicator vector and define the loss-improvement game

\[
v(S)=L(0)-L(1_S).
\]

For a nonempty (B\subseteq[d]), its Möbius/finite-difference interaction is

\[
I_B=\sum_{S\subseteq B}(-1)^{|B|-|S|}v(S).
\]

Since the constant (L(0)) cancels for nonempty (B), (I_B) is the negative of the corresponding mixed finite difference of (L). The second-order Taylor polynomial at zero gives

\[
\widehat I_{\{i\}}=-\partial_iL(0)-\tfrac12\partial_{ii}L(0),\qquad
\widehat I_{\{i,j\}}=-\partial_{ij}L(0),
\]

and zero for interactions of order at least three.

All bounds below are absolute deterministic truncation bounds, not confidence intervals.

## 2. Singleton

For (B=\{i\}), one-dimensional Taylor's theorem with integral remainder gives

\[
L(e_i)-L(0)=\partial_iL(0)+\tfrac12\partial_{ii}L(0)
+\tfrac12\int_0^1(1-t)^2\partial_{iii}L(te_i)\,dt.
\]

Therefore, if

\[
\sup_{t\in[0,1]}|\partial_{iii}L(te_i)|\le M_{iii},
\]

then

\[
|I_{\{i\}}-\widehat I_{\{i\}}|
\le \tfrac12 M_{iii}\int_0^1(1-t)^2dt
=\frac{M_{iii}}6.
\]

The supremum is required over the entire intervention segment, not merely at the baseline.

## 3. Pair

For distinct (i,j), the two-dimensional fundamental theorem of calculus gives

\[
L(e_i+e_j)-L(e_i)-L(e_j)+L(0)
=\int_0^1\!\int_0^1
\partial_{ij}L(se_i+te_j)\,ds\,dt.
\]

Consequently,

\[
I_{\{i,j\}}-\widehat I_{\{i,j\}}
=-\int_0^1\!\int_0^1
\left[\partial_{ij}L(se_i+te_j)-\partial_{ij}L(0)\right]ds\,dt.
\]

Applying the one-dimensional fundamental theorem along the two coordinate directions and the triangle inequality,

\[
|\partial_{ij}L(se_i+te_j)-\partial_{ij}L(0)|
\le M_{iij}s+M_{ijj}t,
\]

provided

\[
\sup_{(s,t)\in[0,1]^2}|\partial_{iij}L(se_i+te_j)|\le M_{iij},
\quad
\sup_{(s,t)\in[0,1]^2}|\partial_{ijj}L(se_i+te_j)|\le M_{ijj}.
\]

Integrating yields

\[
|I_{\{i,j\}}-\widehat I_{\{i,j\}}|
\le \int_0^1\!\int_0^1(M_{iij}s+M_{ijj}t)ds\,dt
=\frac{M_{iij}+M_{ijj}}2.
\]

Both coordinatewise suprema must hold on the full two-dimensional face.

## 4. Triple

For distinct (i,j,k), repeated application of the fundamental theorem of calculus yields

\[
I_{\{i,j,k\}}
=-\int_{[0,1]^3}\partial_{ijk}L(se_i+te_j+ue_k)\,ds\,dt\,du.
\]

The quadratic Taylor polynomial has zero third-order Möbius interaction. Thus, if

\[
\sup_{(s,t,u)\in[0,1]^3}
|\partial_{ijk}L(se_i+te_j+ue_k)|\le M_{ijk},
\]

then

\[
|I_{\{i,j,k\}}-0|\le M_{ijk}.
\]

The bound is over the complete three-dimensional intervention face.

## 5. Global fallback for arbitrary order

Suppose the third Fréchet derivative has a uniform operator-norm bound

\[
\sup_{x\in[0,1]^d}\|D^3L(x)\|_{\mathrm{op}}\le M_3,
\]

where the norm is the trilinear operator norm induced by the Euclidean norm. For a Boolean corner (1_S), the second-order Taylor remainder satisfies

\[
|R(1_S)|\le \frac{M_3}{6}\|1_S\|_2^3
=\frac{M_3}{6}|S|^{3/2}.
\]

For an interaction indexed by (B), with (k=|B|), the Möbius alternating sum contains one such remainder for every nonempty (S\subseteq B). Hence

\[
|I_B-\widehat I_B|
\le \frac{M_3}{6}
\sum_{m=1}^{k}\binom{k}{m}m^{3/2}.
\]

This bound is valid for every (k), but can be loose. The implementation uses face-local certificates for orders one through three only when all required bounds are supplied and the resulting local bound is no larger than the global fallback; otherwise it retains the global bound.

## 6. Assumptions and failure modes

1. (L\in C^3) on a neighborhood of the full intervention cube/faces used by the certificate. Differentiability only at (0) is insufficient.
2. Every supplied (M_{iii},M_{iij},M_{ijj},M_{ijk}) is a valid supremum over its entire specified face. A sampled maximum or pointwise derivative is not a certificate.
3. The global (M_3) must bound the trilinear operator norm uniformly on the full cube. The code accepts this value from the caller and cannot verify it.
4. The local and global certificates are deterministic approximation bounds. They are not statistical uncertainty intervals, do not cover data sampling error, and do not establish that the FLIS-selected action improves future-task performance.
5. For nonsmooth models (including ReLU networks at activation boundaries), classical (C^3) assumptions may fail. A smoothed objective or a different nonsmooth analysis is required; a pointwise Hessian does not automatically satisfy these hypotheses.

## 7. Implementation correspondence

- `M_iii/6`: singleton local certificate.
- `(M_iij + M_ijj)/2`: pair local certificate.
- `M_ijk`: triple local certificate.
- `M3/6 * sum_{m=1}^k binom(k,m) m^(3/2)`: global fallback.
- `bound_methods` records which certificate was used for each requested interaction.

The constructed-cubic scaling benchmark checks containment when the derivative suprema are analytically known for that synthetic objective. It is not a validation of caller-supplied bounds for arbitrary real or learned losses.
