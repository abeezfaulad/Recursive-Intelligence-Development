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

## 5. Generic Taylor-sum global bound (valid, but superseded for order three and above)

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

This bound is valid for every (k), but can be loose. It remains the global fallback for singleton and pair interactions. For every interaction of order (k\ge3), the implementation instead uses the direct-FTC bound in Section 9, which is strictly tighter under the same (C^3) and (M_3) assumptions.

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


## 8. Model-specific uniform bound for affine-logit binary logistic loss

A general global third-derivative bound is still a caller responsibility, but one useful loss family now has an explicit global certificate. Let
\[
L(x)=\frac1m\sum_{r=1}^{m}
\left[\operatorname{softplus}(b_r+a_r^\top x)
-y_r(b_r+a_r^\top x)\right],
\quad y_r\in[0,1].
\]
Here \(x\in\mathbb R^d\) is the intervention vector and row \(a_r\in\mathbb R^d\) is the affine logit coefficient vector for observation \(r\). Write \(p_r(x)=\sigma(b_r+a_r^\top x)\). Differentiating three times gives
\[
D^3L(x)=\frac1m\sum_{r=1}^{m}
p_r(x)(1-p_r(x))(1-2p_r(x))\,
a_r\otimes a_r\otimes a_r.
\]

The scalar function \(g(p)=p(1-p)(1-2p)\) on \([0,1]\) has
\[
\sup_{p\in[0,1]}|g(p)|=\frac1{6\sqrt3}<\frac1{10}.
\]
For any unit Euclidean vectors \(u,v,w\),
\[
\begin{aligned}
|D^3L(x)[u,v,w]|
&\le\frac1{10m}\sum_{r=1}^{m}
|a_r^\top u|\,|a_r^\top v|\,|a_r^\top w|\\
&\le\frac1{10m}\sum_{r=1}^{m}\|a_r\|_2^3\\
&\le\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3.
\end{aligned}
\]
Thus the design-derived quantity
\[
M_3(A)=\frac1{10m}\sum_{r=1}^{m}\|a_r\|_1^3
\]
is a valid trilinear operator-norm upper bound for every \(x\in\mathbb R^d\), not merely the baseline or the unit intervention cube. This is the bound computed by binary_logistic_affine_third_derivative_bound(A). The implementation evaluates the non-negative bound from the exact binary64 input values using upward Decimal rounding and an upward binary64 conversion.

This provides a source-derived global \(M_3\) instead of a guessed scalar for the stated objective family. It does **not** certify:
- non-affine intervention logits or hidden neural-network transformations;
- multiclass softmax or objectives different from mean binary cross-entropy;
- the baseline gradient/Hessian supplied to the approximation routine or their numerical estimation errors.

For this objective, the baseline derivatives have the analytic forms
\[
\nabla L(0)=\frac1m A^\top(p-y),\qquad
\nabla^2L(0)=\frac1m A^\top W A,
\quad W=\operatorname{diag}(p_r(0)(1-p_r(0))).
\]
The current approximation API does not yet derive or numerically certify those arrays from the raw dataset; callers must provide them and justify any omitted derivative-estimation error bounds. Consequently, this section closes the third-derivative-bound subproblem for affine-logit binary logistic loss only. It does not close general F-13, and the derivation and implementation still require independent mathematical review.


## 9. Direct FTC bound for every interaction of order three or higher

Let (B) be a requested interaction with (k=|B|\ge3), and choose any three distinct coordinates (T={i,j,\ell}\subseteq B). For a fixed (R\subseteq B\setminus T), the three-coordinate fundamental theorem of calculus gives

\[
\Delta_T L(1_R)
=
\int_{[0,1]^3}
\partial_{ij\ell}L(1_R+u_i e_i+u_j e_j+u_\ell e_\ell)
\,du_i\,du_j\,du_\ell.
\]

The full mixed finite difference can be written as the alternating sum of these translated third differences:

\[
\Delta_B L(0)
=
\sum_{R\subseteq B\setminus T}
(-1)^{k-3-|R|}\Delta_T L(1_R).
\]

Every integration point lies on the complete (B)-face. If (L\in C^3) on a neighbourhood of the relevant cube and

\[
\sup_{x\in[0,1]^d}\|D^3L(x)\|_{\mathrm{op}}\le M_3,
\]

then (|\partial_{ij\ell}L(x)|\le M_3), because the three coordinate vectors have Euclidean norm one. There are exactly (2^{k-3}) translated faces and each integral has unit volume, so

\[
\boxed{
|I_B-\widehat I_B|=|I_B|\le 2^{k-3}M_3,
\qquad k\ge3.
}
\]

This uses the same global (C^3)/(M_3) assumption as the Taylor-sum bound; it does not require a fourth derivative. It is strictly tighter: with

\[
C_k=\frac16\sum_{m=1}^{k}\binom{k}{m}m^{3/2},
\]

we have (m^{3/2}\ge m) for integer (m\ge1), hence

\[
\frac{C_k}{2^{k-3}}
\ge \frac{k2^{k-1}}{6\cdot2^{k-3}}
=\frac{2k}{3}>1.
\]

Thus (C_k M_3) is larger than (2^{k-3}M_3) for every (k\ge3).

### 9.1 Full-target-face coordinatewise certificates

For an interaction face (B) and any three distinct coordinates (T\subseteq B), define

\[
M_{T;B}=\sup_{x\in[0,1]^B}|\partial_T L(x)|.
\]

The same translated-face proof yields

\[
|I_B|\le 2^{k-3}M_{T;B}.
\]

The implementation accepts these bounds through `full_face_third_derivative_bounds`. Each mapping key is a pair:

```python
(target_face_coordinates, derivative_coordinates)
```

For example:

```python
full_face_third_derivative_bounds = {
    ((0, 1, 2, 3), (0, 1, 2)): 1.0,
}
```

The first tuple names the complete target coalition face (here, coordinates 0 through 3); the second names three distinct derivative coordinates contained in that face. The value must be a valid supremum over the *entire* target face. For a requested coalition (B), the implementation considers every supplied triple certificate keyed to exactly that target face and uses the smallest valid bound, compared against the global direct-FTC fallback.

This is intentionally separate from `coordinatewise_third_derivative_bounds`, whose existing keys describe only the face spanned by their three indices and continue to support the singleton/pair/triple formulas above. A triple-face supremum cannot be reused on a larger face. For (L(x)=x_0x_1x_2x_3), (\partial_{012}L=x_3) is zero on the smaller face (x_3=0), but its supremum on the complete four-face is one; the four-way dividend has magnitude one. A full-face input of zero would be invalid, while the domain-labelled value one gives the valid direct bound (2).

All supplied suprema remain caller obligations. This implementation validates coordinate keys and arithmetic, not the proof that a supplied value is a true supremum. A sampled maximum or autodiff probe is not a certificate.
