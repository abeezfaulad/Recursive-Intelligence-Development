# Mathematical properties of the RID relationship feature map in GINE

## Scope

This note formalizes the feature map currently used by the GOOD-PCBA GINE
integration. It proves its feature width, differentiability, gradient formula,
and a local Lipschitz bound. These are elementary properties of a polynomial
feature map; they are **not** a claim that the map itself is a new mathematical
discovery.

## Definition

Let the pooled GINE representation be (h\in\mathbb R^d). Let the fixed
relationship set be (E=\{1,\ldots,m\}). Relationship (e) has endpoints
(u_e,v_e\in\{1,\ldots,d\}), weight (w_e\in\mathbb R), and activation
gate (g_e\in\mathbb R\). Define

\[
a_e=g_ew_e,\qquad q_e(h)=a_eh_{u_e}h_{v_e}.
\]

For each unordered pair (e<f), define the cross-relationship feature

\[
q_{ef}(h)=q_e(h)q_f(h).
\]

The complete feature map is

\[
\Phi_E(h)=
\left(h, (q_e(h))_{e=1}^m,
(q_{ef}(h))_{1\le e<f\le m}\right).
\]

If pair interactions are disabled, the final block is omitted.

## Proposition 1 — exact feature dimension

With pair interactions enabled,

\[
\dim\Phi_E=d+m+\binom m2.
\]

Without pair interactions,

\[
\dim\Phi_E=d+m.
\]

**Proof.** The map concatenates (d) raw coordinates, (m) relationship
coordinates, and one coordinate for each unordered pair from (m) items.
There are exactly \(\binom m2\) such pairs. \(\square\)

The implementation checks this width against
`max_structural_features` before allocating the GINE task head.

## Proposition 2 — differentiability and gradient

The map `\Phi_E` is polynomial in (h), hence continuously differentiable
(and in fact infinitely differentiable). For each coordinate (r),

\[
\frac{\partial q_e}{\partial h_r}
=a_e\left(
\mathbf 1\{r=u_e\}h_{v_e}
+\mathbf 1\{r=v_e\}h_{u_e}
\right).
\]

For a pair feature,

\[
\nabla_hq_{ef}
=q_f\nabla_hq_e+q_e\nabla_hq_f.
\]

**Proof.** The first identity follows by the product rule applied to
(a_eh_{u_e}h_{v_e}). The second is the product rule applied to
(q_eq_f). Concatenating these coordinates preserves differentiability.
\(\square\)

Consequently, ordinary reverse-mode automatic differentiation can propagate
the task loss through the RID feature map into the GINE pooled representation.
The CPU integration test checks that the Torch map matches the core
`RIDStructure.transform` values and that gradients are finite.

## Proposition 3 — local Lipschitz bound

Assume (\|h\|_\infty\le R), and let (a_e=g_ew_e). With pair interactions
enabled, the Jacobian operator norm is bounded by

\[
\|J_{\Phi_E}(h)\|_2
\le
L_R:=
\sqrt{
d+4R^2\sum_ea_e^2
+16R^6\sum_{e<f}(a_ea_f)^2
}.
\]

Thus, for any (h,h'\in[-R,R]^d),

\[
\|\Phi_E(h)-\Phi_E(h')\|_2
\le L_R\|h-h'\|_2.
\]

When pair interactions are disabled, omit the final sum.

**Proof.** Each raw coordinate has gradient norm one, contributing (d) to
the squared Frobenius norm. For every relationship,

\[
\|\nabla q_e\|_2
\le |a_e|(|h_{v_e}|+|h_{u_e}|)
\le 2|a_e|R.
\]

Also ( |q_e|\le |a_e|R^2). Therefore,

\[
\begin{aligned}
\|\nabla q_{ef}\|_2
&\le |q_f|\|\nabla q_e\|_2
+|q_e|\|\nabla q_f\|_2\\
&\le 4|a_ea_f|R^3.
\end{aligned}
\]

Summing the squared row norms bounds the squared Frobenius norm of the
Jacobian by the expression under the square root. Since the spectral norm is
at most the Frobenius norm, the Jacobian bound follows. The box
([-R,R]^d) is convex, so integrating the Jacobian along the line segment
from (h) to (h') gives the Lipschitz inequality. \(\square\)

## Interpretation and limitations

1. This bound is local to a bounded pooled-representation domain. It is not a
   global Lipschitz guarantee if hidden activations are unbounded.
2. The bound depends on relationship weights and gates. Large weights or
   many relationships can make it loose, which motivates feature-width and
   candidate-pool caps.
3. The scalar endpoint product is symmetric in (u_e,v_e). The relationship
   metadata retains direction and type, but this particular numerical feature
   does not encode directed semantics. A directed bilinear/message operator
   would be a different model and requires separate theory and tests.
4. The gates are intervention state, not learned by gradient descent in this
   implementation. Candidate activation is selected through discovery and
   independent validation.
5. A differentiable feature map does not prove that its latent channels have
   interpretable meaning, that its candidate relationships are correct, or
   that it improves future-task risk.

## Implementation correspondence

- Core mathematical definition: `RIDStructure.transform`.
- Differentiable Torch implementation: `GoodPCBAGNN.apply_rid_structure_features`.
- Persistent gate state: `rid_relationship_gates` buffer.
- Feature-width guard: `max_structural_features` (default 4,096).
- Tests: `tests/test_goodpcba_gine_state_intervention.py`.
