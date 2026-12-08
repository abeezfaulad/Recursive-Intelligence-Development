# Deterministic bounds for the RID GINE relationship feature map

## Architecture slice covered

In \`src/rid/benchmarks/gnn_lab/goodpcba_gnn.py\`, the final GINE node states
pass through \`LayerNorm(hidden_channels)\`, ReLU, and global mean pooling.
For each RID relationship \(e=(u,v)\), the model appends

\[
r_e(x)=c_e x_u x_v,\qquad c_e=w_e g_e,
\]

where \(w_e\) is the fixed relationship weight and \(g_e\) is its fixed
relationship gate. If enabled, the model also appends every pairwise interaction
\(p_{ef}(x)=r_e(x)r_f(x)\), then applies a shared linear prediction head.

This note bounds this explicit post-pooling map. It does not bound the upstream
GINE message-passing layers or the complete adaptation operator.

## Executable model adapter

\`goodpcba_gine_relationship_diagnostics(model)\` reads the final LayerNorm
affine parameters, relationship weights/gates, interaction setting, and
linear-head weights directly from a trained \`GoodPCBAGNN\` instance. It returns
the pooled-state, feature-map, and head-composed bounds without modifying model
state.

## Lemma 1 — pooled-state box bound from final LayerNorm

Let the hidden width be \(d\ge2\), and let
\(\gamma,\beta\in\mathbb R^d\) be the learned affine parameters of the final
LayerNorm. For any input node state, the normalized, affine-transformed
coordinate obeys

\[
|z_i|\le |\beta_i|+\sqrt{d-1}|\gamma_i|.
\]

The centered normalized vector has zero mean and squared norm at most \(d\);
for a zero-sum vector, any coordinate squared is at most
\((d-1)/d\) times its squared norm. ReLU therefore places every node coordinate
in \([0,B]\), where

\[
B=\max_i(|\beta_i|+\sqrt{d-1}|\gamma_i|).
\]

Global mean pooling preserves this interval coordinatewise. This is a
deterministic bound based on the actual final LayerNorm parameters.

## Lemma 2 — Lipschitz bound for relationship and pairwise-interaction features

Let \(m\) be the number of aligned relationship slots and
\(c=(c_1,\ldots,c_m)\). For \(x\in[0,B]^d\), define
\(r_e(x)=c_ex_{u_e}x_{v_e}\). Including possible self-relationships, the
Jacobian row norm is at most \(2|c_e|B\), hence

\[
L_r\le \|J_r(x)\|_F\le 2B\|c\|_2.
\]

Also \(\|r(x)\|_2\le B^2\|c\|_2\). For the pairwise-product map
\(p(r)=(r_er_f)_{e<f}\), its Jacobian Frobenius norm is
\(\sqrt{m-1}\|r\|_2\). Therefore

\[
L_p\le 2\sqrt{m-1}B^3\|c\|_2^2.
\]

For the concatenated feature map \(\Phi(x)=[x,r(x),p(r(x))]\), a valid
Euclidean Lipschitz bound is

\[
\boxed{
L_\Phi\le
\sqrt{1+(2B\|c\|_2)^2+
(2\sqrt{m-1}B^3\|c\|_2^2)^2}
}
\]

when interactions are enabled and \(m>1\). Omit the final term when interactions
are disabled or \(m\le1\). The implementation uses this conservative bound.

## Lemma 3 — aligned structural coefficient perturbation

Suppose two RID structures have the same ordered relationship slots and differ
only in coefficient vectors \(c,\tilde c\). For the same pooled state
\(x\in[0,B]^d\), let \(\delta_c=\|c-\tilde c\|_2\) and
\(C=\max(\|c\|_2,\|\tilde c\|_2)\). Then

\[
\|r_c-r_{\tilde c}\|_2\le B^2\delta_c,
\]

and the pairwise interaction difference is bounded by

\[
\|p(r_c)-p(r_{\tilde c})\|_2
\le \sqrt{m-1}B^4 C\delta_c.
\]

For the concatenated features and shared linear head \(W\), with interactions
enabled,

\[
\boxed{
\|\operatorname{logit}_c(x)-\operatorname{logit}_{\tilde c}(x)\|_2
\le \|W\|_2 B^2\delta_c
\sqrt{1+(m-1)B^4C^2}.
}
\]

When pairwise interactions are disabled, the square-root factor is \(1\).
A per-example binary cross-entropy averaged over observed tasks is
1-Lipschitz in the logit vector under the Euclidean norm, so the same right-hand
side bounds its loss difference. This gives a direct structural query-loss
bound for this restricted, aligned relationship-map change.

## Scope and limitations

- Relationship slots must have the same ordering and source/target indices.
- The bound covers changes in \(w_eg_e\), with the same pooled state and same
  linear head. It does not cover changed GINE message-passing edges, changed
  encoder weights, changed pooling, or different relationship dimensions.
- The final LayerNorm bound uses its learned affine parameters and the
  architecture's actual hidden width.
- These bounds can instantiate a direct query-risk structural term for this
  narrow structural edit. They do not establish the theorem's update-gradient
  perturbation constant \(K_g\), contraction of neural adaptation, or an
  overall few-shot transfer guarantee.
- The source code returns constants and labels them by their precise scope; it
  does not claim experimental superiority.
