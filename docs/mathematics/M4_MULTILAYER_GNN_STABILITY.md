# M4: multi-layer fixed-weight ReLU graph stability

**Status:** deterministic theorem under shared fixed layer weights and
1-Lipschitz, zero-preserving activations. It is not a trainable-GNN guarantee.

## Setup

Let (A_c,A_dinmathbb R^{n	imes n}) be fixed graph propagation operators,
(H_c^{(0)}=H_d^{(0)}=X), and let (W_1,ldots,W_L) be shared fixed weight
matrices with compatible dimensions. Define

[
H_q^{(ell)}
=sigma!left(A_q H_q^{(ell-1)}W_ellight),
qquad qin{c,d},
]

where (sigma) is 1-Lipschitz in the Frobenius norm and
(sigma(0)=0). ReLU satisfies both conditions.

Write
(a_c=|A_c|_2), (a_d=|A_d|_2),
(delta=|A_c-A_d|_2),
(x=|X|_2), and (w_ell=|W_ell|_2).

## Theorem

[
|H_c^{(L)}-H_d^{(L)}|_2
le
delta x
sum_{j=1}^{L}
left(prod_{k=1}^{j-1}a_d w_kight)
w_j
left(prod_{k=j+1}^{L}a_c w_kight).
]

Empty products are one. The same bound holds for the Frobenius norm if all
matrix norms in the derivation are consistently replaced by Frobenius norms
where appropriate; the implementation uses spectral operator norms.

## Proof

Let (D_ell=|H_c^{(ell)}-H_d^{(ell)}|_2). By the 1-Lipschitz property,

[
D_ell
le
|A_cH_c^{(ell-1)}W_ell
-A_dH_d^{(ell-1)}W_ell|_2.
]

Add and subtract (A_cH_d^{(ell-1)}W_ell), then apply submultiplicativity:

[
D_ell
le
a_cw_ell D_{ell-1}
+delta w_ell|H_d^{(ell-1)}|_2.
]

Since (sigma(0)=0) and (sigma) is 1-Lipschitz,

[
|H_d^{(ell-1)}|_2
le
xprod_{k=1}^{ell-1}a_dw_k.
]

Also (D_0=0). Substituting this feature-norm bound into the recurrence and
unrolling it from layer 1 through (L) gives the stated sum: the (j)-th
term is the perturbation introduced at layer (j), propagated through all
later continuous-operator layers.

## Implementation

`multilayer_graph_feature_perturbation_bound` evaluates both fixed-weight
ReLU networks and computes the analytic upper bound. Seeded tests check
100 randomized three-layer cases, the one-layer reduction, identical
operators, and invalid inputs.

## Scope

- The weights are shared and fixed; they are not trained jointly with either
  graph and are not graph-dependent.
- The same propagation operator is reused at each layer.
- Features are shared between the two graphs.
- ReLU is used by the numerical checker. The theorem permits any
  1-Lipschitz zero-preserving activation.
- No population generalization, few-shot adaptation, optimizer stability,
  learned-encoder stability, or empirical RID advantage is established.
- A normalization that depends on the graph must itself be treated as part of
  the operator perturbation; this result does not bound how normalization is
  generated.
