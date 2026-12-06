# M4 corollary: one-layer graph-operator perturbation

**Status:** proved deterministic corollary under a fixed encoder/readout map;
does not cover trainable or nonlinear multi-layer GNN encoders.

## Statement

Let \(A_c,A_d\in\mathbb R^{n\times n}\) be two graph propagation operators,
\(X\in\mathbb R^{n\times d}\) a shared node-feature matrix, and
\(W\in\mathbb R^{d\times h}\) a fixed linear propagation/readout matrix.
Define

\[
Z_c=A_cXW,\qquad Z_d=A_dXW.
\]

Then

\[
\|Z_c-Z_d\|_2
=\|(A_c-A_d)XW\|_2
\le \|A_c-A_d\|_2\|X\|_2\|W\|_2.
\]

If \(W\) is omitted, take \(W=I\) and \(\|W\|_2=1\).

For a support-row selection matrix \(P\), whose rows select support nodes
without duplication, \(\|P\|_2\le1\). Therefore

\[
\|PZ_c-PZ_d\|_2
\le \|A_c-A_d\|_2\|X\|_2\|W\|_2.
\]

## Proof

The equality follows by linearity:

\[
Z_c-Z_d=(A_c-A_d)XW.
\]

The inequality is submultiplicativity of the spectral operator norm:

\[
\|(A_c-A_d)XW\|_2
\le\|A_c-A_d\|_2\|X\|_2\|W\|_2.
\]

A row-selection matrix is a coordinate projection, so its operator norm is
at most one. Applying the same norm inequality to \(P(Z_c-Z_d)\) proves the
support-row statement.

## Connection to the few-shot ridge theorem

Let

\[
\delta_Z=\|PZ_c-PZ_d\|_2,\qquad
B=\max(\|PZ_c\|_2,\|PZ_d\|_2),
\]

and let \(s\) be the support sample count, \(Y=\|y_{\rm sup}\|_2\), and
\(W_*\) a valid bound on the ridge iterates. The M4 gradient-perturbation
term can be bounded by

\[
\varepsilon_g
\le
\frac{\|A_c-A_d\|_2\|X\|_2\|W\|_2}{s}
(2BW_*+Y).
\]

Substitute this value into the existing finite-step or contractive ridge
stability bound. This connects graph-operator distance to the few-shot
parameter-distance and finite-query MSE inequalities.

The implementation helper graph_feature_perturbation_bound computes the
observed feature-operator distance and this algebraic upper bound for finite
matrices. Seeded tests check the inequality and its support-row version.

## Scope limitations

- The graph operators are the actual operators used by propagation (for
  example, already-normalized adjacency matrices). The bound does not
  establish that a chosen normalization is stable as the graph changes.
- X and W are shared and fixed between the two structures.
- The result is linear and deterministic. It does not cover learned,
  structure-dependent weights, nonlinear multi-layer message passing,
  stochastic encoders, or training the encoder jointly with the graph.
- The corollary is a bridge into the existing ridge-readout theorem, not a
  population generalization guarantee and not evidence that one graph
  representation is better.
