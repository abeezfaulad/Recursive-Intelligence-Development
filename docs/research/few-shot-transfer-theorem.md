# Few-shot transfer theorem: formal statement and audit

## 1. Scope

This note formalizes a deliberately narrow stability result for few-shot adaptation
with two graph-derived feature representations. It does **not** prove that RID
improves learning, that continuous graphs are always better than discrete graphs,
or that a trained deep GNN is stable under arbitrary graph changes.

## 2. Setup

Fix one future task. The same support inputs and labels are supplied to both
systems. Let

- (Z_c\in\mathbb R^{s\times p}) be the continuous-graph support design matrix;
- (Z_d\in\mathbb R^{s\times p}) be the discrete-graph support design matrix;
- (y\in\mathbb R^s) be the common support-label vector;
- (w_0\in\mathbb R^p) be the common initialization;
- (s\ge1) be the number of support examples;
- (\lambda>0) be an L2 regularization coefficient.

For (g\in\{c,d\}), define the ridge objective

\[
F_g(w)=\frac{1}{2s}\|Z_gw-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2.
\]

The gradient update is

\[
w_{k+1}^g=w_k^g-\alpha\nabla F_g(w_k^g).
\]

Assume the iterates under consideration obey (\|w_k^c\|_2,\|w_k^d\|_2\le W),
and that

\[
\|Z_c\|_2,\|Z_d\|_2\le B,\qquad
\|Z_c-Z_d\|_2\le\delta_Z,\qquad
\|y\|_2\le Y.
\]

## 3. Gradient mismatch lemma

For every (w) with (\|w\|_2\le W),

\[
\begin{aligned}
\|\nabla F_c(w)-\nabla F_d(w)\|_2
&=\frac1s\| (Z_c^TZ_c-Z_d^TZ_d)w
 -(Z_c-Z_d)^Ty\|_2\\
&\le\frac{\delta_Z}{s}(2BW+Y)
=:\varepsilon_g.
\end{aligned}
\]

The inequality follows by writing
(Z_c^TZ_c-Z_d^TZ_d=Z_c^T(Z_c-Z_d)+(Z_c-Z_d)^TZ_d)
and applying the operator-norm bounds.

The discrete objective has gradient Lipschitz constant

\[
L\le\frac{B^2}{s}+\lambda.
\]

## 4. Few-step stability theorem

**Theorem (finite-step representation stability).** Under the setup and
assumptions above, if both systems start from the same initialization
(w_0^c=w_0^d), then for every (K\ge0),

\[
\boxed{
\|w_K^c-w_K^d\|_2
\le
\frac{\varepsilon_g}{L}
\left((1+\alpha L)^K-1\right)
}
\]

for (L>0) and (alpha\ge0).

**Proof.** Let (d_k=\|w_k^c-w_k^d\|_2). Add and subtract
\(\nabla F_d(w_k^c)\), then use the (L)-Lipschitz property of
\(\nabla F_d\) and the gradient mismatch lemma:

\[
\begin{aligned}
d_{k+1}
&\le d_k+\alpha\|\nabla F_c(w_k^c)-\nabla F_d(w_k^d)\|_2\\
&\le(1+\alpha L)d_k+\alpha\varepsilon_g.
\end{aligned}
\]

Since (d_0=0), summing the geometric recurrence gives the boxed result.
\(\square\)

## 5. Contractive refinement

Both objectives are (\lambda)-strongly convex. Their smoothness constants
are at most (L_* = B^2/s+\lambda). If

\[
0<\alpha<\frac{2}{L_*},
\]

gradient descent on the discrete quadratic is contractive with

\[
q=\max\{|1-\alpha\lambda|,|1-\alpha L_*|\}<1.
\]

The same argument gives the sharper conditional bound

\[
\boxed{
d_K\le\frac{\alpha\varepsilon_g(1-q^K)}{1-q}.
}
\]

This is a stability statement for regularized linear adaptation, not a theorem
for arbitrary nonconvex neural networks.

## 6. What the theorem establishes—and what it does not

It establishes: if graph-derived support features are close in operator norm,
feature norms and support labels are bounded, and adaptation follows the stated
regularized gradient procedure, then the two adapted parameter vectors remain
close for a finite number of steps. A contractive version is available for this
strongly convex ridge setting.

It does **not** establish:

- that either system has low query loss;
- that continuous representations outperform discrete representations;
- that the representation mismatch is small for a particular graph pipeline;
- that a finite support set estimates the future-task distribution well;
- that the result applies unchanged to ReLU GNNs, attention networks, or
  arbitrary nonconvex optimizers;
- that RID's five-module architecture is mathematically novel.

To transfer this parameter bound into a query-loss bound, one must additionally
bound query feature norms, query labels/residuals, and the difference between
the two query representations. To make a population few-shot claim, one also
needs a task-sampling/generalization argument.

## 7. Numerical falsification protocol

The companion benchmark `rid.benchmarks.gnn_fewshot` constructs a one-layer
message-passing model with a ridge-adapted linear readout. It compares weighted
continuous graph propagation with thresholded discrete propagation on identical
few-shot tasks. It records query loss, parameter distance, graph mismatch, and
the theorem's computed upper bound. Any observed violation of the bound under
the declared finite-precision protocol is a bug or a falsifying counterexample
that must be investigated—not hidden.

## 8. Scientific status

The proof is a standard stability derivation from smooth strongly convex
optimization and operator-norm perturbation bounds. It is not claimed as a new
mathematical primitive. The possible RID contribution would have to be a
validated architecture and empirical method that uses such bounds to choose
structural changes beneficially on future tasks. That claim remains unproven.


## 9. A finite-query loss bridge

The parameter-stability theorem alone does not imply that query losses are
close. A deterministic finite-query bridge can be stated with additional
query-side assumptions and quantities.

Let `Q_c` and `Q_d` be the two query design matrices in `R^(m×p)`, let
`w_c` and `w_d` be the adapted readouts in `R^p`, and let the same query-label
vector `y` in `R^m` be used for evaluation only. Define `r_c = Q_c w_c - y`
and `r_d = Q_d w_d - y`. Then

\[
\begin{aligned}
\|Q_cw_c-Q_dw_d\|_2
&\le \|Q_c\|_2\|w_c-w_d\|_2
  +\|Q_c-Q_d\|_2\|w_d\|_2,\\
|\operatorname{MSE}_c-\operatorname{MSE}_d|
&\le \frac{\|r_c\|_2+\|r_d\|_2}{m}
\left(
\|Q_c\|_2\|w_c-w_d\|_2
+\|Q_c-Q_d\|_2\|w_d\|_2
\right).
\end{aligned}
\]

The first line follows by adding and subtracting `Q_c w_d` and applying
the operator-norm inequality. For the second line, use the difference-of-squares
bound `| ||r_c||_2^2 - ||r_d||_2^2 | ≤ (||r_c||_2 + ||r_d||_2) ||r_c-r_d||_2`,
and note that `r_c-r_d = Q_c w_c - Q_d w_d`.

This is a finite-sample deterministic inequality, not a population
generalization theorem. It requires the query representations and residual
norms to be bounded or measured. Query labels may be used for final evaluation
only; they must not influence adaptation, proposal generation, or model
selection. The implementation helper
`query_mse_stability_bound` checks the inequality numerically on supplied
finite arrays. That check is software evidence, not an independent proof
review or a claim about unseen-task generalization.


## General finite-horizon nonconvex extension

The companion [RID theory audit and replacement programme](../mathematics/RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md) states a finite-horizon perturbation theorem for potentially nonconvex gradient updates. It removes the contraction/strong-convexity premise but requires a uniform gradient-Lipschitz constant and a uniform cross-structure gradient-discrepancy bound on the entire trajectory region. This does not derive that discrepancy from graph distance and does not establish current-RID applicability.
