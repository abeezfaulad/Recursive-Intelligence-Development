# S1 mathematical result: few-shot adaptation stability

**Status:** theorem and proof completed for deterministic gradient descent under explicit uniform assumptions. The theorem is a standard perturbation/stability result, not a claim of a novel RID theorem. No neural-network constants are certified by this document.

## 1. Setup

Fix a task \(\tau\), one support sample \(S_\tau\), and one query sample \(Q_\tau\). The two learners receive exactly the same support and query examples. Their graph representations are \(x_c,x_d\in\mathbb R^m\), with

\[
\delta_x=\|x_c-x_d\|_2,\qquad
d_0=\|\theta_0^c-\theta_0^d\|_2.
\]

The common ambient representation space matters: for a discrete adjacency representation and a continuous relaxation, the model/loss must admit a differentiable extension along the segment joining \(x_c\) and \(x_d\).

Let the empirical support objectives be

\[
F_r(\theta)=\frac1{|S_\tau|}\sum_{z\in S_\tau}
\ell_s(\theta;x_r,z),\qquad r\in\{c,d\}.
\]

Both learners use the same step size \(\alpha\ge0\) and the same number \(K\) of full-batch gradient steps:

\[
\theta_{k+1}^r=\theta_k^r-\alpha\nabla_\theta F_r(\theta_k^r).
\]

## 2. Assumptions

Uniformly over the task, support sample, update steps, and parameter points on the update segments:

**A1 — support-gradient smoothness.** For \(r\in\{c,d\}\),

\[
\|\nabla F_r(\theta)-\nabla F_r(\theta')\|_2
\le \beta\|\theta-\theta'\|_2.
\]

**A2 — representation sensitivity of the support gradient.**

\[
\|\nabla F_c(\theta)-\nabla F_d(\theta)\|_2
\le \kappa\delta_x.
\]

A sufficient differentiable condition for A2 is a uniform mixed-derivative bound

\[
\sup_{x\in[x_c,x_d]}
\|\nabla_x\nabla_\theta F(\theta;x)\|_{\mathrm{op}}
\le\kappa,
\]

where \([x_c,x_d]\) is the line segment in the common ambient representation space.

**A3 — query-loss regularity.** Let \(R_r(\theta)\) be the empirical query risk. Assume

\[
|R_c(\theta)-R_c(\theta')|
\le L_\theta\|\theta-\theta'\|_2
\]

and

\[
|R_c(\theta)-R_d(\theta)|
\le L_x\delta_x.
\]

The constants \(\beta,\kappa,L_\theta,L_x\) must be finite and non-negative.

## 3. Theorem

For every integer \(K\ge0\), define \(q=1+\alpha\beta\). Then

\[
\boxed{
\|\theta_K^c-\theta_K^d\|_2
\le q^K d_0+
\alpha\kappa\delta_x\sum_{j=0}^{K-1}q^j
}
\]

and consequently, if \(\beta>0\),

\[
\boxed{
|R_c(\theta_K^c)-R_d(\theta_K^d)|
\le
L_\theta\left[
q^K d_0+
\frac{\kappa\delta_x}{\beta}(q^K-1)
\right]
+L_x\delta_x.
}
\]

When \(\beta=0\), the continuous limit is

\[
|R_c(\theta_K^c)-R_d(\theta_K^d)|
\le
L_\theta(d_0+K\alpha\kappa\delta_x)+L_x\delta_x.
\]

The bound is conditional on the same support sample and the stated assumptions. If the support sample is random and the assumptions hold uniformly, the same inequality holds conditionally for every realized support sample and therefore also after taking expectations over support sampling and tasks.

## 4. Proof

Let \(d_k=\|\theta_k^c-\theta_k^d\|_2\). Add and subtract \(\nabla F_c(\theta_k^d)\):

\[
\begin{aligned}
d_{k+1}
&=\|\theta_k^c-\theta_k^d
-\alpha(\nabla F_c(\theta_k^c)-\nabla F_d(\theta_k^d))\|_2\\
&\le d_k+\alpha\|\nabla F_c(\theta_k^c)-\nabla F_c(\theta_k^d)\|_2\\
&\quad+\alpha\|\nabla F_c(\theta_k^d)-\nabla F_d(\theta_k^d)\|_2\\
&\le (1+\alpha\beta)d_k+\alpha\kappa\delta_x.
\end{aligned}
\]

Iterating this scalar recurrence gives

\[
d_K\le q^K d_0+\alpha\kappa\delta_x
\sum_{j=0}^{K-1}q^j.
\]

For \(\beta>0\), \(\alpha\sum_{j=0}^{K-1}(1+\alpha\beta)^j
=((1+\alpha\beta)^K-1)/\beta\). For \(\beta=0\), the sum is \(K\). Finally, split the query-risk difference at \(R_c(\theta_K^d)\):

\[
\begin{aligned}
|R_c(\theta_K^c)-R_d(\theta_K^d)|
&\le |R_c(\theta_K^c)-R_c(\theta_K^d)|\\
&\quad+|R_c(\theta_K^d)-R_d(\theta_K^d)|\\
&\le L_\theta d_K+L_x\delta_x.
\end{aligned}
\]

Substitution proves the claim. \(\square\)

## 4A. Optional graph-distance corollary

The theorem as stated contains the initial parameter discrepancy (d_0) as a separate term. To obtain a bound that depends only on the representation gap (delta_x), an additional assumption is required:

**A0 — Lipschitz initialization.** For the initialization map (Theta_0) on the common representation domain,

[
|Theta_0(x_c)-Theta_0(x_d)|_2le L_0|x_c-x_d|_2=L_0delta_x,
]

for a finite (L_0ge0). This is not implied by A1–A3.

Substituting (d_0le L_0delta_x) into the theorem gives, for (eta>0),

[
oxed{
|R_c(	heta_K^c)-R_d(	heta_K^d)|
le
left[
L_	hetaleft(
q^K L_0+rac{kappa}{eta}(q^K-1)
ight)+L_x
ight]delta_x.
}
]

For (eta=0),

[
oxed{
|R_c(	heta_K^c)-R_d(	heta_K^d)|
le
left[L_	heta(L_0+Kalphakappa)+L_xight]delta_x.
}
]

The proof is direct substitution into the already-proved recurrence bound. The implementation helper
`few_shot_transfer_bound_from_initialization_lipschitz` evaluates this corollary, but it still treats (L_0) as caller-supplied; it does not certify A0.

**Why A0 is necessary:** without it, (d_0) is unconstrained by (delta_x). In particular, (delta_x=0) does not force (d_0=0), so no bound that vanishes with (delta_x) can follow from A1–A3 alone.

## 5. What the theorem does and does not say

- It proves *adaptation stability*: close representations and close initial parameters imply bounded divergence after a fixed number of coupled gradient steps, when the constants are valid.
- Without A0, it does not give a bound solely in graph/representation distance; the initial parameter discrepancy (d_0) remains independent.
- It does **not** prove meta-training generalization from previously seen tasks to unseen tasks. It compares two representations on the same task with the same support/query sample; uniform assumptions permit averaging this per-task result over a task distribution, but do not establish that the initializations are close on new tasks.
- It does **not** prove that either learner has low query risk.
- It does **not** prove that RID beats plain GINE, improves generalization, or learns better representations.
- It does **not** apply automatically to Adam, momentum, independent stochastic minibatches, changing support sets, or an optimizer with unmodelled internal state. Such algorithms require an augmented-state stability proof or a separate bound.
- A discrete graph and a continuous graph may be compared only after choosing a common representation and validating the smooth extension and derivative bounds on the full interpolation segment.
- A bound computed from caller-supplied constants is not a certificate that those constants are true.

## 6. Falsifiable obligations for the S1 experiment

1. Freeze the graph representation map and the distance \(\delta_x\).
2. Supply or rigorously upper-bound \(\beta\) and \(\kappa\) over the complete adaptation region, not only at sampled points.
3. Bound the query-loss constants \(L_\theta,L_x\) on the same region.
4. Use identical support examples and a coupled, fixed update schedule for the two learners.
5. Check every observed parameter/query-risk discrepancy against the resulting bound. Any violation falsifies at least one stated assumption, implementation detail, or certificate.
6. Separately test the empirical performance hypothesis against the frozen parameter/compute-matched baselines. Passing this stability theorem is not a substitute for that experiment.

## 7. Implementation

`rid.theory.few_shot_transfer.few_shot_transfer_bound` evaluates the recurrence and query-risk bound from supplied constants. `few_shot_transfer_bound_from_initialization_lipschitz` evaluates the optional A0 corollary. Neither function estimates or certifies any assumption or constant. Unit tests check the recurrence, the \(\beta=0\) limit, zero-step behavior, and invalid inputs.
