# RID theory priority closure: graph-to-gradient, FLIS tails, sequential decisions, evolution, and validation

**Date:** 2026-12-10  
**Status:** conditional mathematical closure package; external review and empirical validation remain open.  
**Companion documents:** [theory audit](RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md), [finite-sample and sequential guarantees](FINITE_SAMPLE_AND_SEQUENTIAL_GUARANTEES.md).

This document closes the six ordered theory priorities as far as mathematics can legitimately close them. A conditional theorem is not a certificate that the current implementation satisfies its assumptions. Empirical questions and originality questions are not algebraic proof obligations and are assigned explicit replacement criteria.

## Priority 1 — Graph distance to learned-encoder gradient discrepancy

### 1.1 Why the old fixed-weight result was insufficient

The fixed-weight GNN stability results bound encoder output changes when graph propagation operators change. They do not by themselves bound gradients with respect to trainable encoder parameters. Few-shot adaptation depends on those gradients, so an additional Jacobian-stability premise is necessary.

### 1.2 Setup

Let \(G,H\) be two graph structures with a declared common node correspondence, and let \(d_G(G,H)\) be a nonnegative graph discrepancy. For a shared parameter vector \(\theta\in\Theta\subseteq\mathbb R^p\), let

\[
f_G(\theta),f_H(\theta)\in\mathbb R^q
\]

be encoder outputs on the same aligned input features. Let \(J_G(\theta)=D_\theta f_G(\theta)\) and \(J_H(\theta)=D_\theta f_H(\theta)\). All norms below are Euclidean vector norms and their induced operator norms.

For a fixed support observation \(y\), define

\[
\mathcal L_G(\theta;y)=\ell(f_G(\theta),y),\qquad
\mathcal L_H(\theta;y)=\ell(f_H(\theta),y).
\]

Assume uniformly for every \(\theta\in\Theta\) and every admissible paired support observation:

- **E1 — Encoder output stability**
  \[
  \|f_G(\theta)-f_H(\theta)\|\le K_0d_G(G,H).
  \]
- **E2 — Encoder Jacobian stability**
  \[
  \|J_G(\theta)-J_H(\theta)\|_{\rm op}\le K_1d_G(G,H).
  \]
- **E3 — Jacobian bound**
  \[
  \|J_H(\theta)\|_{\rm op}\le B_J.
  \]
- **E4 — Loss regularity.** On a convex set containing the complete encoder-output region and every line segment between paired outputs,
  \[
  \|\nabla_z\ell(z,y)\|\le G_\ell,\qquad
  \|\nabla_z^2\ell(z,y)\|_{\rm op}\le H_\ell.
  \]

These are uniform bounds over the full parameter region traversed by both learners, not estimates at one observed parameter vector.

### 1.3 Theorem 1.1 — Graph-to-gradient discrepancy

Under E1–E4, for every \(\theta\in\Theta\),

\[
\boxed{
\|\nabla_\theta\mathcal L_G(\theta;y)
-\nabla_\theta\mathcal L_H(\theta;y)\|
\le
\left(K_1G_\ell+B_JH_\ell K_0\right)d_G(G,H).
}
\]

For a mean support loss over \(s\) paired observations, the same bound holds if E1–E4 hold uniformly for every observation.

**Proof.** By the chain rule,

\[
\nabla_\theta\mathcal L_G=J_G^\top\nabla_z\ell(f_G,y),
\qquad
\nabla_\theta\mathcal L_H=J_H^\top\nabla_z\ell(f_H,y).
\]

Add and subtract \(J_H^\top\nabla_z\ell(f_G,y)\):

\[
\begin{aligned}
\|\nabla_\theta\mathcal L_G-\nabla_\theta\mathcal L_H\|
&\le
\|J_G-J_H\|_{\rm op}\|\nabla_z\ell(f_G,y)\|\\
&\quad+\|J_H\|_{\rm op}
\|\nabla_z\ell(f_G,y)-\nabla_z\ell(f_H,y)\|.
\end{aligned}
\]

E2 and the gradient bound in E4 bound the first term by \(K_1G_\ell d_G\). The Hessian bound in E4 makes \(\nabla_z\ell\) \(H_\ell\)-Lipschitz on the relevant region. E1 and E3 therefore bound the second term by \(B_JH_\ell K_0d_G\). Adding the terms proves the claim. For a mean loss, apply the per-example inequality and the triangle inequality to the average. \(\square\)

### 1.4 Corollary 1.2 — Learned-encoder few-shot stability

Suppose the continuous/discrete learners use the same support examples, common parameter coordinates, and the same minibatch/randomness at every step. Suppose their discrete-structure gradients are \(L_t\)-Lipschitz on a common trajectory region. If E1–E4 hold uniformly there, then the finite-horizon nonconvex adaptation theorem applies with

\[
\varepsilon_t=K_{\nabla}\,d_G(G,H),\qquad
K_{\nabla}=K_1G_\ell+B_JH_\ell K_0.
\]

Consequently,

\[
\|\theta_{G,T}-\theta_{H,T}\|
\le
\left(\prod_{s=0}^{T-1}(1+\eta_sL_s)\right)d_0
+
K_{\nabla}d_G(G,H)
\sum_{k=0}^{T-1}\eta_k
\prod_{s=k+1}^{T-1}(1+\eta_sL_s).
\]

If query risk is \(L_Q\)-Lipschitz in parameters and its direct graph dependence is \(K_Rd_G\)-Lipschitz, add the corresponding direct-risk term exactly as in the companion nonconvex stability corollary.

**Proof.** Theorem 1.1 supplies the cross-structure gradient discrepancy premise \(\varepsilon_t\). Substitute it into the already-proved finite-horizon recurrence. \(\square\)

### 1.5 How E1–E3 can be certified for a smooth message-passing network

For a specified finite architecture, E1–E3 can be bounded using operator norms and chain-rule bounds if all of the following are declared and certified:

1. A fixed node correspondence and bounded input features.
2. Propagation matrices \(P_G,P_H\) with bounded operator norms and a certified inequality \(\|P_G-P_H\|_{\rm op}\le c_Pd_G(G,H)\). Any graph-dependent normalization is included in this inequality.
3. Shared trainable weights constrained to a compact norm-bounded parameter set.
4. Activations with bounded first and second derivatives on the full preactivation range.
5. A fixed differentiable pooling/readout map with bounded first and second derivatives.
6. A common parameterization and an explicit bound on the full reachable parameter region.

For each architecture, propagate bounds for the forward state and its parameter Jacobian layer by layer. The first-order recurrence certifies E1; differentiating the layer recurrence with respect to parameters and bounding the resulting mixed graph/parameter derivatives certifies E2. These constants can be obtained conservatively by interval arithmetic, symbolic norm propagation, or validated automatic differentiation. Ordinary autodiff values at sampled points are not uniform certificates.

**Activation boundary.** ReLU is not twice continuously differentiable at zero. A global E2 certificate across graph perturbations that can cross ReLU activation boundaries does not follow from smooth-activation calculus. It requires either a certified fixed activation pattern with a positive margin, a separate nonsmooth generalized-derivative argument, or a smooth activation and a new bound. The same caution applies to max pooling, hard thresholding, discrete categorical edits, and graph normalization with changing degree support.

**Current RID applicability:** not certified. The theorem is a general bridge, not evidence that the current molecular GINE route or any current model satisfies E1–E4. The retired GOOD-PCBA path must not be revived to instantiate it. A lawful independent benchmark and an architecture-specific certificate are required.

## Priority 2 — FLIS approximation and derivative certificate

### 2.1 Exact finite-set FLIS is the fallback, not an approximation

For any finite intervention set \(N\), the Boolean-lattice Möbius coefficients reconstruct the supplied coalition table exactly. This requires \(2^{|N|}\) coalition evaluations but no smoothness, interpolation, neural-network differentiability, or third-derivative certificate. When the continuous relaxation is not defensible, exact finite-set FLIS is the mathematically correct replacement.

### 2.2 Conditional smooth approximation

For a declared \(C^3\) relaxation \(L(a)\) whose Boolean corners reproduce the coalition losses, the Taylor remainder theorem in the companion specification is valid if

\[
\sup_{a\in[0,1]^n}\|D^3L(a)\|_{\rm op}\le M_3
\]

is certified over the entire cube. The implicit-function theorem in the finite-sample supplement provides one route for a strongly convex ridge adaptation problem: certify uniform derivatives of the support design \(Z(a)\), a positive lower Hessian eigenvalue, a uniform solution norm, and derivatives of the query loss. It then supplies a valid \(M_3\) for the FLIS Taylor envelope.

This is a conditional certificate route, not a generic guarantee for arbitrary learned encoders. In particular, ReLU boundary crossings, categorical graph edits without a semantically valid relaxation, and an unbounded or singular adaptation Hessian invalidate that route.

### 2.3 Decision rule

- Use exact finite-set FLIS when the intervention universe is small enough.
- Use a derivative approximation only when corner consistency and every required uniform derivative bound are independently certified.
- If the derivative certificate is unavailable, label the result exploratory and do not use its approximation error as a commit guarantee.
- Do not infer a global third-derivative bound from a baseline Hessian, sampled finite differences, or a fitted local polynomial.

**Disposition:** the mathematical route is proved conditionally; a numerical \(M_3\) certificate for the current RID encoder is not established. The universal claim is replaced by exact finite-set FLIS or a certified smooth subclass.

## Priority 3 — High-order FLIS interaction-tail certificate

### 3.1 Integral representation

Let \(V:[0,1]^n\to\mathbb R\) be \(C^k\), and suppose its Boolean-corner values are the coalition improvement table. For a nonempty subset \(B\subseteq N\), write \(k=|B|\) and define the mixed partial derivative

\[
\partial_BV(a)=\prod_{i\in B}\frac{\partial}{\partial a_i}V(a).
\]

The order of the distinct-coordinate derivatives is immaterial under the \(C^k\) assumption.

### 3.2 Theorem 3.1 — Finite-difference integral identity

For every nonempty \(B\),

\[
\boxed{
\Delta(B)=
\int_{[0,1]^{|B|}}
\partial_BV(a_B,0_{-B})\,da_B.
}
\]

**Proof.** For one coordinate, the fundamental theorem of calculus gives \(V(1)-V(0)=\int_0^1\partial_iV(t)\,dt\). Apply this identity successively to each coordinate in \(B\). Each application replaces a difference between the coordinate-one and coordinate-zero faces by an integral of the corresponding partial derivative. Expanding the resulting iterated difference gives exactly the alternating Boolean-corner sum defining \(\Delta(B)\). Continuity of the mixed partials permits the iterated integral and yields the displayed formula. \(\square\)

### 3.3 Theorem 3.2 — Certified omitted-order tail

Fix a target coalition \(A\subseteq N\), let \(m=|A|\), and truncate at order \(r<m\). Suppose that for every \(B\subseteq A\) with \(|B|=k>r\), a valid deterministic certificate \(M_B\) satisfies

\[
\sup_{a_B\in[0,1]^k}
|\partial_BV(a_B,0_{-B})|\le M_B.
\]

Then the omitted FLIS tail obeys

\[
\boxed{
\left|
\sum_{\substack{B\subseteq A\\|B|>r}}\Delta(B)
\right|
\le
\beta_r(A):=
\sum_{\substack{B\subseteq A\\|B|>r}}M_B.
}
\]

If a common order-wise envelope \(M_k\) is certified for every \(k\)-subset of \(A\), then

\[
\boxed{
\beta_r(A)\le
\sum_{k=r+1}^{m}{m\choose k}M_k.
}
\]

**Proof.** By Theorem 3.1 and the triangle inequality,

\[
|\Delta(B)|
\le\int_{[0,1]^k}|\partial_BV(a_B,0_{-B})|\,da_B
\le M_B,
\]

because the integration cube has unit volume. Sum this inequality over all omitted subsets \(B\). Grouping by cardinality gives the order-wise expression. \(\square\)

### 3.4 Tail envelopes and computability

A useful certificate is an explicit decaying envelope, for example \(M_k\le Cq^k\) with certified \(C\ge0\) and \(0\le q<1\). It yields

\[
\beta_r(A)\le C\sum_{k=r+1}^{m}{m\choose k}q^k.
\]

This bound is finite and computable, although it need not be small when \(mq\) is large. A stronger model-specific derivative envelope may be used when justified. The constants must be validated over the complete intervention cube, not estimated only at the baseline.

For a discrete-only coalition table with no defensible continuous relaxation, this derivative route is unavailable. The universal bounded-table inequality remains valid but often vacuous: if \(V(C)\in[-1,1]\), then \(|\Delta(B)|\le 2^{|B|}\), so the absolute omitted tail is at most \(\sum_{k=r+1}^{m}{m\choose k}2^k\). This does not certify a small tail. Exact full-order FLIS is the safe alternative.

### 3.5 Corollary 3.3 — Valid truncated future-benefit lower bound

Combine Theorem 3.2 with the finite-sample coalition concentration result. If all coalition improvements are sampled on independent bounded task units, and the derivative tail certificate \(\beta_r(A)\) is deterministic and valid, then with the same confidence event as the coalition concentration theorem,

\[
V_F(A)\ge
\widehat V_r(A)
-\epsilon_{\mathrm{tasks}}
\sum_{k=1}^{r}{|A|\choose k}(2^k-1)
-\beta_r(A).
\]

Here epsilon_tasks is the uniform coalition concentration radius computed from the number of independent task-sampling units (not the size of coalition A). The statistical coalition-estimation error and deterministic omitted-order error are separate terms. If the tail certificate is estimated statistically rather than deterministic, its failure probability must receive its own error allocation.

**Disposition:** the omitted-tail theorem is now proved under an explicit derivative envelope. A useful numeric envelope for the current RID encoder is not available; therefore no truncated-FLIS acceptance guarantee is currently authorized.

## Priority 4 — Sequential inference and commit-path safety

### 4.1 What is already proved

The companion finite-sample supplement proves simultaneous all-round coverage under the schedule

\[
\delta_t=\frac{6\delta}{\pi^2t^2},\qquad
\sum_{t=1}^{\infty}\delta_t=\delta,
\]

provided every round's candidate is frozen before fresh, conditionally independent, bounded validation units are sampled. Future gain and retention damage each receive half of the round budget. The resulting bounds imply per-commit true gain and retention claims on one simultaneous coverage event.

The repository currently has standalone sequential_hoeffding_bounds and sequential_empirical_bernstein_bounds helpers. They calculate a round's bounds but do not persist round state, verify sample freshness, enforce candidate freezing, or wrap the atomic commit path. Thus the theorem is proved, but the current engine does not yet enforce it.

### 4.2 Required sequential commit protocol

A future integrated API must fail closed unless all of the following are supplied and validated:

1. A durable monotonically increasing round index allocated before validation.
2. A frozen candidate digest and frozen evaluator/configuration digest recorded before the validation sample is opened.
3. A unique validation-source identifier and unique independent sampling-unit identifiers; previously consumed identifiers are rejected.
4. A declared target population, independent sampling unit, deterministic outcome ranges, and sampling design.
5. Alpha allocation computed from the durable round index, not caller-selected after observing outcomes.
6. A valid future-gain lower bound and retention-damage upper bound.
7. A single transaction that atomically records the round as consumed and commits the candidate only if all structural, utility, retention, and version checks pass.
8. An abstention path that still records the round and consumes its alpha allocation, so a failed attempt cannot be repeated with the same round budget or holdout.

The round ledger must be durable and protected against concurrent writers. If the system cannot establish a fresh independent unit or the candidate/configuration digest does not match the pre-validation record, it must abstain. A plain integer argument and an in-memory set are not sufficient for multi-process or crash-safe guarantees.

### 4.3 Why this is not implemented by the current helper

A confidence-bound function cannot know whether an observation was reused, whether a candidate was changed after seeing the data, or whether a caller's source labels refer to independent units. These are protocol properties requiring persistent provenance and transaction integration. The correct replacement for an unverified sequential claim is: “the helper computes a mathematically valid round bound under caller-enforced assumptions,” not “the engine provides time-uniform safe self-improvement.”

**Disposition:** the sequential theorem is closed; integration and durable freshness enforcement remain an engineering blocker. No repeated-round commit guarantee is claimed for the current API.

## Priority 5 — Recursive evolution convergence

### 5.1 Correct potential

For fixed future and retention populations, define

\[
\Phi(S)=-J_F(S)-\rho J_O(S).
\]

For a transition \(S_t\to S_{t+1}\), define true net utility \(U_t\) and nonnegative cost \(C_t\) as in the companion supplement. The exact identity is

\[
\Phi(S_{t+1})-\Phi(S_t)=U_t+C_t.
\]

This identity is algebraic. It does not say that a noisy estimate of utility is true utility.

### 5.2 Theorem 5.1 — Finite commits under a positive utility margin

Suppose risks are in \([0,1]\), \(\rho\ge0\), every committed transition has true \(U_t\ge\eta>0\), and \(C_t\ge0\). Then the number \(T\) of committed transitions is bounded by

\[
\boxed{T\le\left\lfloor\frac{1+\rho}{\eta}\right\rfloor.}
\]

**Proof.** The potential lies in \([-(1+\rho),0]\). Each commit increases it by \(U_t+C_t\ge\eta\). After \(T\) commits the total increase is at least \(T\eta\), but cannot exceed \(1+\rho\). Rearranging gives the bound. \(\square\)

If only \(U_t>0\) is known, without a uniform margin, bounded potential implies \(\sum_t(U_t+C_t)<\infty\) and \(U_t\to0\); it does not imply finite termination. If a valid sequential confidence procedure gives simultaneous true-positive utility for all accepted commits with probability at least \(1-\delta\), then the same potential theorem holds on that event, and the finite-commit bound holds if the positive margin \(\eta\) is also enforced.

### 5.3 Impossibility boundary

No convergence theorem follows from an estimated score that can decrease the true potential. Nor does monotone potential ascent imply a global optimum when the state space is infinite, the potential has flat regions, or admissible transitions are incomplete. The current RID engine does not yet establish a true potential, a uniform positive utility margin, or a sequentially valid commit stream. The correct present claim is conditional per-transition safety and versioned rollback, not guaranteed recursive convergence or autonomous self-improvement.

**Disposition:** the strongest valid convergence/termination theorem is established conditionally. The universal autonomous-convergence claim is replaced by bounded-potential ascent under true utility certificates.

## Priority 6 — Future-task benefit and originality

### 6.1 This is not a theorem-only question

Whether RID improves unseen-task learning is an empirical estimand. No algebraic manipulation can establish that the actual RID implementation beats a comparator on an unspecified future-task distribution. The universal superiority claim is rejected.

### 6.2 Confirmatory estimand

Freeze a lawful task population \(P_F\), a task-cluster sampling unit, learner initialization, support/query construction, candidate generation, adaptation budget, and all hyperparameters before opening confirmatory query labels.

For each independent task cluster \(i\), evaluate RID and every comparator on the same task split and paired random seeds. Let

\[
D_i=L_i(\text{baseline})-L_i(\text{RID}),
\]

where positive values favor RID. The confirmatory estimand is

\[
\mu_D=\mathbb E_{i\sim P_F}[D_i].
\]

If multiple seeds or graphs within one scaffold/family are dependent, aggregate them to the predeclared independent cluster unit before inference. Do not treat correlated graphs, episodes, or seeds as independent sample size.

### 6.3 Finite-sample design lower bound

If independent cluster-level paired differences satisfy \(D_i\in[-1,1]\), then Hoeffding's inequality gives

\[
\Pr(\mu_D<\bar D-\epsilon)\le
\exp(-n\epsilon^2/2).
\]

Thus a one-sided lower bound with failure probability \(\alpha\) is

\[
\mu_D\ge\bar D-\sqrt{\frac{2\log(1/\alpha)}{n}}
\]

with probability at least \(1-\alpha\). To make the radius no greater than a predeclared practical margin \(m>0\), a sufficient sample size is

\[
\boxed{n\ge\frac{2}{m^2}\log\frac1\alpha.}
\]

For \(M\) predeclared confirmatory comparisons, Bonferroni gives the conservative sufficient condition \(n\ge 2m^{-2}\log(M/\alpha)\) for all one-sided bounds. This is a design bound, not a power calculation; actual power depends on the variance and effect distribution. A blinded pilot may estimate nuisance variance, but confirmatory task/query labels must remain untouched.

### 6.4 Minimum confirmatory protocol

- Use lawful, licensed, attributable datasets only. GOOD-PCBA is retired and excluded; do not revive it. Do not treat OGB MolHIV as approved confirmatory evidence.
- Pre-register the task population, independent cluster unit, split/family isolation, hypotheses, practical margins, sample-size calculation, exclusion rules, and analysis code.
- Compare no-change, random structural intervention, strongest simple heuristic, matched conventional graph-structure-learning or continual-graph-learning baselines, and RID under equal data, compute, and tuning budgets.
- Separate discovery tasks from confirmatory tasks. Freeze the candidate policy before confirmatory query evaluation.
- Report mean paired difference, confidence bound, effect distribution, cluster count, abstention rate, retention harm, compute, memory, and all failed or inconclusive comparisons.
- Require independent replication on a distinct lawful task family and a second implementation/reviewer.
- Declare “not established” if the lower confidence bound does not exceed the predeclared practical margin, if data rights fail, or if leakage/freshness cannot be audited.

### 6.5 Novelty is a separate review obligation

A theorem can be correct and still be established mathematics. RID's exact Möbius transform, Shapley allocation, concentration bounds, implicit-function derivatives, and potential arguments are not novelty claims. Novelty requires a systematic comparison of the exact end-to-end method with graph structure learning/rewiring, meta-learning, continual graph learning, safe policy improvement, Shapley interaction methods, and adaptive data analysis. Until that review identifies a precise difference and an independent reviewer agrees, use “proposed framework/hypothesis,” not “novel theory” or “first.”

**Disposition:** future-task benefit and novelty cannot be proven from the current repository. The unsupported claim is replaced with a preregistered confirmatory estimand and falsifiable acceptance rule.

## Consolidated six-priority status

| Priority | Strongest defensible result | Remaining blocker |
|---|---|---|
| 1. Graph distance to gradient discrepancy | Theorem 1.1 and nonconvex few-shot corollary | Architecture-specific uniform E1–E4 certificate |
| 2. FLIS approximation | Exact finite-set fallback; conditional implicit-function \(M_3\) certificate route | Numerical \(M_3\) for a lawful actual encoder |
| 3. High-order tail | Theorems 3.1–3.2 and truncated lower bound | Valid useful derivative envelope \(M_k\) |
| 4. Sequential decisions | All-round alpha-spending theorem | Durable round/source ledger and atomic engine integration |
| 5. Recursive convergence | Bounded-potential and positive-margin finite-commit theorem | True sequentially certified utility and enforced potential |
| 6. Future-task benefit | Preregistered paired-cluster estimand and finite-sample design bound | Independent lawful confirmatory experiment and replication |

## Final claim policy

RID may claim that it has a mathematically specified structural-intervention framework with exact finite-set interaction analysis and several conditional stability, approximation, inference, and potential results. It may not claim that the current implementation satisfies every theorem assumption, that recursive self-improvement is guaranteed, that FLIS truncation is certified without a tail envelope, that current sequential commits have all-round coverage, that RID improves future tasks, or that the method is novel.

Every remaining item in the table is an explicit certificate, engineering, empirical, or independent-review task—not a theorem silently assumed true.
