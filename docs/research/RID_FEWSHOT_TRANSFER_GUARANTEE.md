# RID few-shot transfer guarantee: assumptions, theorem, and FLIS selection

**Status:** conditional mathematical result and proof sketch for research review.  
**Scope:** deterministic adaptation stability plus a separate statistical query-sampling bound.  
**Claim boundary:** this result does not establish that the current RID implementation satisfies its assumptions, nor that RID outperforms an existing learner.

## 1. Question and notation

Let \(G_c\) and \(G_d\) be two graph-derived structures, with structural distance
\[
d_G = d(G_c,G_d) \geq 0.
\]
For a future task \(\tau\), both systems receive exactly the same support set
\(D^\tau_{\rm support}\). The query set is held out from adaptation and is used
only to evaluate the adapted systems.

Both systems use a common, aligned parameter space \(\Theta\subseteq\mathbb R^p\).
Write their support objectives as \(L_c^\tau(\theta)\) and
\(L_d^\tau(\theta)\), and define one adaptation step by
\[
T_j^\tau(\theta)=\theta-\eta\nabla L_j^\tau(\theta),
\qquad j\in\{c,d\}.
\]
After \(T\) steps,
\(\theta_{j,T}^\tau=(T_j^\tau)^T(\theta_{j,0})\).
Let \(R_j^\tau(\theta)\) be the population query risk for structure \(G_j\).

The parameter alignment is substantive: if the two systems have unrelated parameter
coordinates, the Euclidean distance between their parameters is not meaningful.
A valid comparison needs a specified common parameterization or an explicit
alignment map with its own error bound.

## 2. Assumptions

All constants below must hold uniformly over the support sets/tasks and parameter
region used in the theorem.

**A1 — Shared task information.** Both systems receive the same support examples,
labels, preprocessing, task definition, and adaptation budget. Query examples and
labels are not used by the adaptation map, candidate selection, or stopping rule.

**A2 — Common parameter space and invariant region.** Both iterates remain in a
common set \(\Theta_0\), and both update maps are defined there.

**A3 — Contractive adaptation.** There is a \(q\in[0,1)\) such that
\[
\|T_c^\tau(x)-T_c^\tau(y)\|_2\le q\|x-y\|_2
\quad\text{for all }x,y\in\Theta_0.
\]
This is an assumption on the actual update map, not a consequence of graph
similarity. It can be established, for example, for gradient descent on a
\(\mu\)-strongly convex, \(L\)-smooth support objective with a step size in
\(0,2/L\), where
\[
q=\max\{|1-\eta\mu|,|1-\eta L|\}<1.
\]
For nonconvex neural objectives, this contraction condition generally needs a
separate local/invariant-region proof; it must not be presumed.

**A4 — Structural perturbation of the update.** There is a constant \(K_g\ge0\)
such that
\[
\sup_{\theta\in\Theta_0}
\|T_c^\tau(\theta)-T_d^\tau(\theta)\|_2
\le \eta K_g d_G.
\]
For plain gradient steps, a sufficient condition is
\[
\sup_{\theta\in\Theta_0}
\|\nabla L_c^\tau(\theta)-\nabla L_d^\tau(\theta)\|_2
\le K_g d_G.
\]
This is the crucial bridge from graph distance to learning dynamics. A graph
metric alone does not imply it.

**A5 — Query-risk regularity.** The continuous-structure query risk is
\(L_Q\)-Lipschitz in parameters:
\[
|R_c^\tau(x)-R_c^\tau(y)|\le L_Q\|x-y\|_2,
\]
and the direct structural change in query risk is bounded by
\[
\sup_{\theta\in\Theta_0}
|R_c^\tau(\theta)-R_d^\tau(\theta)|
\le K_R d_G.
\]
The second condition matters when the graph representation changes the query
predictor or query distribution directly, even at the same parameter vector.

**A6 — Initial-state control.** The initial discrepancy is known:
\[
d_0=\|\theta_{c,0}^\tau-\theta_{d,0}^\tau\|_2.
\]
A graph-proportional corollary additionally assumes \(d_0\le K_0d_G\).
Identical initialization is the special case \(d_0=0\).

## 3. Few-shot adaptation stability theorem

**Theorem 1 (finite-step structural transfer stability).** Under A1–A6, after
\(T\) matched support-only adaptation steps,
\[
\boxed{
\|\theta_{c,T}^\tau-\theta_{d,T}^\tau\|_2
\le q^T d_0+
\eta K_gd_G\frac{1-q^T}{1-q}.
}
\]
Consequently,
\[
\boxed{
|R_c^\tau(\theta_{c,T}^\tau)
 -R_d^\tau(\theta_{d,T}^\tau)|
\le
L_Qq^Td_0+
\left(
L_Q\eta K_g\frac{1-q^T}{1-q}+K_R
\right)d_G.
}
\]

If \(d_0\le K_0d_G\), then the full query-risk discrepancy is at most
\[
\left[
L_Qq^TK_0+
L_Q\eta K_g\frac{1-q^T}{1-q}+K_R
\right]d_G.
\]
Thus close structures imply close future-task query risks only when the update,
initialization, and query-risk regularity conditions also hold.

### Proof

Set \(e_t=\|\theta_{c,t}^\tau-\theta_{d,t}^\tau\|_2\). Insert and subtract
\(T_c^\tau(\theta_{d,t}^\tau)\), then apply A3 and A4:
\[
\begin{aligned}
e_{t+1}
&=\|T_c^\tau(\theta_{c,t})-T_d^\tau(\theta_{d,t})\|_2\\
&\le \|T_c^\tau(\theta_{c,t})-T_c^\tau(\theta_{d,t})\|_2
 +\|T_c^\tau(\theta_{d,t})-T_d^\tau(\theta_{d,t})\|_2\\
&\le qe_t+\eta K_gd_G.
\end{aligned}
\]
Iterating this scalar recurrence gives
\[
e_T\le q^Te_0+\eta K_gd_G\sum_{s=0}^{T-1}q^s
=q^Td_0+\eta K_gd_G\frac{1-q^T}{1-q}.
\]
For the query risk, add and subtract
\(R_c^\tau(\theta_{d,T}^\tau)\), then apply A5:
\[
|R_c(\theta_{c,T})-R_d(\theta_{d,T})|
\le L_Qe_T+K_Rd_G.
\]
Substitution proves the result. \(\square\)

### What the theorem does not say

- It does not say graph similarity alone guarantees similar adaptation.
- It does not prove A3 for arbitrary nonconvex neural networks.
- It does not prove that a particular graph distance controls gradient discrepancy;
  that is a model-specific lemma that must be measured or proved.
- It does not imply better performance: it bounds a discrepancy, not the sign of
  the difference from a baseline or the absolute query risk.
- It is a finite-step result. It does not by itself establish convergence to a
  global optimum or asymptotic generalization.

## 4. Statistical query-sampling layer

Theorem 1 concerns population query risks. If the evaluation uses \(m\)
independent, matched query examples and the per-example paired loss difference
\(Z_i=\ell_c(X_i)-\ell_d(X_i)\) lies in a known interval of width \(B_\Delta\),
then Hoeffding's inequality gives
\[
\Pr\left(
|\overline Z-\mathbb E Z|>
B_\Delta\sqrt{\frac{\log(2/\alpha)}{2m}}
\right)\le\alpha.
\]
This is an additional sampling statement, not part of Theorem 1. If observations
are clustered (for example, molecules sharing a scaffold), the independent unit
is the cluster, not the graph row; use cluster-aware inference instead. A
caller-declared bound that merely contains the observed values does not prove a
valid population bound.

## 5. FLIS interaction decomposition and transfer selection

Let \(N=\{1,\ldots,k\}\) be a finite candidate set and let
\(F(S)\) denote the *population future-task query-risk improvement* produced by
applying coalition \(S\), relative to a fixed no-intervention baseline, under
the same support/query protocol. Define the Möbius interaction dividends
\[
\Delta(A)=\sum_{B\subseteq A}(-1)^{|A|-|B|}F(B).
\]
The Shapley allocation (the first-order FLIS allocation used in the executable
study documentation) is
\[
\phi_i=\sum_{A\subseteq N:\,i\in A}\frac{\Delta(A)}{|A|}.
\]
It satisfies the efficiency identity
\[
\sum_{i\in N}\phi_i=F(N)-F(\varnothing).
\]
This identity is algebraic. It does not establish that the candidates are
causal, that \(F\) is estimated without bias, or that ranking individual
\(\phi_i\) values finds the best coalition.

### Theorem 2 (selection regret under uniform FLIS estimation error)

Let \(\mathcal A\subseteq 2^N\) be a finite, predeclared admissible family of
candidate coalitions. Suppose the estimated objective \(\widehat F\) satisfies
\[
\sup_{S\in\mathcal A}|\widehat F(S)-F(S)|\le\varepsilon
\]
and choose \(\widehat S\in\arg\max_{S\in\mathcal A}\widehat F(S)\).
Then
\[
\boxed{
F(S^*)-F(\widehat S)\le2\varepsilon,
\qquad S^*\in\arg\max_{S\in\mathcal A}F(S).
}
\]

**Proof.** By optimality of \(\widehat S\) for \(\widehat F\),
\[
F(S^*)\le\widehat F(S^*)+\varepsilon
\le\widehat F(\widehat S)+\varepsilon
\le F(\widehat S)+2\varepsilon.
\]
Rearranging proves the bound. \(\square\)

If \(F(S)\) is estimated from independent bounded task-level outcomes, a
uniform confidence event can be obtained by a simultaneous concentration
bound over \(|\mathcal A|\) coalitions (or by a valid cluster-aware method).
The confidence level must account for all coalitions and all repeated
selection/validation decisions. Reusing the same validation data for adaptive
selection without correction invalidates the simple fixed-family guarantee.

### Individual FLIS ranking needs an interaction-residual assumption

Suppose the coalition objective can be written
\[
F(S)=F(\varnothing)+\sum_{i\in S}\phi_i+r(S),
\qquad |r(S)|\le\varepsilon_{\rm int}
\quad\text{for all }S\in\mathcal A.
\]
Then selecting \(\widehat S\) to maximize \(\sum_{i\in S}\phi_i\) has
regret at most \(2\varepsilon_{\rm int}\), relative to the best coalition
in \(\mathcal A\). If each estimated \(\phi_i\) has error at most
\(\varepsilon_\phi\), an additional bound is
\(2k\varepsilon_\phi\) for coalitions of size at most \(k\). This is the
condition needed to justify replacing coalition search with individual
interaction-score ranking; without a small residual, individual rankings can
miss high-order synergies or antagonisms.

## 6. How the two guarantees connect

A valid FLIS-to-transfer chain requires all of the following:

1. Define \(F(S)\) as future-task query-risk improvement after the same support-only
   adaptation protocol—not training loss, not discovery loss, and not a proxy
   unless a separate proxy-to-query calibration bound is proved.
2. Prove or estimate a uniform error bound for the coalition objective on the
   admissible family, with sampling units and multiplicity handled correctly.
3. If using individual FLIS rankings to approximate coalition search, bound the
   interaction residual \(\varepsilon_{\rm int}\).
4. Verify every selected intervention obeys the model/data semantics and does
   not invalidate labels or leak query/test information.
5. Apply Theorem 1 to the resulting pair of structures/updates only after
   checking its contraction, perturbation, initialization, and query-risk
   assumptions.

Theorem 2 controls selection regret for the defined objective. Theorem 1
controls structural sensitivity of adaptation. Neither theorem alone proves
that RID's selected intervention improves on no-change. That directional
claim requires a lower confidence bound on the actual paired future-task
improvement.

## 7. Implementation and experiment audit checklist

Before describing this result as a guarantee of the current RID system, record
evidence for each item:

- [ ] A parameter-coordinate alignment or shared parameterization for compared
  graph structures.
- [ ] A justified invariant parameter region for all adaptation iterates.
- [ ] A measured/proved contraction factor \(q<1\), or a revised theorem for a
  weaker stability condition appropriate to the actual optimizer.
- [ ] A bound linking the chosen graph/structure distance to the update-map
  discrepancy \(K_gd_G\).
- [ ] A query-risk Lipschitz constant \(L_Q\) and direct structural term
  \(K_Rd_G\), or a task-specific alternative.
- [ ] A valid initial discrepancy bound \(d_0\).
- [ ] FLIS objective defined on held-out future-task query outcomes, with
  discovery/validation separation and multiplicity control.
- [ ] Interaction-residual evidence if using individual FLIS scores as a
  coalition-selection shortcut.
- [ ] Cluster-aware inference for scaffold-correlated molecular examples.
- [ ] A no-change comparison and retention safety gate.

## 8. Reproducible synthetic sanity check

A deterministic quadratic example can test the recurrence numerically. Let
\(L_j(\theta)=\tfrac12\theta^TH\theta-b_j^T\theta\), where
\(H\) is symmetric positive definite with eigenvalues in \([\mu,L]\).
For \(0<\eta<2/L\), gradient descent is contractive with
\(q=\max(|1-\eta\mu|,|1-\eta L|)\). If
\(\|b_c-b_d\|\le\delta\), the gradient discrepancy is exactly \(\delta\),
so the theorem predicts
\[
\|\theta_{c,T}-\theta_{d,T}\|
\le q^T d_0+\eta\delta\frac{1-q^T}{1-q}.
\]
This test checks the algebra and implementation of the bound; it is not an
empirical benchmark and does not validate the assumptions for RID's neural
models.

## 9. Research status and novelty boundary

The contraction recurrence and its geometric-series solution are standard
stability mathematics. Möbius inversion, Shapley allocation, Hoeffding
concentration, and the \(2\varepsilon\) argmax-regret inequality are also
established results. A possible RID contribution would have to be a new,
useful structural representation, a computable bound connecting that
representation to adaptation-map perturbation, or an empirically validated
selection procedure with demonstrable benefits. This document does not claim
those pieces are novel.

**Required next step:** instantiate \(d_G,K_g,q,L_Q,K_R\) for a specific RID
model and adaptation algorithm, then test whether the assumptions hold on
training/discovery data before any confirmatory query access.
