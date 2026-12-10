# RID theory audit and replacement programme

**Audit date:** 2026-12-10  
**Scope:** M1–M6, FLIS, few-shot transfer, conditional superiority, finite-sample inference, and originality claims.  
**Status:** internal mathematical audit; independent review pending.  
**Policy:** no empirical hypothesis is relabelled as a theorem. No novelty or universal superiority is claimed.

## 1. Executive disposition

RID does not currently have a theorem proving universal future-task improvement. The repository contains definitions, exact finite-set identities, conditional stability/statistical theorems, implementation contracts, and open empirical hypotheses. They must not be conflated.

- **Retain as exact/proved:** Boolean-lattice Möbius inversion; Shapley allocation identity for the declared improvement game; cumulative-retention telescoping; finite-state strict-potential termination; elementary smoothness and conditional commit implications.
- **Retain conditionally:** FLIS Taylor remainders; bounded finite-sample coalition concentration; fresh-validation alpha spending; total-variation drift adjustment; fixed-weight graph stability; ridge few-shot stability; bounded-potential evolution; finite-class interaction approximation/superiority.
- **Strengthen:** few-shot transfer stability with the finite-horizon nonconvex theorem in Section 3. It removes strong convexity/contraction but still requires a uniform gradient-discrepancy certificate.
- **Narrow:** structural similarity does not alone imply transfer; FLIS is not causal attribution; module names/contracts do not prove autonomous or effective learning.
- **Keep open:** learned/nonconvex GNN graph-to-gradient stability; general FLIS derivative certificates; high-order interaction-tail certificates; sequential inference integrated into commits; actual future-task improvement; originality.
- **Reject:** universal RID superiority, guaranteed autonomous self-improvement, global optimality, and any assertion that S1–S6 have passed.

## 2. Claim-by-claim proof ledger

| Claim family | What is established | What remains unproved |
|---|---|---|
| M1 structures/state | Abstract typed state and intervention definitions | A unique universal knowledge representation or semantic validity of arbitrary schemas |
| Exact FLIS | Möbius transform reconstructs the supplied finite coalition table | Causality, future-task prediction, novelty |
| Shapley allocation | Equal allocation of each Möbius dividend is the Shapley value of the declared game | Causal effect or best-coalition identification |
| Order sensitivity | Exact variance over a fully enumerated finite permutation set | Behaviour over unenumerated or stochastic orders |
| Hessian/Taylor FLIS | Deterministic error bound under corner-consistent C3 relaxation and valid uniform M3 | General M3 certificate, derivative-estimation error, nonsmooth learned-model validity |
| M3 gate | Valid simultaneous bounds imply true gain/retention inequalities | Coverage of current normal intervals, freshness, repeated-round validity |
| M4 few-shot | Conditional ridge/gradient stability and finite-query MSE inequalities | General learned nonconvex GNN or graph-distance-to-gradient bound |
| Fixed-weight GNN | Operator perturbation for shared fixed weights and 1-Lipschitz zero-preserving activations | Trainable, graph-dependent, stochastic GNN stability |
| M5 retention | Telescoping cumulative-damage identity | Valid statistical per-step bounds or external side-effect rollback |
| M5 convergence | Finite-state strict-potential termination; bounded-potential increments vanish under assumptions | Finite reachable RID state space or a true monotone potential in current code |
| M6 commit | Conditional soundness if bounds and atomic commit premises hold | Current API automatically verifying sampling assumptions or supplying valid bounds |
| Finite-sample/sequential | Concentration and alpha-spending under independent bounded units and fresh samples | Validity for arbitrary clustered data; integration/freshness enforcement |
| Conditional superiority | Strict separation for specified hypothesis classes and distributions | Superiority over unrestricted neural networks or actual baselines without class-specific lower bounds |
| Five modules | Abstract contracts and invariants | Autonomy, semantic correctness, or scientific effectiveness |
| Novelty | Prior-art overlap and candidate hypothesis documented | Exhaustive review and a distinctive validated contribution |
| S1–S6 | Protocols and acceptance criteria | Confirmatory evidence and independent replication; all remain NOT PASSED |

## 3. Replacement theorem: finite-horizon nonconvex structural adaptation stability

The existing contraction-based result is useful but restrictive. This result removes strong convexity and contraction for a finite adaptation run. It applies to potentially nonconvex objectives if gradient smoothness and cross-structure gradient discrepancy hold uniformly over the visited region.

### 3.1 Setup

Fix one task and the same support examples for structures S_c and S_d. Both systems use a common parameter space and update

\[
\theta_{j,t+1}=\theta_{j,t}-\eta_t g_{j,t}(\theta_{j,t};\xi_t),
\quad j\in\{c,d\},\quad t=0,\ldots,T-1.
\]

The variable \(\xi_t\) is the shared minibatch/randomness at step t; full-batch gradient descent is a special case. Sharing the random draw is important. If the systems use different minibatches, the resulting gradient discrepancy must be included in the bound.

Assume all iterates lie in a common region \Omega and, for every t:

**B1 — Parameter smoothness.** For all x,y in \Omega,

\[
\|g_{d,t}(x;\xi_t)-g_{d,t}(y;\xi_t)\|_2\le L_t\|x-y\|_2.
\]

**B2 — Cross-structure gradient discrepancy.** For all x in \Omega,

\[
\|g_{c,t}(x;\xi_t)-g_{d,t}(x;\xi_t)\|_2\le\varepsilon_t.
\]

No convexity, strong convexity, or contraction is assumed. L_t and epsilon_t must be valid on the entire region visited by both trajectories.

### 3.2 Theorem

**Theorem 3.1 — Finite-horizon nonconvex adaptation stability.** Let eta_t be nonnegative and a_t=1+eta_t L_t. Then

\[
\boxed{
\|\theta_{c,T}-\theta_{d,T}\|_2
\le
\left(\prod_{s=0}^{T-1}a_s\right)d_0+
\sum_{k=0}^{T-1}\eta_k\varepsilon_k
\left(\prod_{s=k+1}^{T-1}a_s\right),
}
\]

where d_0=||theta_c,0-theta_d,0||_2 and an empty product equals one.

If L_t<=L, eta_t=eta, and epsilon_t<=epsilon, then

\[
\|\theta_{c,T}-\theta_{d,T}\|_2
\le(1+\eta L)^T d_0+
\eta\epsilon\sum_{r=0}^{T-1}(1+\eta L)^r.
\]

For L>0 the sum is (((1+eta L)^T-1)/(eta L)); for L=0 the bound is d_0+T eta epsilon.

### 3.3 Proof

Let e_t=||theta_c,t-theta_d,t||_2. Add and subtract the discrete-structure gradient at theta_c,t:

\[
\begin{aligned}
e_{t+1}
&\le e_t+\eta_t
\|g_{c,t}(\theta_{c,t})-g_{d,t}(\theta_{d,t})\|_2\\
&\le e_t+\eta_t\big(
\|g_{c,t}(\theta_{c,t})-g_{d,t}(\theta_{c,t})\|_2\\
&\qquad+\|g_{d,t}(\theta_{c,t})-g_{d,t}(\theta_{d,t})\|_2
\big)\\
&\le(1+\eta_tL_t)e_t+\eta_t\varepsilon_t
=a_te_t+\eta_t\varepsilon_t.
\end{aligned}
\]

Iterating this scalar recurrence yields the product-sum expression. The uniform expression is its geometric-series specialization. QED.

### 3.4 Structural-distance and query-risk corollary

Suppose epsilon_t<=K_t d(S_c,S_d) and d_0<=K_0 d(S_c,S_d). Suppose the continuous-structure population query risk is L_Q-Lipschitz in parameters and the direct structure effect at a fixed parameter is bounded by K_R d(S_c,S_d):

\[
|R_c^\tau(x)-R_c^\tau(y)|\le L_Q\|x-y\|_2,\qquad
\sup_{x\in\Omega}|R_c^\tau(x)-R_d^\tau(x)|\le K_Rd(S_c,S_d).
\]

Then

\[
\boxed{
|R_c^\tau(\theta_{c,T})-R_d^\tau(\theta_{d,T})|
\le
\left[
L_QK_0\prod_{s=0}^{T-1}a_s+
L_Q\sum_{k=0}^{T-1}\eta_kK_k\prod_{s=k+1}^{T-1}a_s+K_R
\right]d(S_c,S_d).
}
\]

**Proof.** Add and subtract R_c^\tau(theta_d,T), apply the parameter Lipschitz and direct-structure bounds, then substitute Theorem 3.1. QED.

This is a finite-horizon result. The bound may grow exponentially with T; that is the price of removing contraction. It does not prove convergence or positive transfer.

### 3.5 Scope and implementation boundary

The theorem can cover a nonconvex neural objective if B1 and B2 are certified over the full trajectory region and the parameter coordinates are aligned. It does not derive K_t from graph distance. That is a separate model-specific theorem. It does not establish low query risk, positive transfer, or superiority. It does not cover unmatched stochastic minibatches unless their discrepancy is included in epsilon_t. It does not make ReLU networks C3 and therefore does not solve the separate FLIS Taylor-certificate problem.

**Status:** proved conditional theorem; independent review pending; not instantiated for the current RID GNN or neural scorer. The recurrence is standard perturbation analysis, not a novelty claim.

## 4. Impossibility boundary and replacement of universal claims

No theorem can prove arbitrary future-task superiority without assumptions on the task distribution and comparator. For any fixed pair of distinct structures, an unrestricted bounded risk functional can assign risks 0 and 1. Structural closeness alone therefore cannot imply a nontrivial universal risk bound.

The conditional XOR/interaction results are valid only for their explicit feature classes and distributions. They are mechanism-isolation results, not evidence RID beats unrestricted Transformers, GNNs, or general AI systems.

The defensible replacement is to:
1. prove finite-horizon stability under explicit smoothness and gradient-discrepancy certificates;
2. prove task-family-specific approximation advantage against a precisely defined baseline class;
3. establish benefit and retention safety through untouched confirmatory evaluation;
4. reject universal superiority as an unsupported claim.

## 5. Open propositions and closure requirements

**O1 — Graph distance to gradient discrepancy.** Derive epsilon_t<=K_t d_G for the actual encoder, optimizer, and loss. Include graph normalization, node correspondence, feature perturbations, weight constraints, activation behavior, and support loss. Fixed-weight graph stability is not a proof for trainable weights.

**O2 — General FLIS approximation certificate.** Either provide a smooth corner-consistent relaxation and certify derivative suprema over the full cube, or use exact finite-set FLIS / another approximation with its own error theorem. ReLU boundaries and categorical edits are not covered by a generic C3 claim.

**O3 — Omitted high-order interaction tail.** The truncated FLIS lower bound requires deterministic beta_r(A). Small observed low-order dividends do not prove the tail is small. Without a valid tail certificate, do not issue a positive truncated-FLIS guarantee.

**O4 — Sequential validation in the commit path.** Integrate persistent round/alpha state, source identity, range validation, and fail-closed freshness checks. The standalone alpha-spending theorem does not prove current engine validity.

**O5 — Actual future-task improvement.** This is an empirical estimand, not a missing algebraic proof. It requires lawful untouched task clusters, frozen methods, matched compute, query-label isolation, adequate power, independent review, and replication. If no suitable source exists, report “not established.”

**O6 — Recursive evolution convergence.** Specify a true potential over reachable RID states and prove every accepted transition increases it under valid estimates. Otherwise claim only conditional per-step safety and versioning, not convergence or global optimality.

**O7 — Causal interpretation of FLIS.** FLIS decomposes a supplied finite coalition table. Causal interpretation additionally requires intervention semantics and a valid identification design. Otherwise say “interaction in the measured evaluation table,” not “causal synergy.”

**O8 — Novelty.** Compare the exact algorithm with graph structure learning/rewiring, meta-learning, continual graph learning, safe policy improvement, Shapley interaction methods, and adaptive data analysis. Novelty remains unestablished.

## 6. Publication language

Permitted:
- “RID defines a structural-intervention workflow using established finite-set interaction analysis.”
- “RID has conditional finite-horizon stability and validation-gate theorems under explicit assumptions.”
- “A finite-class interaction-feature model can outperform a specified lower-degree baseline on a defined synthetic task.”
- “The current software is an experimental research framework; S1–S6 are not passed.”

Not permitted:
- “RID is mathematically proven to improve future learning.”
- “RID universally outperforms existing AI.”
- “FLIS proves causal synergy.”
- “The recursive evolution engine is guaranteed to converge or self-improve.”
- “The current learned GNN satisfies the general stability or Taylor assumptions.”
- “The theory is independently verified or novel.”

## 7. Independent review checklist

Reviewers must check: (1) recurrence and product indices; (2) common-randomness condition; (3) graph-to-gradient discrepancy for any concrete encoder; (4) FLIS sign convention, corner interpolation, and derivative domains; (5) concentration ranges, independent sampling units, alpha allocation, and adaptive-selection conditions; (6) baseline classes and approximation lower bounds; (7) correspondence between five-module contracts and code; (8) counterexamples, scope restrictions, and prior art.

**Final disposition:** retain valid conditional results; add the finite-horizon nonconvex theorem; reject universal claims; preserve the open proof and empirical obligations. This audit does not change any S1–S6 status.
