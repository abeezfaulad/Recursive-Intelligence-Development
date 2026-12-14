# RID Mathematical Foundations — Canonical Notation and Result Registry

**Registry version:** 0.1-draft  
**Date:** 14 December 2026  
**Source baseline:** research-v2.1.0 M1–M6 specification and supplements  
**Status:** internal canonicalization draft; not an independent certification.

This registry prevents notation drift between the structural-intervention/transfer theory and the broader developmental-opportunity theory. It is a working integration layer, not a claim that the original Notes 01–90 have been recovered or reconciled.

## 1. Scope and two connected research levels

RID currently has two mathematically related but non-identical scopes:

1. **Structural-intervention level:** modify a typed knowledge structure and evaluate its effect on few-shot future-task risk and old-task retention.
2. **Developmental-opportunity level:** modify learning mechanisms, evaluators, search policies, or other processes by which the system develops.

The first can be represented as a restricted class of interventions at the second level only after the state/action mapping is specified. The inclusion is a modelling proposal, not an established theorem:

\[
\mathcal A_{\mathrm{struct}}(s)\subseteq
\mathcal A_{\mathrm{dev}}(s).
\]

No equivalence between structural intervention and general developmental intervention is asserted.

## 2. Canonical notation

### 2.1 Structural and task notation

| Symbol | Canonical meaning |
|---|---|
| \(\mathcal S\) | Admissible structural space |
| \(S\in\mathcal S\) | Typed knowledge structure |
| \(S=(V,\mathcal R,\mathcal F,\mathcal M)\) | Entity universe, relations, features, metadata |
| \(\Sigma\) | Schema and structural constraints |
| \(\tau\sim P_F\) | Future task drawn from declared future-task distribution |
| \(\tau\sim P_O\) | Old/retention task drawn from fixed reference distribution |
| \(D^\tau=(D^\tau_{sup},D^\tau_{qry})\) | Support/query episode |
| \(\theta^\tau(S)\) | Parameters after declared adaptation on support data |
| \(\ell_\tau\) | Per-task query loss |
| \(u:S\to S'\) | Admissible structural intervention |
| \(K\) | Versioned structural/model state in M1–M6; do not reuse as a generic generation counter |

### 2.2 Risk, gain, damage, and utility

Use **risk minimization** for the M1–M6 transfer theory:

\[
J_F(S)=\mathbb E_{\tau\sim P_F}\mathbb E_{episode}
[\ell_\tau(\theta^\tau(S);D^\tau_{qry})],
\]
\[
J_O(S)=\mathbb E_{\tau\sim P_O}\mathbb E_{episode}
[\ell_\tau(\theta^\tau(S);D^\tau_{qry})].
\]

For intervention \(u\):

\[
G_F(u;S)=J_F(S)-J_F(u(S)),
\]
\[
R_O(u;S)=J_O(u(S))-J_O(S),
\]
\[
U_\rho(u;S)=G_F(u;S)-\rho R_O(u;S)-C(u;S),\quad \rho\ge0.
\]

Positive \(G_F\) means future risk reduction. Positive \(R_O\) means old-task risk increase (damage). Positive \(U_\rho\) means positive risk-adjusted net utility.

For the broader developmental theory, where the primitive objective is utility maximization, use a distinct symbol:

\[
\mathsf U(s;\mathcal W,\mathcal P,B)
\]

and define developmental utility gain as candidate minus baseline, with costs either in compatible utility units or represented as separate resource constraints. Never silently identify \(\mathsf U\) with \(U_\rho\); one is a general developmental objective and the other is a particular risk-derived utility.

### 2.3 Generations and search context

Retain the previously established developmental state:

\[
\mathcal R_g=(X_g,L_g,A_g,K_g,C_g,E_g,M_g,\Gamma_g,Q_g,H_g,B_g).
\]

Here \(g\) is the developmental generation. Do not replace \(\mathcal R_g\) with a second competing canonical state.

Use the derived search context:

\[
\Xi_g=(\mathfrak L_g,\mathfrak M_g,\mathcal A_g,b_g,\mathcal H_g,B_g,\mathcal C_g),
\]

where \(\mathfrak L_g\) is the representable family of learning mechanisms, \(\mathfrak M_g\) the representable family of developmental search policies, \(\mathcal A_g\) the feasible candidate/action set, \(b_g\) the current resource budget, \(\mathcal H_g\) the evidence/history available to search, and \(\mathcal C_g\) applicable constraints. This tuple is provisional until original Notes 81–90 are reconciled.

Avoid using \(\mathcal S\) for a search policy or specification assumptions; it is reserved for the structural space above. Use \(S_g\) for a particular search policy only if the original note dependency audit confirms no collision; otherwise choose a fresh symbol globally.

### 2.4 FLIS notation

| Symbol | Meaning |
|---|---|
| \(N=\{1,\ldots,n\}\) | Finite intervention universe |
| \(C,B\subseteq N\) | Coalition/subset |
| \(L(C)\) | Evaluated scalar loss for coalition \(C\) |
| \(V(C)=L(\varnothing)-L(C)\) | Improvement value |
| \(\Delta(B)\) | Boolean-lattice Möbius interaction coefficient |
| \(\widehat\Delta_2(B)\) | Quadratic approximation |
| \(M_3\) | Uniform operator-norm bound on third derivative |
| \(O(N)\) | Declared permutation-order sensitivity statistic |

The loss, data protocol, baseline, and corner-matching smooth extension must be specified whenever \(\Delta\) or \(\widehat\Delta_2\) is used.

### 2.5 Statistical notation

| Symbol | Meaning |
|---|---|
| \(\alpha\), \(\delta\) | Total error probability allocated by a stated procedure |
| \(\delta_t\) | Error allocation for validation round \(t\) |
| \(m\), \(m_t\) | Number of independent sampling units |
| \(\epsilon_m\), \(q_t\) | Declared concentration radii |
| \(d_{TV}(P,Q)\) | Total-variation distance, defined as \(\sup_A|P(A)-Q(A)|\) |
| \(\gamma_t\) | Assumed/established upper bound on distribution discrepancy |
| \(\mathcal F_{t-1}\) | Information available before round \(t\), for conditional validity statements |

Every statistical theorem must name its independent sampling unit and specify whether candidate selection is adaptive relative to the validation data.

## 3. Canonical theorem/result registry

The registry separates mathematical status from scientific novelty. “Standard” means the result follows from established mathematics; it does not imply the application is empirically validated.

| Stable ID | Result | Classification | Scope / critical assumptions | Current status |
|---|---|---|---|---|
| RID-M2-THM-001 | Boolean-lattice Möbius inversion | Established standard theorem | Finite Boolean lattice and exact coalition table | Proof valid; not novel |
| RID-M2-THM-002 | Quadratic FLIS third-derivative remainder | Conditional deterministic theorem | Corner-matching \(C^3\) extension and certified uniform \(M_3\) | Formula valid; target-model certificate open |
| RID-M3-PROP-001 | Simultaneous-bound admission implication | Conditional deterministic proposition | Simultaneously valid gain/damage bounds and stated gate | Algebra valid; interval validity separate |
| RID-M3-THM-001 | Hoeffding one-sided finite-sample bounds | Established standard theorem | Independent bounded observations and almost-sure range | Conditional application |
| RID-M3-THM-002 | Fixed-action synthetic admission guarantee | Conditional probabilistic theorem | Fixed action before fresh validation; specified bounded simulator model | Simulator-only |
| RID-M4-LEM-001 | Ridge gradient perturbation | Conditional deterministic lemma | Common support labels; spectral/label/iterate bounds | Proof valid under assumptions |
| RID-M4-THM-001 | Finite-step ridge adaptation stability | Conditional deterministic theorem | Smoothness, bounded iterates, common initialization or explicit \(d_0\) | Proof valid under assumptions |
| RID-M4-THM-002 | Contractive ridge refinement | Conditional deterministic theorem | \(0<\alpha<2/L_*\), positive ridge regularization | Proof valid under assumptions |
| RID-M4-THM-003 | Ridge minimizer stability | Conditional deterministic theorem | Strong convexity and gradient perturbation bound at relevant minimizer | Radius condition must include \(w_d^*\) |
| RID-M4-THM-004 | Finite-query MSE bridge | Deterministic inequality | Same query labels and stated finite matrices/residuals | Proof valid; not population generalization |
| RID-M4-PROP-001 | Structural proximity alone is insufficient | Impossibility proposition | Unrestricted risk-function class without continuity bridge | Valid counterexample |
| RID-M4-THM-005 | One-layer graph operator perturbation | Deterministic norm inequality | Shared input/features/weights | Proof valid |
| RID-M4-THM-006 | Multi-layer fixed-weight GNN perturbation | Conditional deterministic theorem | Shared fixed weights; 1-Lipschitz zero-preserving activation | Proof valid in stated architecture class |
| RID-M4-THM-007 | Graph-to-ridge composition | Conditional deterministic theorem | Fixed encoder, shared Lipschitz readout, ridge readout | Not arbitrary trainable GNN |
| RID-M4-THM-008 | Implicit-function derivative bounds | Conditional deterministic theorem | Unique interior minimizer, \(C^3\), uniform strong convexity and derivative bounds | Proof route; numerical certificates open |
| RID-M4-THM-009 | Query-loss chain-rule bound | Conditional deterministic theorem | Declared product norm and derivative bounds | Proof valid under assumptions |
| RID-M5-ID-001 | Consecutive-version retention telescoping | Algebraic identity | Same fixed reference estimand/protocol for each true increment | Identity valid; empirical uncertainty separate |
| RID-M5-THM-001 | Finite-state strict-potential termination | Standard finite-state argument | Finite reachable state set and strictly increasing true potential | Conditional; premises not established |
| RID-M5-THM-002 | Bounded-potential convergence | Conditional asymptotic theorem | Infinite sequence, nonnegative increments, potential bounded above | Conditional; no verified RID potential |
| RID-M6-THM-001 | Validated commit soundness | Conditional assume-guarantee theorem | Valid simultaneous bounds, admissibility, review, correct gates, atomic commit | Algebra valid; premises not all software-enforced |
| RID-M7-THM-001 | Uniform coalition concentration | Standard concentration + union bound | Independent task episodes; bounded outcomes; fixed finite intervention universe | Conditional application |
| RID-M7-THM-002 | FLIS coefficient error bound | Deterministic consequence | Uniform coalition error bound | Conditional |
| RID-M7-THM-003 | Truncated FLIS lower certificate | Conditional deterministic result | Valid omitted-interaction-tail certificate | Tail certificate remains required |
| RID-M8-THM-001 | Fresh-validation all-round alpha spending | Standard sequential error allocation | Candidate fixed before fresh independent bounded round samples | Helper exists; protocol enforcement gap |
| RID-M8-THM-002 | Total-variation drift adjustment | Standard TV inequality + concentration | Valid TV discrepancy bound and bounded gain | \(\gamma_t\) evidence required |
| RID-M9-ID-001 | Retention cumulative bound | Algebraic consequence | Consecutive increments each bounded on fixed protocol | Empirical bounds need joint uncertainty |
| RID-M9-THM-001 | Version-store invariants | Formal system properties | Atomicity, immutable history, correct rollback and integrity assumptions | Implementation verification required |

## 4. Developmental opportunity results from Notes 81–90

These IDs are provisional until original note manuscripts are recovered.

| Provisional ID | Topic | Correct classification |
|---|---|---|
| RID-DEV-DEF-081 | Developmental opportunity set | Definition / characterization, not a substantive theorem |
| RID-DEV-PROP-082 | Nested representable learning-mechanism family | Standard infimum monotonicity, with unchanged retained parameterizations |
| RID-DEV-PROP-083 | Pareto dominance and scalarization | Standard multiobjective optimization; weights/units must be declared |
| RID-DEV-DEF-084 | Budget-constrained sequential search value | Definition; policy must select using observed results and may abstain |
| RID-DEV-PROP-085 | Meta-search net-value comparison | Conditional comparison, not a discovery guarantee |
| RID-DEV-PROP-086 | Candidate-generator range limitation | Representation limitation, largely definitional |
| RID-DEV-PROP-087 | Value of information | Standard decision-theoretic result under free/ignorable coherent observations |
| RID-DEV-PROP-088 | Developmental investment amortization | Finite-horizon accounting identity under compatible cost accounting |
| RID-DEV-THM-089 | Indistinguishable-environment impossibility | Conditional impossibility; requires identical observation laws and disjoint optimal action sets |
| RID-DEV-CJ-090 | Unified developmental opportunity conjecture | Conjecture/synthesis; not a theorem |

The provisional definitions and corrections for 081–090 are not a substitute for the source manuscripts. In particular:
- Search value must not use an oracle that selects the best action using unavailable true candidate values.
- The optimal-action impossibility requires disjoint optimal sets.
- The estimated discovery gap must not be presented as a true gap without a valid uncertainty statement.
- The unified developmental state must remain compatible with \(\mathcal R_g\); \(\Xi_g\) is a derived search context.

## 5. Cross-note consistency rules

1. State whether each objective is a risk to minimize or utility to maximize.
2. Never subtract a cost twice. If cost is already included in utility, do not deduct it again.
3. Distinguish population estimands from sample estimates and from confidence bounds.
4. Distinguish a deterministic theorem from the evidence that its assumptions hold in a concrete model.
5. Distinguish representation stability, adaptation stability, query-risk stability, and future-task generalization.
6. Distinguish association/counterfactual comparison from identified causal effect.
7. State finite-horizon, infinite-horizon, and asymptotic conclusions separately.
8. A confidence procedure must account for adaptive selection, repeated looks, and the true independent sampling unit.
9. A candidate family expansion only gives monotonic optimum improvement if old candidates retain the same meaning and evaluation objective.
10. A software invariant is not a scientific assumption certificate unless the code can actually observe and enforce the relevant premise.

## 6. Open reconciliation items

| ID | Item | Blocking evidence |
|---|---|---|
| REG-01 | Recover original Notes 01–90 | Authoritative source manuscripts and appendices |
| REG-02 | Reconcile legacy theorem IDs (THM-001 through THM-010R) with M1–M9 IDs | Original theorem statements, proofs, dependencies, and exact symbol definitions |
| REG-03 | Reconcile Notes 68–80 corrections with the actual manuscripts | Exact note text and proof dependencies |
| REG-04 | Reconcile Notes 81–90 with M1–M6 structural-intervention theory | Exact source text and explicit state/action mapping |
| REG-05 | Decide whether structural intervention is a restricted developmental action class | Formal embedding and preservation of semantics |
| REG-06 | Complete proof-to-code matrix | Exact source locations, tests, runtime enforcement and caller obligations |
| REG-07 | Complete claim-by-claim prior-art review | Primary literature and contribution mapping |

## 7. Certification statement

This registry is a useful canonicalization draft for the retrievable research-v2.1 M1–M6 specification. It does **not** certify the full RID Mathematical Foundations, Notes 01–90, novelty, real-world transfer, safety, or empirical superiority. Those claims remain blocked by source recovery, unresolved application-specific assumptions, confirmatory evidence, and independent review.
