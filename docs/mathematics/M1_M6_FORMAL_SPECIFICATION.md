# RID mathematical specification: M1–M6

**Status:** consolidated formal specification and conditional results; pending independent mathematical review.  
**Scope:** the mathematical contract for RID's structural state, FLIS, structural-evolution decisions, few-shot stability, retention/versioning, and integrated pipeline.

This document is deliberately conservative. It distinguishes (i) definitions, (ii) identities and proofs under explicit assumptions, (iii) properties of the current implementation, and (iv) research hypotheses that remain unproved. A software test does not independently validate a proof. No novelty claim is made.

## 0. Notation and claim labels

- \(\mathcal S\): admissible knowledge-structure space.
- \(S\in\mathcal S\): one knowledge structure.
- \(\mathcal T\): task space and \(P_{\mathcal T}\): a declared task distribution.
- \(\tau\sim P_{\mathcal T}\): a future task.
- \(D^\tau=(D^\tau_{\rm sup},D^\tau_{\rm qry})\): support/query data, with query data excluded from adaptation and selection.
- \(A(S,D_{\rm sup};\theta_0)\): a declared adaptation algorithm and its output parameters.
- \(\ell_\tau(\theta;D_{\rm qry})\): query loss.
- \(u:S\mapsto S'\): an admissible structural intervention.
- \(\|\cdot\|\): a norm whose choice is stated for each result.

Claim labels used below:

1. **Definition:** fixes the mathematical object or protocol.
2. **Proved conditional result:** follows from the listed assumptions.
3. **Implemented contract:** behavior enforced by current code/tests.
4. **Open research claim:** requires additional theory or experiment.

---

# M1 — Formal foundations

## 1.1 Knowledge structures

For a finite universe of entities \(V\), define a typed relational knowledge structure

\[
S=(V,\mathcal R,\mathcal X,\mathcal M),
\]

where:

- \(\mathcal R=(R_1,\ldots,R_q)\) is a finite collection of typed relations, with \(R_j\subseteq V^{a_j}\) for declared arity \(a_j\);
- \(\mathcal X\) assigns admissible attributes/features to entities or relation instances;
- \(\mathcal M\) contains optional provenance, timestamps, confidence annotations, and schema metadata.

A finite attributed graph is a special case: unary relations represent node types, binary relations represent edges, and \(\mathcal X\) contains features. The definition permits hyper-relations and is not restricted to simple graphs.

The admissible structure space \(\mathcal S\) is the subset satisfying a declared schema \(\Sigma\), type constraints, and application-specific invariants. A structure is not admissible merely because it is serializable.

## 1.2 Knowledge state

A RID state is

\[
K=(S,\Theta,\mathcal H,\mathcal P,\nu),
\]

where \(S\) is the structure, \(\Theta\) is optional learner state, \(\mathcal H\) is the evidence/hypothesis registry, \(\mathcal P\) is provenance, and \(\nu\) is a version identifier. This is an abstract research-level state model; the current stores persist caller-supplied JSON-compatible mappings rather than a universal typed learner state.

## 1.3 Tasks, few-shot episodes, and adaptation

A task \(\tau\) has a data-generating distribution \(P_\tau\). An episode samples a support set and a query set under a declared sampling design:

\[
D^\tau_{\rm sup}\sim P_\tau^{s},\qquad
D^\tau_{\rm qry}\sim P_\tau^{m}.
\]

The protocol must specify whether these samples are independent, disjoint, grouped, temporal, or otherwise dependent. The query set is evaluation-only. It must not influence adaptation, candidate generation, hyperparameter selection, or the commit decision.

Given an initial parameter vector \(\theta_0\), a structure \(S\), and a support set, an adaptation algorithm returns

\[
\theta^\tau(S)=A(S,D^\tau_{\rm sup};\theta_0,\lambda,\mathsf{opt}),
\]

where \(\lambda\) and \(\mathsf{opt}\) collect declared regularisation and optimiser settings. No general properties of \(A\) are assumed unless stated.

## 1.4 Future utility, retention damage, and cost

For a declared future-task distribution \(P_F\), define expected future query risk

\[
J_F(S)=
\mathbb E_{\tau\sim P_F}
\mathbb E_{D^\tau_{\rm sup},D^\tau_{\rm qry}}
\left[
\ell_\tau\big(\theta^\tau(S);D^\tau_{\rm qry}\big)
\right].
\]

For a declared retention-task distribution \(P_O\), define

\[
J_O(S)=
\mathbb E_{\tau\sim P_O}
\mathbb E_{D^\tau_{\rm sup},D^\tau_{\rm qry}}
\left[
\ell_\tau\big(\theta^\tau(S);D^\tau_{\rm qry}\big)
\right].
\]

For an intervention \(u\) taking \(S\) to \(u(S)\), define:

\[
G_F(u;S)=J_F(S)-J_F(u(S))
\]

(future gain; positive is better),

\[
R_O(u;S)=J_O(u(S))-J_O(S)
\]

(retention damage; positive is worse), and a non-negative declared intervention cost \(C(u;S)\).

For a retention weight \(\rho\ge0\), the net utility is

\[
U_\rho(u;S)=G_F(u;S)-\rho R_O(u;S)-C(u;S).
\]

These are estimands, not automatically observable quantities. Their interpretation depends on the task distributions, episode construction, adaptation algorithm, loss, and sampling design being frozen before confirmatory evaluation. For the displayed expectations to define finite real-valued risks, the loss must be measurable and integrable under the declared task/episode distributions. This integrability is an assumption, not a consequence of the structural definitions.

## 1.5 Admissible structural interventions

An intervention is a partial map

\[
u:\mathcal S\rightharpoonup\mathcal S
\]

whose domain contains only states for which it is defined. It is admissible at \(S\) only if:

1. \(u(S)\) is defined;
2. \(u(S)\in\mathcal S\), so all schema and structural invariants hold;
3. its identity, parameters, cost, and provenance are recorded;
4. its effects are evaluated under the same predeclared protocol as its baseline;
5. its resulting state can be inspected and, where the store supports it, rolled back.

Composition is order-sensitive in general: \(v\circ u\) need not equal \(u\circ v\). This is one reason FLIS separately records coalition interaction and order sensitivity.

## 1.6 M1 status

**Established here:** a common abstract vocabulary for structure, state, task, adaptation, utility, retention, cost, and intervention.

**Not established:** a unique universal representation of all knowledge; a universal task distribution; a universally correct loss; or a claim that the definitions themselves are novel. Application-specific schemas and learner semantics remain necessary.

---

# M2 — FLIS: finite-set interaction theory

## 2.1 Exact finite-set definition

Let \(N=\{1,\ldots,n\}\) be a finite set of interventions. For every coalition \(C\subseteq N\), measure a comparable scalar loss \(L(C)\), including the empty coalition. Define improvement

\[
V(C)=L(\varnothing)-L(C).
\]

For every nonempty \(B\subseteq N\), define the FLIS interaction coefficient

\[
\Delta(B)=\sum_{C\subseteq B}(-1)^{|B|-|C|}V(C).
\]

The sign convention is improvement-oriented: positive \(\Delta(B)\) means positive interaction beyond the lower-order terms in this finite evaluation table; negative means antagonism. It does not mean universal causal synergy.

## 2.2 Möbius inversion identity

For every \(A\subseteq N\),

\[
V(A)=\sum_{B\subseteq A}\Delta(B),
\]

where \(\Delta(\varnothing)=0\).

**Proof.** Substitute the definition:

\[
\begin{aligned}
\sum_{B\subseteq A}\Delta(B)
&=\sum_{B\subseteq A}\sum_{C\subseteq B}
(-1)^{|B|-|C|}V(C)\\
&=\sum_{C\subseteq A}V(C)
\sum_{B:C\subseteq B\subseteq A}(-1)^{|B|-|C|}.
\end{aligned}
\]

The inner sum equals \((1-1)^{|A\setminus C|}\), which is zero unless \(C=A\), when it equals one. The result is \(V(A)\). \(\square\)

This is the standard Möbius inversion identity on the Boolean lattice, not a claim of a new mathematical identity.

## 2.3 Immediate consequences

- Singleton interaction: \(\Delta(\{i\})=V(\{i\})\).
- Pair interaction: \(\Delta(\{i,j\})=V(\{i,j\})-V(\{i\})-V(\{j\})\).
- Higher-order interaction subtracts every proper lower-order contribution.
- Exact computation requires all \(2^n\) coalition losses.
- Exact order variance requires all \(n!\) permutation outcomes.

For each permutation \(\pi\), start from the same initial state, apply every intervention exactly once in the order \(\pi\), and evaluate the resulting final state using the same loss protocol; call that scalar outcome \(L_\pi\). If \(\pi\) ranges over all permutations of \(N\), define order sensitivity as

\[
O(N)=\operatorname{Var}_{\pi\sim{\rm Uniform}(\Pi(N))}[L_\pi].
\]

This is the population variance over the complete finite permutation set, not a sampling estimate. Zero variance means equal measured final losses across orders; it does not imply equal intermediate trajectories. The initial state, intervention parameters, and evaluation protocol must be held fixed across permutations.

## 2.4 Second-order derivative approximation

Let \(L\) be a continuous relaxation defined and three-times continuously differentiable on an open neighbourhood of \([0,1]^n\). Require its Boolean corners to reproduce the coalition-loss table: \(L(x_C)=L(C)\) for every \(C\subseteq N\). This interpolation consistency is an additional modelling assumption; without it, derivatives of \(L\) need not approximate the exact finite-set FLIS coefficients. The corner values do not uniquely determine a smooth interpolation: different admissible relaxations can have different gradients and Hessians at zero. Therefore the relaxation construction must be declared as part of the method, and derivative-based FLIS estimates are specific to that construction. At the baseline, let \(g=\nabla L(0)\), \(H=\nabla^2L(0)\). The second-order Taylor polynomial is

\[
P_2(x)=L(0)+g^\top x+\tfrac12x^\top Hx.
\]

For improvement \(V(x)=L(0)-L(x)\), its Möbius coefficients are:

\[
\widehat\Delta_2(\{i\})=-g_i-\tfrac12H_{ii},\qquad
\widehat\Delta_2(\{i,j\})=-H_{ij},
\]

and zero for orders at least three. These are exact for a quadratic loss, not for a general nonlinear loss.

For the trilinear third derivative, define

\[
\|D^3L(x)\|_{\rm op}
=\sup_{\|u\|_2=\|v\|_2=\|w\|_2=1}
|D^3L(x)[u,v,w]|.
\]

Assume the uniform bound

\[
\sup_{x\in[0,1]^n}\|D^3L(x)\|_{\rm op}\le M_3.
\]

For a coalition \(B\) of size \(k\), Taylor's theorem along the segment from \(0\) to \(x_C\) gives

\[
|L(x_C)-P_2(x_C)|
\le \frac{M_3}{6}\|x_C\|_2^3
=\frac{M_3}{6}|C|^{3/2}.
\]

Taking the alternating Möbius sum and applying the triangle inequality,

\[
\boxed{
|\Delta(B)-\widehat\Delta_2(B)|
\le \frac{M_3}{6}
\sum_{m=1}^{k}{k\choose m}m^{3/2}.
}
\]

**Proof.** The empty-coalition remainder is zero because \(P_2(0)=L(0)\). For each nonempty \(C\subseteq B\), the remainder has magnitude at most \(M_3|C|^{3/2}/6\). There are \({k\choose m}\) coalitions of size \(m\). Summing these absolute bounds yields the displayed expression. \(\square\)

**Critical condition:** the bound is rigorous only if \(M_3\) is a valid uniform bound over the entire cube and the derivatives are those of the same scalar loss. A baseline Hessian does not certify \(M_3\). Derivative-estimation error, floating-point error, and statistical uncertainty are separate from this deterministic Taylor remainder.

## 2.5 M2 status

**Implemented:** exact finite-set Möbius analysis; optional complete-permutation population variance; second-order gradient/Hessian estimates and the conditional deterministic remainder formula.

**Open:** model-specific derivative extraction; a defensible certificate or conservative computable upper bound for \(M_3\); uncertainty propagation for estimated derivatives and coalition losses; scalable approximations with validated sampling error.

---

# M3 — Structural evolution and decision gates

## 3.1 Paired observations

For candidate \(u\), collect paired episode outcomes \((G_i,R_i)\), \(i=1,\ldots,n\), under a declared protocol. Pairing means the future-gain and retention-damage measurements refer to the same predeclared episode unit. Define sample means \(\bar G,\bar R\), sample standard errors \(SE_G,SE_R\), and declared one-sided critical value \(z\):

\[
G^-=\bar G-zSE_G,\qquad R^+=\bar R+zSE_R.
\]

The current implementation uses normal-approximation bounds. They are not distribution-free and require calibration; dependence, heavy tails, small samples, and distribution shift can invalidate nominal coverage.

## 3.2 Implemented candidate rule

For retention weight \(\rho\), retention budget \(b\), and declared cost \(c\), the current evaluator accepts only if

\[
G^->0,\qquad R^+\le b,\qquad G^- -\rho R^+-c>0.
\]

Otherwise it abstains. Candidate ranking orders accepted candidates by conservative net gain.

## 3.3 Conditional gate proposition

**Proposition (soundness conditional on valid intervals).** Suppose the intervals used by the gate simultaneously contain the true estimands, i.e.

\[
G_F(u;S)\ge G^-,\qquad R_O(u;S)\le R^+.
\]

If the candidate passes all three inequalities above, then

\[
G_F(u;S)>0,\quad R_O(u;S)\le b,\quad
U_\rho(u;S)>0.
\]

**Proof.** From interval validity and \(G^->0\), \(G_F>0\). From \(R_O\le R^+\le b\), retention damage is within budget. Finally,

\[
U_\rho=G_F-\rho R_O-c
\ge G^- -\rho R^+-c>0.
\]

\(\square\)

This is a deterministic implication conditional on valid bounds. It does not prove that the current normal-approximation intervals have their nominal coverage.

### Inferential audit of the current implementation

The implementation uses \(\bar X\pm z s_X/\sqrt n\) with a normal critical value and sample standard deviation. This is a normal approximation, not an exact finite-sample interval merely because observations are normal; under an i.i.d. Gaussian sampling model with unknown variance, the corresponding exact marginal interval uses a Student-\(t\) critical value. Under non-Gaussian data, finite-sample validity needs another justified assumption and method (for example, bounded observations with a suitable concentration bound, or a justified sub-Gaussian/robust procedure).

The engine's discovery-stage Bonferroni adjustment covers the finite candidate batch within one call only when that batch is fixed independently of the discovery observations and the marginal bounds are valid. In the validated API, the final candidate is selected using discovery data and then evaluated on fresh independent validation data; that independence is what protects the final validation inference from discovery-stage selection. The API cannot verify that the candidate batch was predeclared or that validation data are fresh. The validation-stage adjustment covers the two one-sided claims for one selected candidate in that call. Neither adjustment allocates error probability across repeated calls/rounds. Reusing a validation set adaptively across rounds can invalidate the nominal overall error rate. A sequential guarantee requires a predeclared finite-horizon alpha allocation or a valid time-uniform confidence sequence, together with the corresponding sampling assumptions.

## 3.4 Structural validity is a separate gate

Statistical utility does not imply structural validity. A candidate must also satisfy schema/type constraints, size and compute limits, provenance requirements, and human-review rules. Candidate payloads in the current implementation are metadata; they are not executed by the RID engine.

## 3.5 M3 status

**Implemented:** candidate validation, paired sample checks, conservative score, abstention, ranking, and a discovery/validation route.

**Not proved:** distribution-free statistical validity, causal effect, global optimality, or guaranteed improvement on future task populations. The two-stage API cannot technically prove that caller-supplied discovery and validation episodes are independent or untouched.

---

# M4 — Few-shot representation stability

## 4.1 Setup

Fix one task and a common support set with \(s\ge1\) examples. Let

\[
Z_c,Z_d\in\mathbb R^{s\times p},\quad y\in\mathbb R^s
\]

be continuous- and discrete-structure support feature matrices and shared support labels. For \(g\in\{c,d\}\), define ridge objectives

\[
F_g(w)=\frac1{2s}\|Z_gw-y\|_2^2+\frac\lambda2\|w\|_2^2,
\qquad \lambda>0.
\]

Gradient descent is \(w_{k+1}^g=w_k^g-\alpha\nabla F_g(w_k^g)\).

Assume

\[
\|Z_c\|_2,\|Z_d\|_2\le B,\quad
\|Z_c-Z_d\|_2\le\delta_Z,\quad
\|y\|_2\le Y,
\]

and all iterates used in the argument satisfy \(\|w_k^g\|_2\le W\). Define

\[
L_*=\frac{B^2}{s}+\lambda,\qquad
\varepsilon_g=\frac{\delta_Z}{s}(2BW+Y).
\]

## 4.2 Gradient perturbation lemma

For every \(\|w\|_2\le W\),

\[
\begin{aligned}
\|\nabla F_c(w)-\nabla F_d(w)\|_2
&=\frac1s\|(Z_c^\top Z_c-Z_d^\top Z_d)w
-(Z_c-Z_d)^\top y\|_2\\
&\le\frac{\delta_Z}{s}(2BW+Y)=\varepsilon_g.
\end{aligned}
\]

Indeed,

\[
Z_c^\top Z_c-Z_d^\top Z_d
=Z_c^\top(Z_c-Z_d)+(Z_c-Z_d)^\top Z_d,
\]

whose operator norm is at most \(2B\delta_Z\). The label term is at most \(\delta_ZY\).

Each Hessian is \(Z_g^\top Z_g/s+\lambda I\), so its eigenvalues lie in \([\lambda,L_*]\).

## 4.3 Finite-step stability theorem

**Theorem.** If \(w_0^c=w_0^d\), \(\alpha\ge0\), and the stated bounded-iterate assumptions hold through step \(K\), then

\[
\boxed{
\|w_K^c-w_K^d\|_2
\le \frac{\varepsilon_g}{L_*}
\left((1+\alpha L_*)^K-1\right).
}
\]

**Proof.** Put \(d_k=\|w_k^c-w_k^d\|_2\). Add and subtract \(\nabla F_d(w_k^c)\). The \(L_*\)-Lipschitz gradient and perturbation lemma imply

\[
d_{k+1}\le(1+\alpha L_*)d_k+\alpha\varepsilon_g.
\]

Since \(d_0=0\), solve the geometric recurrence to obtain the result. \(\square\)

If the initialisations differ, the same recurrence gives

\[
d_K\le(1+\alpha L_*)^K d_0+
\frac{\varepsilon_g}{L_*}\left((1+\alpha L_*)^K-1\right).
\]

## 4.4 Contractive refinement

For \(0<\alpha<2/L_*\), the gradient map of either ridge quadratic is contractive with factor

\[
q=\max\{|1-\alpha\lambda|,|1-\alpha L_*|\}<1.
\]

Consequently,

\[
\boxed{
d_K\le q^K d_0+
\frac{\alpha\varepsilon_g(1-q^K)}{1-q}.
}
\]

For common initialization, the first term is zero. This follows by replacing the Lipschitz step in the recurrence with the contraction bound for the discrete objective's gradient map.

## 4.5 Ridge minimiser stability

Let \(w_c^*,w_d^*\) be the unique minimisers of the two ridge objectives. If \(\|w_d^*\|_2\le W\), then

\[
\boxed{\|w_c^*-w_d^*\|_2\le\varepsilon_g/\lambda.}
\]

**Proof.** Since \(F_c\) is \(\lambda\)-strongly convex, its gradient is \(\lambda\)-strongly monotone:

\[
\lambda\|w_c^*-w_d^*\|_2
\le\|\nabla F_c(w_d^*)-\nabla F_c(w_c^*)\|_2.
\]

Use \(\nabla F_c(w_c^*)=0\), \(\nabla F_d(w_d^*)=0\), and the gradient perturbation lemma at \(w_d^*\). \(\square\)

This bound is for the ridge minimisers under the same feature/label assumptions; it is not a deep-network theorem.

## 4.6 Finite-query MSE bridge

Let \(Q_c,Q_d\in\mathbb R^{m\times p}\) be query design matrices and let \(y_q\in\mathbb R^m\) be shared query labels used only after adaptation. Let \(r_g=Q_gw_g-y_q\). Then

\[
\|Q_cw_c-Q_dw_d\|_2
\le \|Q_c\|_2\|w_c-w_d\|_2+
\|Q_c-Q_d\|_2\|w_d\|_2.
\]

Using \(|a^2-b^2|=|a-b||a+b|\) and Cauchy–Schwarz,

\[
\boxed{
|\mathrm{MSE}_c-\mathrm{MSE}_d|
\le\frac{\|r_c\|_2+\|r_d\|_2}{m}
\left(\|Q_c\|_2\|w_c-w_d\|_2+
\|Q_c-Q_d\|_2\|w_d\|_2\right).
}
\]

This is a finite-query deterministic inequality. It is not a population generalisation bound.

## 4.7 M4 scope and missing extension

A finite-horizon nonconvex perturbation theorem that removes the contraction/strong-convexity premise is now recorded in [RID theory audit and replacement programme](RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md). It still requires uniform gradient smoothness and cross-structure gradient discrepancy over the trajectory region; it does not establish the graph-to-gradient bridge for learned RID encoders.

The results above concern regularised linear readouts with a common support-label vector. They do not establish stability for arbitrary ReLU GNNs, attention networks, nonconvex optimisers, stochastic training, or arbitrary task distributions. A population few-shot claim needs a separate task-sampling/generalisation theorem and an explicit relationship between graph/representation distance and the support/query feature distances.

---


## 4.8 No-free-lunch limit: structural proximity alone is insufficient

**Proposition (no universal risk-transfer modulus from distance alone).** Let
\((\mathcal S,d)\) be a metric space containing two distinct structures
\(S_0,S_1\) with \(d(S_0,S_1)\le\varepsilon\), where
\(\varepsilon>0\). Consider the class of all future-risk functionals
\(J:\mathcal S\to[0,1]\), with no continuity or Lipschitz restriction.
Then
\[
\sup_J |J(S_0)-J(S_1)|=1.
\]
Consequently, no nontrivial universal bound strictly below one on
\(|J(S_0)-J(S_1)|\) follows from structural distance alone. If the space
contains distinct pairs at arbitrarily small positive distances, no
uniform modulus \(\omega(\varepsilon)\to0\) can be guaranteed over this
class of risk functionals.

**Proof.** Since \(J\) takes values in \([0,1]\), the absolute difference
is at most one. Define an admissible functional by setting
\(J(S_0)=0\), \(J(S_1)=1\), and assigning any values in \([0,1]\) to
the remaining structures. This achieves difference one, proving the
supremum. Repeating the construction for any distinct pair at arbitrarily
small positive distance rules out a uniform modulus tending to zero.
\(\square\)

**Interpretation.** This is an impossibility result about what follows from
the distance premise alone; it is not a claim that a particular real task
distribution has a discontinuous risk. To derive a transfer bound, RID must
supply an additional bridge, such as a Lipschitz bound for the encoder,
adaptation map, and query loss, or a direct task-distribution discrepancy
bound. The conditional ridge and fixed-weight GNN results in M4 provide
such bridges only under their stated assumptions; they do not establish
one for arbitrary learned or nonconvex networks.

# M5 — Retention, versioning, and convergence

## 5.1 Per-update versus cumulative retention

Let \(J_O(S)\) be the risk on one fixed, predeclared old-task distribution. For a sequence \(S_0,S_1,\ldots,S_T\), define incremental damage

\[
r_t=J_O(S_t)-J_O(S_{t-1}).
\]

Then the exact telescoping identity is

\[
J_O(S_T)-J_O(S_0)=\sum_{t=1}^{T}r_t.
\]

**Proposition (cumulative retention budget).** If \(r_t\le b_t\) for each \(t\), then

\[
J_O(S_T)-J_O(S_0)\le\sum_{t=1}^{T}b_t.
\]

If the stronger condition \(r_t\le0\) holds at every update, old-task risk never increases along the sequence.

**Proof.** Sum the defining differences; all intermediate terms cancel. Apply each upper bound. \(\square\)

A per-candidate budget \(r_t\le b\) therefore permits cumulative degradation as large as \(Tb\). It does not imply a fixed global budget \(b\) after \(T\) updates.

**Implementation boundary:** RID now provides an opt-in cumulative retention ledger. The reference identifier must denote one fixed old-task evaluation distribution/dataset and metric protocol, not a fixed model snapshot. For commit \(t\), the supplied bound must cover the consecutive increment \(r_t=J_O(S_t)-J_O(S_{t-1})\), evaluated on comparable episodes from that same fixed task reference. Then, and only then, summing the bounds follows the telescoping identity. Comparing every candidate only with the original model \(S_0\) and summing those cumulative differences is incorrect. The ledger enforces arithmetic accounting only; the API cannot verify baselines, episode pairing, task identity, or statistical coverage. The current normal-approximation evaluator does not provide time-uniform or distribution-free coverage.

## 5.2 Version-store invariants

A versioned store can be modelled as a directed history graph \(H=(V_H,E_H)\), where each version \(v\) stores a state snapshot, a parent pointer, and a change identifier. The intended invariants are:

1. An initial root version exists.
2. Every non-root version points to an existing earlier parent.
3. A commit appends a new version and changes the current pointer atomically.
4. A rejected evaluation cannot create a committed version.
5. Rollback changes the current pointer to an existing verified snapshot.
6. Integrity checks validate state encoding and stored checksums.

For the in-memory store, snapshots are copied on insertion and retrieval. The SQLite adapter uses transactions, WAL mode, checksums, state-size limits, and rollback checks. A checksum detects accidental corruption; it is not an authenticity mechanism against an attacker able to rewrite both data and checksum. SQLite WAL is not a distributed consensus protocol.

**Conditional rollback proposition.** If the stored snapshot for version \(v\) is intact and the store's rollback operation completes atomically, then after rollback the current state equals the stored state snapshot at \(v\).

This is a storage-state statement, not a guarantee that external model weights, files, services, or side effects are rolled back.

## 5.3 Conditional finite-state convergence

**Proposition (finite-state strict-potential termination).** Let \(\mathcal K\) be a finite set of reachable states. Suppose every committed transition \(K_t\to K_{t+1}\) strictly increases a scalar potential \(\Phi:\mathcal K\to\mathbb R\). Then no state can repeat, and the sequence contains at most \(|\mathcal K|-1\) committed transitions.

**Proof.** A repeated state would have the same potential, contradicting strict increase along every transition between its two occurrences. Since there are only \(|\mathcal K|\) states, at most \(|\mathcal K|-1\) transitions can occur without repetition. \(\square\)

This result does not apply to RID merely because it has an acceptance score. The current implementation does not establish a finite reachable state space or a strictly increasing true potential. Its empirical confidence-bound score is not a Lyapunov function. General convergence of repeated structural evolution remains open.

## 5.4 M5 status

**Implemented:** version history, guarded commits, rollback, checksums, SQLite transactions/WAL, backup functionality, size limits, tests for several failure modes, and an opt-in fixed-reference cumulative retention ledger stored in versioned state.

**Open:** statistical calibration and simultaneous/time-uniform validity of per-update bounds; external side-effect rollback; multi-process and disk-failure reliability; verified backup/restore drills; a mathematically justified monotone potential or other convergence conditions for repeated evolution.

---

# M6 — Unified conditional RID result

## 6.1 Pipeline abstraction

Let \(K_t\) be the current knowledge state and \(\mathcal U_t\) the finite candidate set. A pipeline round consists of:

1. provenance-linked hypothesis registration;
2. explicit human review;
3. discovery evaluation;
4. selection of at most one candidate;
5. independent validation;
6. guarded version-store commit;
7. optional descriptive counterfactual comparison and FLIS analysis.

Let \(\mathsf{Valid}_t(u)\) mean that the candidate is structurally admissible and that its discovery/validation protocol satisfies the declared data-separation rules. Let \(G_t^-(u)\) and \(R_t^+(u)\) be valid lower/upper bounds for future gain and retention damage, and let \(C_t(u)\) be cost.

## 6.2 Conditional commit theorem

**Theorem (validated commit soundness).** Suppose for a proposed candidate \(u_t\):

1. the hypothesis has received the required human-supported review;
2. \(\mathsf{Valid}_t(u_t)\) holds;
3. discovery and validation data are independent in the sense required by the declared protocol;
4. the validation bounds are simultaneously valid for the true future gain and retention damage;
5. the commit rule requires
   \[
   G_t^-(u_t)>0,\quad R_t^+(u_t)\le b_t,\quad
   G_t^-(u_t)-\rho R_t^+(u_t)-C_t(u_t)>0;
   \]
6. the version store atomically commits only candidates that pass validation.

Then every committed candidate has positive true future-task gain, true retention damage at most \(b_t\), and positive true net utility, relative to the task distributions and baseline used to define those quantities.

**Proof.** By assumption 4, \(G_t(u_t)\ge G_t^-(u_t)\) and \(R_t(u_t)\le R_t^+(u_t)\). The three gate inequalities imply \(G_t(u_t)>0\), \(R_t(u_t)\le b_t\), and

\[
G_t(u_t)-\rho R_t(u_t)-C_t(u_t)
\ge G_t^-(u_t)-\rho R_t^+(u_t)-C_t(u_t)>0.
\]

Assumption 6 ensures that no other candidate can enter the committed history through this path. \(\square\)

This theorem is conditional. In particular, the current normal-approximation intervals do not automatically satisfy assumption 4, and the API cannot verify assumption 3. Therefore it is a formal contract for a correctly calibrated deployment protocol, not an unconditional guarantee of the present package.

## 6.3 Composition with cumulative retention

If, in addition, every committed transition is measured against the same fixed old-task risk \(J_O\) and has \(r_t\le b_t\), then after \(T\) commits

\[
J_O(S_T)-J_O(S_0)\le\sum_{t=1}^{T}b_t.
\]

A fixed global retention budget \(B\) can be enforced arithmetically by the opt-in RID ledger, which requires a stable reference identifier and stores the cumulative sum of supplied per-update upper bounds. The ledger rejects a commit if that sum exceeds \(B\). This implies the desired risk bound only if each entry bounds the consecutive difference \(J_O(S_t)-J_O(S_{t-1})\), all measured on the same fixed old-task evaluation distribution/protocol, and the bounds are valid simultaneously. The reference identifier names that evaluation distribution/protocol; it is not the baseline model. If entries instead bound \(J_O(S_t)-J_O(S_0)\), they must not be summed. The normal-approximation evaluator is not a time-uniform confidence sequence, so the statistical premise remains an open requirement.

## 6.4 What M6 does not prove

The unified theorem is a per-round conditional implication. For repeated adaptive rounds, its statistical premise must hold jointly over the entire sequence; independent fresh validation data per round or an explicit sequential error-control method is needed. The current API does not enforce either design.

The unified theorem does not prove:

- that RID's estimators have valid statistical coverage on arbitrary data;
- that a particular structural intervention improves an unknown task population;
- that the five modules are novel relative to existing systems;
- that a deep neural network is stable under arbitrary structural changes;
- that every sequence of accepted changes converges;
- that a software-level rollback reverses external side effects;
- that RID outperforms existing AI frameworks.

Those are separate empirical, mathematical, and engineering questions.

---

# M1–M6 completion ledger

| Milestone | What is now formalised | Remaining evidence required |
|---|---|---|
| M1 Foundations | Structure/state/task/adaptation/utility/intervention definitions | Application-specific schema and independent review |
| M2 FLIS | Exact Möbius identity, order variance, second-order approximation and conditional error bound | Certified \(M_3\), derivative uncertainty, scalable approximation |
| M3 Evolution | Explicit acceptance rule and conditional soundness proposition | Calibrated intervals, distribution-shift checks, module validation |
| M4 Few-shot transfer | Gradient perturbation, finite-step and contractive bounds, minimiser stability, finite-query MSE bridge | Independent proof review; extension to deep/nonconvex learners; population task bound |
| M5 Retention/convergence | Cumulative-retention telescoping proposition, version invariants, finite-state strict-potential termination, optional arithmetic retention ledger | Simultaneous statistical validity, external rollback, reliability testing, actual monotone potential |
| M6 Unified theory | Conditional validated-commit theorem and composition with cumulative retention | Valid statistical coverage, protocol enforcement, independent review and real-data evidence |

## Research conclusions

1. The finite-set FLIS transform is mathematically exact by standard Möbius inversion.
2. The second-order FLIS error bound is deterministic only when the uniform third-derivative bound is valid on the full intervention cube.
3. The few-shot stability result is a valid conditional result for ridge-regularised linear adaptation under its boundedness assumptions; it is not a general deep-GNN or population theorem.
4. The current evolution gate is a normal-approximation decision rule, not a distribution-free certificate.
5. RID now has an opt-in arithmetic cumulative-retention ledger; it becomes a statistical risk guarantee only under valid simultaneous per-update bounds against one fixed reference.
6. A finite-state strict-potential condition gives termination, but the current RID implementation has not established that condition.
7. The integrated theorem states what follows if the required mathematical and statistical certificates are valid. It does not establish that the current software automatically supplies those certificates.

## External review checklist

An independent reviewer should:

- verify every inequality and quantifier in M2, M4, M5, and M6;
- check the Taylor remainder norm convention and all corner multiplicities;
- check the ridge stability recurrences and minimiser perturbation argument;
- inspect the implementation against the exact mathematical definitions;
- audit the statistical coverage assumptions and sequential selection procedure;
- compare the actual algorithms with continual learning, meta-learning, graph structure learning, robust optimisation, and automated scientific discovery literature;
- record corrections, counterexamples, references, reviewer independence, date, and exact commit.

**Review status:** pending. This document does not claim independent validation or mathematical novelty.
