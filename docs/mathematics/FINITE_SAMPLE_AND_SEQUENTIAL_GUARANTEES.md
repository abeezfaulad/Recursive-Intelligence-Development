# RID theory completion supplement: finite-sample, sequential, drift, and evolution results

**Status:** new conditional results with proofs; not an independent review or an implementation certificate.  
**Applies to:** the M1–M6 specification on the same branch.  
**Claim policy:** every result below is conditional on its explicit sampling, boundedness, and protocol assumptions. No novelty or superiority claim is made.

This supplement closes several gaps identified in the existing M1–M6 proof review. It does not silently upgrade the existing software's normal-approximation evaluator into a finite-sample or sequentially valid procedure.

## 1. Notation

Let \(N=\{1,\ldots,n\}\) be a fixed, finite intervention universe, \(\mathcal C=2^N\), and \(\tau_1,\ldots,\tau_m\) be task episodes. For each episode and coalition, let

\[
V_i(C)=L_i(\varnothing)-L_i(C).
\]

Assume all losses are in \([0,1]\), so \(V_i(C)\in[-1,1]\). The population future benefit is

\[
V_F(C)=\mathbb E_{\tau\sim P_F}[V_\tau(C)]
\]

and the empirical estimate is

\[
\widehat V_m(C)=\frac1m\sum_{i=1}^m V_i(C).
\]

The finite intervention universe must be fixed independently of the validation observations. The same sampled task episodes may evaluate every coalition; no independence across coalitions is required. Independence is required across the episode sampling units. If graphs share a scaffold or another dependency cluster, the independent unit must be the cluster, and the per-cluster aggregate must obey the stated range.

## 2. Uniform finite-sample future-benefit bound

### Theorem 2.1 — Uniform coalition concentration

Suppose \(\tau_1,\ldots,\tau_m\) are independent draws from the declared future-task sampling distribution and \(V_i(C)\in[-1,1]\) for every fixed \(C\subseteq N\). Then, for any \(\delta\in(0,1)\), with probability at least \(1-\delta\),

\[
\sup_{C\subseteq N}|\widehat V_m(C)-V_F(C)|
\le
\epsilon_m,\qquad
\epsilon_m=
\sqrt{\frac{2}{m}\ln\left(\frac{2^{n+1}}{\delta}\right)}.
\]

**Proof.** For one fixed coalition \(C\), Hoeffding's inequality for independent variables in an interval of length two gives

\[
\Pr(|\widehat V_m(C)-V_F(C)|>\epsilon)
\le 2\exp(-m\epsilon^2/2).
\]

There are \(2^n\) coalitions. The union bound gives

\[
\Pr\left(\exists C\subseteq N:
|\widehat V_m(C)-V_F(C)|>\epsilon\right)
\le 2^{n+1}\exp(-m\epsilon^2/2).
\]

Substituting the stated \(\epsilon_m\) makes the right-hand side \(\delta\). \(\square\)

The bound is distribution-free within the independent bounded-sampling model. It is not valid merely because a dataset contains many graphs: the sampling unit must be independent, and the task population must match the declared target distribution.

### Corollary 2.2 — FLIS interaction uncertainty

Define population and empirical FLIS coefficients by

\[
\Delta_F(B)=\sum_{C\subseteq B}(-1)^{|B|-|C|}V_F(C),
\qquad
\widehat\Delta_m(B)=
\sum_{C\subseteq B}(-1)^{|B|-|C|}\widehat V_m(C).
\]

On the event in Theorem 2.1,

\[
\boxed{
|\widehat\Delta_m(B)-\Delta_F(B)|
\le (2^{|B|}-1)\epsilon_m.
}
\]

**Proof.** Subtract the two Möbius sums and apply the triangle inequality. The empty-coalition improvement is identically zero, leaving \(2^{|B|}-1\) nonempty terms, each bounded by \(\epsilon_m\). \(\square\)

A universally valid but sometimes trivial refinement is to replace the right-hand side by

\[
\min\{2(2^{|B|}-1),(2^{|B|}-1)\epsilon_m\},
\]

because both population and empirical interaction coefficients are sums of \(2^{|B|}-1\) terms in \([-1,1]\).

### Corollary 2.3 — Truncated FLIS lower confidence bound

For \(A\subseteq N\) and truncation order \(r\), define

\[
\widehat V_r(A)=
\sum_{\substack{B\subseteq A\\1\le |B|\le r}}
\widehat\Delta_m(B).
\]

Suppose first that a deterministic bound controls the omitted interaction tail:

\[
\left|
\sum_{\substack{B\subseteq A\\|B|>r}}\Delta_F(B)
\right|
\le\beta_r(A).
\]

Then, with probability at least \(1-\delta\),

\[
\boxed{
V_F(A)\ge
\widehat V_r(A)
-
\epsilon_m
\sum_{k=1}^{\min(r,|A|)}
{|A|\choose k}(2^k-1)
-\beta_r(A).
}
\]

**Proof.** Möbius inversion gives \(V_F(A)=\sum_{\varnothing\ne B\subseteq A}\Delta_F(B)\). Split this sum into orders at most \(r\) and the omitted tail. Apply Corollary 2.2 to every retained interaction and sum the absolute errors by the triangle inequality; then subtract the deterministic tail bound. \(\square\)

If the tail bound is itself statistical with failure probability \(\delta_{\rm tail}\), the combined guarantee is at least \(1-\delta-\delta_{\rm tail}\) by a union bound (or better if a joint construction proves a stronger result). It is not valid to attach the same confidence level to both components without accounting for both failure events.

**Interpretation and limit.** This gives a finite-sample path from intervention-coalition FLIS to expected future-task benefit. Without a defensible \(\beta_r(A)\), truncation alone cannot certify the sign of total coalition benefit. Exact full-order FLIS or direct coalition evaluation avoids the truncation-tail premise, but still requires sampling uncertainty control. The \(2^n\) factor makes this bound conservative for large intervention sets.

## 3. Sequential validation for repeated adaptive commits

A per-call confidence interval does not automatically control error over an adaptive sequence. The following result supplies a valid allocation when every round receives fresh validation observations.

At round \(t\), the candidate and its evaluation protocol must be fixed using only the history available before the round's validation sample is drawn. Let future-gain observations be \(G_{t,i}\in[-1,1]\), \(i=1,\ldots,m^G_t\), and retention-damage observations be \(R_{t,j}\in[-1,1]\), \(j=1,\ldots,m^R_t\). The two sample counts may differ, and the two estimands need not be sampled from the same population. Conditional on the pre-validation history, each sequence must consist of independent draws from its declared fixed round-specific distribution.

Allocate

\[
\delta_t=\frac{6\delta}{\pi^2t^2},
\qquad
\sum_{t=1}^{\infty}\delta_t=\delta.
\]

Define

\[
q^G_t=\sqrt{\frac{2}{m^G_t}\ln\frac{2}{\delta_t}},
\qquad
q^R_t=\sqrt{\frac{2}{m^R_t}\ln\frac{2}{\delta_t}},
\]

and

\[
G^-_t=\overline G_t-q^G_t,
\qquad
R^+_t=\overline R_t+q^R_t.
\]

### Theorem 3.1 — Time-uniform, all-round validation coverage

With probability at least \(1-\delta\), simultaneously for every round \(t\ge1\),

\[
G_t\ge G^-_t,\qquad R_t\le R^+_t,
\]

where \(G_t\) and \(R_t\) are the true round-specific expected future gain and retention damage.

**Proof.** Conditional on the history before round \(t\), the candidate is fixed and the round's validation observations are fresh independent bounded samples. The one-sided Hoeffding inequality gives

\[
\Pr(G_t<G^-_t\mid\mathcal H_{t-1})\le\delta_t/2,
\quad
\Pr(R_t>R^+_t\mid\mathcal H_{t-1})\le\delta_t/2.
\]

Taking expectations preserves these bounds unconditionally. A union bound over the two claims and all rounds gives total failure probability at most

\[
\sum_{t=1}^{\infty}(\delta_t/2+\delta_t/2)=\delta.
\]

No independence between the future-gain and retention-damage estimators is needed for this union bound. \(\square\)

### Corollary 3.2 — Simultaneously valid sequential commit gate

Suppose the commit rule accepts only if

\[
G^-_t>0,\qquad R^+_t\le b_t,\qquad
G^-_t-\rho R^+_t-C_t>0.
\]

On the event of Theorem 3.1, every accepted commit has true positive future gain, true retention damage at most \(b_t\), and positive true net utility \(G_t-\rho R_t-C_t\).

**Proof.** Substitute the simultaneous inequalities \(G_t\ge G^-_t\) and \(R_t\le R^+_t\) into the three gate inequalities. \(\square\)

This theorem is a mathematical design, not a claim that the current RID evaluator implements this schedule. The existing normal-approximation path is not this procedure. A software implementation must persist the round index, allocate alpha before validation, reject reused/adaptively exposed validation observations, and record the sampling-unit identity and bounds. If the candidate batch itself is evaluated on discovery data, batchwise discovery coverage also requires the batch to be fixed before that discovery sample or a separate adaptive-inference correction.

### 3.3 PostgreSQL implementation

The repository now includes RIDFramework.evaluate_and_apply_sequential for a persistent PostgresKnowledgeStore. It durably reserves a round and unique validation source, records the alpha allocation before opening the validation callback, checks candidate/evaluator digests and sampling-unit identifiers, and atomically commits the knowledge version with the consumed-unit ledger. Failed validation and failed commits abstain; reserved rounds are never recycled. See [the implementation protocol](DURABLE_SEQUENTIAL_VALIDATION_PROTOCOL.md) and tests/test_sequential_commit_protocol.py.

This closes the persistent engineering integration gap, not the scientific assumptions. Unit IDs do not prove independence, source IDs do not prove that a holdout was never exposed, and caller-supplied evaluator digests are not independently inspected. The adapter provides one PostgreSQL transactional authority; replication, failover fencing, and multi-primary consistency are deployment concerns, not guarantees supplied by RID. The guarantee remains conditional on fresh independent bounded sampling and a frozen, correctly identified evaluator.


## 4. Distribution-drift adjustment

Let \(P\) be a reference task distribution and \(Q_t\) the round-\(t\) validation distribution. Define total variation distance by

\[
d_{\rm TV}(P,Q)=\sup_A|P(A)-Q(A)|.
\]

For every measurable \(f\in[-1,1]\),

\[
|\mathbb E_Pf-\mathbb E_Qf|\le2d_{\rm TV}(P,Q).
\]

### Theorem 4.1 — Drift-adjusted lower bound

Suppose the round-\(t\) candidate is fixed before validation, the \(m_t\) validation outcomes are independent samples from \(Q_t\), each future-gain outcome is in \([-1,1]\), and \(d_{\rm TV}(P,Q_t)\le\gamma_t\). Then, with probability at least \(1-\alpha\),

\[
\boxed{
G_P\ge
\overline G_t
-\sqrt{\frac{2}{m_t}\ln\frac1\alpha}
-2\gamma_t.
}
\]

**Proof.** One-sided Hoeffding gives the lower confidence bound for \(G_{Q_t}\) with failure probability at most \(\alpha\). The total-variation inequality gives \(G_P\ge G_{Q_t}-2\gamma_t\). Combining them proves the result. \(\square\)

The same result applies to retention damage with its own reference/validation distributions and drift bound. If \(\gamma_t\) is unknown, this theorem does not certify performance on \(P\). Recent-task performance is not automatically a guarantee for an older or future population.

## 5. Composition: graph-operator stability to few-shot ridge stability

The existing multi-layer fixed-weight GNN theorem bounds the encoder output perturbation. The existing ridge theorem bounds adaptation when support feature matrices are close. These can be composed under a shared fixed encoder and a Lipschitz graph-level readout.

For each support graph \(j\in\{1,\ldots,s\}\), let \(A_{c,j},A_{d,j}\) be its two propagation operators, with

\[
\delta_{A,j}=\|A_{c,j}-A_{d,j}\|_2,\quad
a_{c,j}=\|A_{c,j}\|_2,\quad
a_{d,j}=\|A_{d,j}\|_2.
\]

Let \(W_1,\ldots,W_L\) be shared fixed layer weights and \(w_\ell=\|W_\ell\|_2\). Use the same feature matrix \(X_j\) for the two versions of support graph \(j\), and the same 1-Lipschitz, zero-preserving activation at every layer. Define

\[
K_{L,j}=
\delta_{A,j}
\sum_{r=1}^{L}
\left(\prod_{k=1}^{r-1}a_{d,j}w_k\right)
w_r
\left(\prod_{k=r+1}^{L}a_{c,j}w_k\right).
\]

Let \(\Pi\) be a shared graph-level readout that is 1-Lipschitz from Frobenius norm to Euclidean norm, and let \(z_{c,j},z_{d,j}\) be the two graph embeddings. Then the multi-layer stability theorem gives

\[
\|z_{c,j}-z_{d,j}\|_2
\le K_{L,j}\|X_j\|_F.
\]

Stack the embeddings of \(s\) support graphs as rows of \(Z_c,Z_d\in\mathbb R^{s\times p}\).

### Theorem 5.1 — Graph-to-ridge few-shot stability composition

Under the shared-encoder and readout assumptions above,

\[
\boxed{
\|Z_c-Z_d\|_2
\le \|Z_c-Z_d\|_F
\le
\left(\sum_{j=1}^{s}K_{L,j}^2\|X_j\|_F^2\right)^{1/2}
=:\delta_Z.
}
\]

If, in addition, the ridge assumptions of the M4 theorem hold with
\(\|Z_c\|_2,\|Z_d\|_2\le B\), shared support labels
\(\|y\|_2\le Y\), regularisation \(\lambda>0\), and the discrete
ridge minimiser bounded by \(W\), then

\[
\boxed{
\|w_c^*-w_d^*\|_2
\le
\frac{\delta_Z(2BW+Y)}{s\lambda}.
}
\]

**Proof.** For each support graph, the fixed-weight multi-layer graph stability theorem bounds the hidden-state Frobenius perturbation by \(K_{L,j}\|X_j\|_F\). The 1-Lipschitz readout cannot increase this bound. Squaring the row-wise bounds and summing gives

\[
\|Z_c-Z_d\|_F^2
=\sum_{j=1}^{s}\|z_{c,j}-z_{d,j}\|_2^2
\le\sum_{j=1}^{s}K_{L,j}^2\|X_j\|_F^2.
\]

The spectral norm is no greater than the Frobenius norm. Substituting this support-design mismatch into the existing ridge minimiser-stability theorem proves the second inequality. \(\square\)

**Scope.** This is a genuine composition of the two existing conditional results, but it remains a fixed-weight encoder plus strongly convex ridge-readout theorem. It does not cover graph-dependent learned weights, jointly trained non-convex encoders, changing node correspondences, stochastic optimisation, or population task generalisation. For a query-loss guarantee, the query feature matrices and residuals must also satisfy the separate finite-query MSE bridge; support stability alone is insufficient.

## 6. A computable route to the FLIS third-derivative certificate

The earlier FLIS Taylor theorem requires a uniform bound on the third derivative of the scalar loss over the entire intervention cube. A derivative bound at the baseline is not enough. For a structure-dependent ridge adaptation, the implicit-function theorem supplies a route to such a bound.

Let \(a\in[0,1]^n\) denote continuous intervention coordinates. Let \(R(a,w)\) be a scalar adaptation objective, and define its stationarity map

\[
F(a,w)=\nabla_w R(a,w).
\]

Assume:

1. \(F\) is three-times continuously differentiable on an open neighbourhood of the relevant set.
2. For every \(a\in[0,1]^n\), a unique unconstrained (or interior) minimiser \(w(a)\) exists in a declared compact set, the map \(a\mapsto w(a)\) is continuous, and satisfies \(F(a,w(a))=0\).
3. The Hessian is uniformly positive definite along the solution graph:
   \[
   F_w(a,w(a))=\nabla^2_{ww}R(a,w(a))\succeq\lambda I,\qquad\lambda>0.
   \]
4. The following derivative operator norms, taken uniformly along the solution graph, are finite:
   \[
   A_1=\sup\|F_a\|,\quad A_2=\sup\|F_{aa}\|,\quad A_3=\sup\|F_{aaa}\|,
   \]
   \[
   B_1=\sup\|F_{aw}\|,\quad B_2=\sup\|F_{aaw}\|,
   \]
   \[
   C_2=\sup\|F_{ww}\|,\quad C_3=\sup\|F_{aww}\|,\quad
   D_3=\sup\|F_{www}\|.
   \]

The derivative norms are induced multilinear operator norms, with Euclidean norms on intervention and parameter directions.

### Theorem 6.1 — Uniform derivatives of the ridge solution map

The solution map \(w(a)\) is \(C^3\), and its first three derivatives satisfy

\[
K_1:=\sup\|Dw\|\le\frac{A_1}{\lambda},
\]

\[
K_2:=\sup\|D^2w\|
\le\frac{A_2+2B_1K_1+C_2K_1^2}{\lambda},
\]

and

\[
\boxed{
K_3:=\sup\|D^3w\|
\le\frac{
A_3+3B_2K_1+3C_3K_1^2+D_3K_1^3
+3B_1K_2+3C_2K_1K_2
}{\lambda}.
}
\]

**Proof.** Since \(F_w\succeq\lambda I\), it is invertible and
\(\|F_w^{-1}\|_2\le1/\lambda\). The implicit-function theorem gives a
\(C^3\) solution map locally; uniqueness makes these local maps agree on
overlaps, yielding a \(C^3\) map on the intervention domain.

Differentiate \(F(a,w(a))=0\) once in direction \(h\):

\[
F_a[h]+F_w[Dw[h]]=0.
\]

Thus \(\|Dw\|\le A_1/\lambda=K_1\).

Differentiate twice in directions \(h,k\):

\[
\begin{aligned}
0={}&F_{aa}[h,k]+F_{aw}[h,Dw[k]]
+F_{aw}[k,Dw[h]]\\
&+F_{ww}[Dw[h],Dw[k]]+F_w[D^2w[h,k]].
\end{aligned}
\]

Multiplying by \(F_w^{-1}\), taking operator norms, and using the \(K_1\)
bound gives the stated \(K_2\).

Differentiate a third time in directions \(h,k,l\). The terms not containing
\(D^3w\) are: one \(F_{aaa}\) term; three permutations of \(F_{aaw}\,Dw\);
three permutations of \(F_{aww}(Dw,Dw)\); one \(F_{www}(Dw,Dw,Dw)\);
three permutations of \(F_{aw}\,D^2w\); and three permutations of
\(F_{ww}(D^2w,Dw)\). The remaining term is \(F_w[D^3w[h,k,l]]\).
Applying the corresponding uniform bounds and
\(\|F_w^{-1}\|_2\le1/\lambda\) gives the displayed \(K_3\) inequality.
\(\square\)

### Corollary 6.2 — Certified third derivative of the adapted query loss

Let the scalar query loss be

\[
L(a)=\ell(a,w(a)),
\]

where \(\ell\) is \(C^3\) on the relevant joint domain. Equip the product
space with the norm

\[
\|(a,w)\|_\oplus=\|a\|_2+\|w\|_2.
\]

Let

\[
M_{\ell,j}=\sup\|D^j\ell\|_\oplus,\qquad j=1,2,3.
\]

Then

\[
\boxed{
\sup_{a\in[0,1]^n}\|D^3L(a)\|_{\rm op}
\le
M_{\ell,3}(1+K_1)^3
+3M_{\ell,2}(1+K_1)K_2
+M_{\ell,1}K_3.
}
\]

**Proof.** Define \(q(a)=(a,w(a))\). Under the sum product norm,
\(\|Dq\|\le1+K_1\), \(\|D^2q\|\le K_2\), and
\(\|D^3q\|\le K_3\). The third-order chain rule gives

\[
D^3(\ell\circ q)
=D^3\ell[Dq,Dq,Dq]
+3D^2\ell[D^2q,Dq]
+D\ell[D^3q],
\]

where the middle term denotes the three permutations. Taking operator norms
proves the bound. \(\square\)

The resulting right-hand side is a valid \(M_3\) for the FLIS Taylor
remainder, provided every derivative bound is certified uniformly over the
full intervention cube and the continuous relaxation matches the exact
Boolean-coalition losses at every corner.

### Corollary 6.3 — Explicit derivative constants for a ridge support objective

Consider the concrete support objective

\[
R(a,w)=\frac{1}{2s}\|Z(a)w-y\|_2^2+\frac{\lambda}{2}\|w\|_2^2,
\qquad \lambda>0,
\]

where \(Z(a)\in\mathbb R^{s\times p}\) is \(C^3\) on the intervention cube. Assume

\[
\sup_a\|Z(a)\|_2\le B_0,\qquad
\sup_a\|D^jZ(a)\|_{\rm op}\le z_j,\quad j=1,2,3,
\]

\[
\|y\|_2\le Y,\qquad \sup_a\|w(a)\|_2\le W.
\]

Here \(D^jZ\) is measured as a multilinear map from \(j\) Euclidean intervention directions to the spectral norm of the resulting matrix.

For this objective, the constants in Theorem 6.1 may be chosen as

\[
A_1=\frac{z_1(2B_0W+Y)}{s},
\]

\[
A_2=\frac{z_2(2B_0W+Y)+2z_1^2W}{s},
\]

\[
A_3=\frac{z_3(2B_0W+Y)+6z_1z_2W}{s},
\]

\[
B_1=\frac{2B_0z_1}{s},\qquad
B_2=\frac{2B_0z_2+2z_1^2}{s},
\]

and

\[
C_2=C_3=D_3=0.
\]

Thus the \(K_1,K_2,K_3\) formulas in Theorem 6.1 become explicit functions of
\(B_0,z_1,z_2,z_3,Y,W,s,\lambda\).

**Proof.** Write

\[
M(a)=\frac{Z(a)^\top Z(a)}s+\lambda I,\qquad
b(a)=\frac{Z(a)^\top y}s,
\]

so \(F(a,w)=M(a)w-b(a)\) and \(F_w=M(a)\succeq\lambda I\). The product rule gives

\[
\|DM\|\le\frac{2B_0z_1}{s},\qquad
\|D^2M\|\le\frac{2B_0z_2+2z_1^2}{s},
\]

\[
\|D^3M\|\le\frac{2B_0z_3+6z_1z_2}{s}.
\]

Also \(\|D^jb\|\le z_jY/s\) for \(j=1,2,3\). Since
\(F_a=D M\,w-D b\), \(F_{aa}=D^2M\,w-D^2b\), and
\(F_{aaa}=D^3M\,w-D^3b\), the stated \(A_j\) bounds follow. Since
\(F_{aw}=DM\) and \(F_{aaw}=D^2M\), the \(B_j\) bounds follow. Finally,
\(F\) is affine in \(w\), so \(F_{ww}=F_{aww}=F_{www}=0\). \(\square\)

This corollary makes the certificate computationally actionable if the
encoder's first three intervention derivatives can themselves be bounded.
It still requires a uniform \(W\) bound for the ridge solution and uniform
\(z_j\) bounds over the full intervention cube.

**Smoothness warning for the current molecular GINE route.** A ReLU-based GINE encoder is generally only piecewise smooth; its third derivative is not defined at activation-boundary crossings. The theorem applies only if the intervention cube stays within a fixed activation region with a certified margin, or if the model is changed to a suitably smooth activation and the full adaptation objective is re-analysed. Categorical atom/bond edits also require a declared continuous relaxation whose Boolean corners reproduce the exact discrete intervention losses. A numerical interpolation of category IDs is not automatically chemically meaningful. Exact finite-set FLIS remains valid for the discrete coalition table and does not require this smoothness assumption.

**Practical boundary.** This is a proof route, not a numerical certificate
for the current GOOD-PCBA/GINE pipeline. To instantiate it, one must derive
the constants for the actual encoder, adaptation objective, regulariser,
query loss, and parameter domain. A graph-dependent learned encoder or a
non-smooth objective requires a separate argument. If the adaptation
objective is not uniformly strongly convex in \(w\), the inverse-Hessian
bound used here is unavailable.

## 7. Bounded-potential evolution and a finite-commit corollary

Let \(J_F(S)\) and \(J_O(S)\) be the declared future and old-task risks. For \(\rho\ge0\), define

\[
\Phi(S)=-J_F(S)-\rho J_O(S).
\]

For a transition \(S_t\to S_{t+1}\), let

\[
U_t=J_F(S_t)-J_F(S_{t+1})
-\rho[J_O(S_{t+1})-J_O(S_t)]-C_t.
\]

### Lemma 5.1 — Potential identity

\[
\boxed{\Phi(S_{t+1})-\Phi(S_t)=U_t+C_t.}
\]

**Proof.** Expand the left-hand side and collect the future-risk difference, retention-risk difference, and cost term. \(\square\)

### Theorem 5.2 — Bounded-potential asymptotic result

Suppose \(C_t\ge0\), every committed transition has true \(U_t>0\), and \(\Phi(S_t)\le\Phi_{\max}<\infty\) for all reachable states. Then:

1. \(\Phi(S_t)\) increases strictly at every commit;
2. \(\sum_t(U_t+C_t)\le\Phi_{\max}-\Phi(S_0)\);
3. \(U_t\to0\).

**Proof.** Lemma 5.1 gives \(\Delta\Phi_t=U_t+C_t>0\). Summing telescopes and is bounded above by \(\Phi_{\max}-\Phi(S_0)\), so the non-negative series of increments converges. Its terms tend to zero, and \(0<U_t\le U_t+C_t\), hence \(U_t\to0\). \(\square\)

### Corollary 5.3 — Explicit finite commit bound for bounded risks

If additionally \(J_F(S),J_O(S)\in[0,1]\), then \(\Phi(S)\le0\) and \(\Phi(S_0)\ge-(1+\rho)\). If every accepted transition satisfies \(U_t\ge\eta>0\), then

\[
\boxed{T\le\left\lfloor\frac{1+\rho}{\eta}\right\rfloor.}
\]

**Proof.** Every commit increases the potential by \(U_t+C_t\ge\eta\), while the total available increase is at most \(0-(-(1+\rho))=1+\rho\). \(\square\)

**Scope.** This is not a convergence theorem for the current RID code: its confidence-bound ranking score is not known to be a true monotone potential, and its current evaluator does not guarantee \(U_t>0\) for the unknown population. Without a positive uniform margin \(\eta\), strict potential increase gives \(U_t\to0\), not finite termination or global optimality.

## 8. Five-module mathematical contract

The following is a precise abstract contract consistent with the current five module names and documented pipeline. It defines responsibilities; it does not claim that the modules are novel or that their implementation satisfies every scientific assumption.

Let \(K_t\) be the current versioned state, \(\Sigma\) the application schema, \(\mathcal U(K_t)\) the declared candidate universe, and \(\mathcal D_t\) the declared discovery/validation protocol.

| Module | Mathematical input/output contract | Required invariant |
|---|---|---|
| ASSE — Autonomous Structural Self-Evolution | \(A_{\rm S}: (K_t,\Sigma)\mapsto\mathcal U_t\subseteq\mathcal U(K_t)\) | Every proposed operation is typed, schema-checkable, size-bounded and provenance-identifiable; candidate generation alone never commits. |
| SDPE — Scientific Discovery Possibility Engine | \(A_{\rm H}: (K_t,u)\mapsto h_u\), with evidence references and review state | Evidence references are traceability metadata, not proof. A proposal cannot pass the research-review gate without the declared review record. |
| SFS — Structural Future Simulator | \(A_{\rm F}: (K_t,u,\mathcal D_t)\mapsto(\widehat G,\widehat R,\text{uncertainty})\) | Support/discovery/validation/query roles are separated; the sampling unit and target distributions are explicit; query data never influence adaptation or selection. |
| LKR — Lifelong Knowledge Reorganization | \(A_{\rm L}: (K_t,u,\text{certificate})\mapsto K_{t+1}\) or abstention | Only a candidate passing structural, statistical and retention gates is committed; state/version update is atomic; every retention increment uses the same fixed old-task evaluation protocol. |
| CKEE — Counterfactual Knowledge Evolution Engine | \(A_{\rm C}: (K_t,\{u_j\},\text{scenario outcomes})\mapsto\text{comparison}\) | Outputs are descriptive unless an explicit causal identification/randomization design justifies causal language. |

The pipeline composition is

\[
\mathcal U_t=A_{\rm S}(K_t,\Sigma),
\quad
h_u=A_{\rm H}(K_t,u),
\quad
e_u=A_{\rm F}(K_t,u,\mathcal D_t),
\]

followed by a separate gate and then

\[
K_{t+1}=
\begin{cases}
A_{\rm L}(K_t,u,e_u),&\text{if every declared gate passes},\\
K_t,&\text{otherwise}.
\end{cases}
\]

CKEE may compare the selected candidate with no-change and alternative scenarios, but a comparison is not itself an intervention effect unless its identification assumptions hold.

### Proposition 6.1 — Pipeline safety by composition

If (i) ASSE emits only candidates satisfying the structural schema predicate, (ii) SDPE's review predicate is required before evaluation, (iii) SFS supplies simultaneously valid bounds for the declared estimands, (iv) the gate checks those bounds and all costs/budgets, and (v) LKR revalidates the post-transform state and atomically commits only a passing candidate, then every committed transition satisfies the structural predicate and the conditional utility/retention conclusions of the applicable commit theorem.

**Proof.** Structural admissibility follows from (i) and the fact that LKR commits only candidates that pass the gate. The review requirement follows from (ii). Statistical conclusions follow from (iii) and the gate inequalities by the conditional commit proof. Atomicity and rejection behavior follow from (v). No claim follows if any premise is false or merely asserted without evidence. \(\square\)

This proposition is an assume-guarantee composition theorem. It does not prove that the current generic API can independently verify the truth of evidence references, the sampling protocol, the coverage of caller-supplied bounds, or external side-effect reversibility.

## 9. Fundamental limits and non-claims

1. **No universal future-task benefit theorem follows from structural similarity alone.** The M4 ridge result requires bounded support-feature mismatch, shared labels, regularization, and bounded iterates. A graph-distance bound does not imply these conditions unless a separate encoder/operator theorem connects graph distance to feature distance.
2. **Finite samples do not certify an arbitrary unobserved task population without a sampling model.** The concentration theorems above require independent bounded sampling units from the declared target distribution. Distribution drift needs a known or bounded discrepancy such as \(\gamma_t\).
3. **Truncated FLIS needs a tail certificate.** A small low-order interaction estimate cannot rule out large omitted higher-order interactions.
4. **Statistical validity is not causal identification.** Paired or observational scenario comparisons are not automatically causal effects.
5. **Strict potential ascent is not global optimality.** It gives monotonicity and, under boundedness, vanishing increments. A positive uniform margin is needed for the finite commit bound.
6. **Software rollback is not universal rollback.** External weights, files, services, and side effects require separate transactional or compensating mechanisms.
7. **No superiority or novelty claim is established.** The finite-set Möbius transform and Shapley interaction family are established tools; continual graph learning, knowledge-graph evolution, and graph-structure learning are established research areas.

## 10. Implementation gap register

| Result or contract | Mathematical status | Current implementation status |
|---|---|---|
| Uniform finite-sample FLIS concentration | Proved under independent bounded task sampling | Not integrated into core FLIS API |
| FLIS truncation lower bound | Proved if a valid omitted-tail bound exists | Tail certificate not implemented |
| Sequential fresh-validation alpha spending | Proved for fresh conditional independent samples | Standalone `sequential_hoeffding_bounds` helper exists; not wired into the evaluator/commit path, and freshness is not verified |
| Distribution-drift adjustment | Proved if a valid TV bound is supplied | TV estimator/certificate not implemented |
| Bounded-potential theorem | Proved under true positive utility and bounded risk | No verified true potential in current engine |
| Five-module assume-guarantee contract | Formal abstract interface | Current components are minimal research implementations; evidence and sampling premises remain caller-supplied |
| Independent proof review | Not a mathematical theorem | Pending external reviewer |
| Confirmatory future-task benefit | Empirical question | Not established |

## 11. Literature overlap and originality boundary

This supplement does not claim new concentration inequalities, new Möbius inversion, a new continual-learning paradigm, or a new graph-structure-learning paradigm.

Relevant established work includes:

- Möbius transforms and Shapley interaction indices for set functions and feature interactions.
- The Shapley-Taylor interaction index, which explicitly studies higher-order feature interactions and relates them to Taylor expansions of multilinear extensions.
- Continual learning on dynamic graphs, including DyGRAIN and parameter-isolation approaches.
- Continual knowledge-graph embedding under pattern shifts, including PS-CKGE.
- Loss of plasticity in deep continual learning, including continual backpropagation and other variability-preserving approaches; this is related to, but distinct from, catastrophic forgetting.
- Graph structure learning as a mature area for refining or inducing topology for downstream learning.

The potentially distinctive RID hypothesis remains narrower: whether an intervention-coalition interaction signal, combined with few-shot future-task evaluation, explicit retention accounting, and statistically controlled structural commits, yields better future-task utility than carefully matched no-change and established continual-graph-learning baselines at comparable compute cost. This requires a systematic method-level literature review and a confirmatory experiment; the current evidence does not establish it.

Selected references:

1. Sundararajan, Dhamdhere, and Agarwal (2020), “The Shapley Taylor Interaction Index,” ICML/PMLR 119, https://proceedings.mlr.press/v119/sundararajan20a.html
2. Kim, Yun, and Kang (2022), “DyGRAIN: An Incremental Learning Framework for Dynamic Graphs,” IJCAI 2022, https://ijcai.org/proceedings/2022/438
3. Zhang et al. (2023), “Continual Learning on Dynamic Graphs via Parameter Isolation,” SIGIR 2023, https://doi.org/10.1145/3539618.3591652
4. Zhao et al. (2025), “Rethinking Continual Knowledge Graph Embedding: Benchmarks and Analysis,” SIGIR 2025, https://doi.org/10.1145/3726302.3730073
5. Dwork et al. (2015), “The Reusable Holdout: Preserving Validity in Adaptive Data Analysis,” Science 349, https://doi.org/10.1126/science.aaa9375
6. Dohare et al. (2024), “Loss of plasticity in deep continual learning,” Nature 632:768–774, https://www.nature.com/articles/s41586-024-07711-7

## 12. Final theory status

The supplement adds proved conditional results for (i) uniform finite-sample coalition benefit, (ii) FLIS interaction uncertainty, (iii) truncated FLIS with a tail certificate, (iv) sequential fresh-validation coverage across adaptive commits, (v) distribution-drift adjustment, (vi) graph-to-ridge few-shot stability composition, (vii) an implicit-function route to a third-derivative FLIS certificate for strongly convex ridge adaptation, and (viii) bounded-potential evolution. It also fixes a mathematical contract for the five named modules.

It does **not** complete the entire scientific programme. The following remain genuinely open: numerical instantiation of the ridge M3 constants for the actual encoder and loss; a general learned/nonconvex GNN few-shot transfer theorem; an implementable omitted-interaction tail certificate; integration of sequential inference into the commit path; a valid task-drift certificate; independent proof review; a systematic originality audit; and confirmatory evidence that RID improves future-task learning.

A complete theory must be internally consistent and honest about its assumptions. It must not claim universal transfer, convergence, causality, novelty, or superiority where the available results establish only conditional statements.


### 3.1 Empirical-Bernstein alternative for low-variance validation

The package also provides `sequential_empirical_bernstein_bounds`. It uses the
same round-wise allocation `delta_t = 6 delta / (pi^2 t^2)` and splits each
round's error budget between future gain and retention damage. For each claim,
with at least two fresh independent observations in a declared interval
([a,b]), it uses the one-sided empirical-Bernstein radius

[
r_n=
sqrt{\frac{2s_n^2\log(2/\varepsilon)}{n}}
+\frac{7(b-a)\log(2/\varepsilon)}{3(n-1)},
]

where (s_n^2) is the unbiased sample variance and
(arepsilon=\delta_t/2). The resulting future-gain lower bound and
retention-damage upper bound retain the same simultaneous-over-rounds
failure-probability allocation under the fresh, conditionally independent,
bounded-sampling assumptions above.

This can be substantially tighter than Hoeffding when observed variance is
small relative to the declared range. It is not guaranteed to be tighter for
every sample and does not improve validity if the ranges, sampling units, or
freshness assumptions are wrong. It is a standalone bound helper; the RID
commit engine does not automatically select or enforce it.
