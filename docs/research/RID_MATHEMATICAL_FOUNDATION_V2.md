# RID mathematical foundation v2: transfer, FLIS, approximation, and failure conditions

**Status:** consolidated conditional theory; ready for independent mathematical review, not a proof that the current neural implementation satisfies the assumptions.
**Scope:** finite-step few-shot stability, FLIS coalition selection, interaction-based approximation, derivative remainder bounds, and explicit counterexamples.

## 1. Objects and notation

Let \(N=\{1,\ldots,n\}\) index candidate relationships. For \(S\subseteq N\), let \(1_S\in\{0,1\}^n\) be its indicator and let \(v_\tau(S)\) be a population future-task utility under a fixed support-only adaptation protocol. Query data are never used for adaptation, stopping, or candidate selection.

For a continuous extension \(f_\tau:[0,1]^n\to\mathbb R\), assume
\(f_\tau(1_S)=v_\tau(S)\). Its Möbius dividend is
\[
\Delta_\tau(T)=\sum_{S\subseteq T}(-1)^{|T|-|S|}v_\tau(S).
\]
Möbius inversion gives
\[
v_\tau(S)=\sum_{T\subseteq S}\Delta_\tau(T).
\]
This is an exact finite-set identity. It does not assert that higher-order dividends vanish, are small, or are causal.

## 2. Theorem I — finite-step few-shot transfer stability

Let two structures \(G_c,G_d\) have distance \(d_G\). Both learners receive the same task \(\tau\), support examples, labels, preprocessing, and adaptation budget. They use a common aligned parameter space and update maps \(T_c^\tau,T_d^\tau\).

Assume all iterates lie in a common invariant region \(\Theta_0\), and:

**(T1) Contractivity.**
\[
\|T_c^\tau(x)-T_c^\tau(y)\|\le q\|x-y\|,\quad q\in[0,1).
\]

**(T2) Structural update perturbation.**
\[
\sup_{\theta\in\Theta_0}
\|T_c^\tau(\theta)-T_d^\tau(\theta)\|\le K_Gd_G+\epsilon_A.
\]

**(T3) Query-risk regularity.**
\[
|R_c^\tau(x)-R_c^\tau(y)|\le L_Q\|x-y\|,
\quad
\sup_{\theta\in\Theta_0}|R_c^\tau(\theta)-R_d^\tau(\theta)|
\le K_Rd_G+\epsilon_R.
\]

Let \(d_0=\|\theta_{c,0}-\theta_{d,0}\|\). After \(T\) matched support-only updates,
\[
\boxed{
\|\theta_{c,T}-\theta_{d,T}\|
\le q^Td_0+(K_Gd_G+\epsilon_A)\frac{1-q^T}{1-q}.
}
\]
Consequently,
\[
\boxed{
|R_c^\tau(\theta_{c,T})-R_d^\tau(\theta_{d,T})|
\le L_Qq^Td_0+
\left(L_QK_G\frac{1-q^T}{1-q}+K_R\right)d_G
+L_Q\epsilon_A\frac{1-q^T}{1-q}+\epsilon_R.
}
\]

**Proof.** Set \(e_t=\|\theta_{c,t}-\theta_{d,t}\|\). Insert and subtract \(T_c^\tau(\theta_{d,t})\). By (T1) and (T2),
\(e_{t+1}\le qe_t+K_Gd_G+\epsilon_A\).
Iterating the scalar recurrence gives the geometric sum and the parameter bound. For risks, insert and subtract \(R_c^\tau(\theta_{d,T})\), apply the Lipschitz and direct structural-risk bounds in (T3), and substitute the parameter bound. \(\square\)

If \(d_0\le K_0d_G+\epsilon_0\), substitute this into the displayed risk bound to obtain a fully graph-distance-scaled statement plus the explicit initialization error \(L_Qq^T\epsilon_0\).

**Gradient-step sufficient condition.** For \(T_j(\theta)=\theta-\eta\nabla L_j(\theta)\), a uniform bound
\(\|\nabla L_c(\theta)-\nabla L_d(\theta)\|\le K_gd_G+\epsilon_g\) implies (T2) with constants \(K_G=\eta K_g\) and \(\epsilon_A=\eta\epsilon_g\). For a twice differentiable \(\mu\)-strongly-convex, \(L\)-smooth objective on a suitable convex invariant region, gradient descent with \(0<\eta<2/L\) is contractive with
\(q=\max\{|1-\eta\mu|,|1-\eta L|\}<1\).
For nonconvex neural networks this contraction is not automatic and must be proved on the actual invariant region or replaced by a suitable noncontractive stability theorem.

**Interpretation.** The theorem bounds discrepancy between two adapted systems; it does not show either has low risk or that RID is better. Graph similarity alone does not imply (T2), and unrelated parameter coordinates cannot be compared by Euclidean distance without an alignment map.

### Model-specific corollary — the implemented ridge few-shot adapter

The abstract contraction assumption is not needed for every learner. RIDPy's
`RidgeFewShotRegressor` has a closed-form support-set solution, for which a
direct perturbation bound can be proved. This is a concrete instantiation for
the ridge adapter only; it is not a bound for the ReLU MLP or GINE models.

Let \(U,V\in\mathbb R^{n\times p}\) be two aligned support-feature matrices
with the same target vector \(y\). Write \(H=I-\mathbf1\mathbf1^\top/n\),
\(X=HU\), \(Z=HV\), \(y_c=Hy\), and let \(\bar u,\bar v,\bar y\)
be their column/target means. For \(\alpha>0\), the ridge slopes are
\[
w_U=(X^\top X+\alpha I)^{-1}X^\top y_c,\qquad
w_V=(Z^\top Z+\alpha I)^{-1}Z^\top y_c,
\]
with unregularized intercepts \(b_U=\bar y-\bar u^\top w_U\) and
\(b_V=\bar y-\bar v^\top w_V\).

Assume
\[
\|X\|_2,\|Z\|_2\le M,\quad
\|U-V\|_2\le\delta,\quad
\|\bar u\|_2,\|\bar v\|_2\le M_\mu.
\]
Then
\[
\boxed{\|w_U-w_V\|_2\le C_w\delta,\qquad
C_w=\frac{\|y_c\|_2}{\alpha}\left(1+\frac{2M^2}{\alpha}\right).}
\]
Also,
\[
\boxed{|b_U-b_V|\le
\left(M_\mu C_w+\frac{M\|y_c\|_2}{\alpha\sqrt n}\right)\delta.}
\]

**Proof.** Put \(A_X=X^\top X+\alpha I\) and
\(A_Z=Z^\top Z+\alpha I\). Both inverse operator norms are at most
\(1/\alpha\). Subtract the normal equations and use
\[
\|X^\top y_c-Z^\top y_c\|\le\delta\|y_c\|,
\quad
\|A_X-A_Z\|\le(\|X\|+\|Z\|)\|X-Z\|\le2M\delta,
\]
plus \(\|w_V\|\le M\|y_c\|/\alpha\). This gives the slope bound.
Since \(\|\bar u-\bar v\|\le\delta/\sqrt n\), subtracting the intercept
formulas gives the second inequality. \(\square\)

For a common query target \(y_q\), query feature rows \(u_q,v_q\) satisfying
\(\|u_q\|\le M_q\), \(\|u_q-v_q\|\le\delta_q\), and
\(|y_q|\le Y\), define
\[
D_p=(M_q+M_\mu)C_w\delta+
\left(\delta_q+\frac{\delta}{\sqrt n}\right)
\frac{M\|y_c\|}{\alpha},\quad
P=|\bar y|+(M_q+M_\mu)\frac{M\|y_c\|}{\alpha}.
\]
Then the two predictions differ by at most \(D_p\), both predictions have
absolute value at most \(P\), and their squared query losses differ by at
most
\[
\boxed{2(P+Y)D_p.}
\]
If the support-feature and query-feature maps obey
\(\delta\le L_Sd_G\) and \(\delta_q\le L_Qd_G\), this is an explicit
few-shot query-risk stability bound proportional to \(d_G\).

This result is useful only when the feature-alignment and operator-norm
conditions are verified for the chosen representation. It covers the
implemented ridge adapter with shared support labels and query targets; it
does not establish these conditions for the current neural/GINE pipeline.

## 3. Theorem II — FLIS coalition selection regret

Let \(\mathcal A\subseteq2^N\) be a finite, predeclared admissible coalition family. Let \(F(S)\) be the population future-task query-risk improvement of coalition \(S\) over a fixed no-intervention arm, using the same support/query protocol. Suppose an estimate obeys the simultaneous event
\[
\sup_{S\in\mathcal A}|\widehat F(S)-F(S)|\le\varepsilon.
\]
For \(\widehat S\in\arg\max_{S\in\mathcal A}\widehat F(S)\) and \(S^*\in\arg\max_{S\in\mathcal A}F(S)\),
\[
\boxed{F(S^*)-F(\widehat S)\le2\varepsilon.}
\]

**Proof.** \(F(S^*)\le\widehat F(S^*)+\varepsilon
\le\widehat F(\widehat S)+\varepsilon
\le F(\widehat S)+2\varepsilon\). \(\square\)

If each coalition estimate is an average of \(m\) independent task-level observations with range width at most \(B\), a union-Hoeffding event is obtained with
\[
\varepsilon=B\sqrt{\frac{\log(2|\mathcal A|/\delta)}{2m}}
\]
and probability at least \(1-\delta\). The independent unit must be the independent task or cluster, not automatically each row. Repeated adaptive selection requires sample splitting, a uniform complexity argument, or a valid correction for reuse.

**Current benchmark applicability check.** The existing synthetic structural-transfer benchmark averages squared query losses over generated episodes, but its Gaussian inputs/noise and squared loss are not bounded. Therefore the displayed Hoeffding radius cannot be applied to those raw benchmark outcomes as written. A confirmatory FLIS estimator must either predeclare and justify loss clipping (and report the clipping estimand), or use a concentration method whose tail assumptions are independently justified. Episodes/tasks—not individual query rows—are the independent units for task-transfer claims. The discovery/validation split is useful, but it does not by itself provide a bounded-loss confidence guarantee.

**Individual-score caveat.** Selecting a coalition by summing individual scores is justified only with an approximation condition. If
\[
F(S)=c+\sum_{i\in S}\phi_i+r(S),\qquad
\sup_{S\in\mathcal A}|r(S)|\le\rho,
\]
then maximizing the additive score has regret at most \(2\rho\). If each estimated \(\phi_i\) has error at most \(\epsilon_\phi\) and coalitions have size at most \(k\), the additional regret is at most \(2k\epsilon_\phi\). Without a small residual, pairwise or singleton ranking can miss higher-order synergy or antagonism.

Möbius dividends and Shapley allocations must not be conflated. The Shapley value is
\[
\phi_i=\sum_{T\subseteq N:i\in T}\frac{\Delta(T)}{|T|},
\]
and satisfies \(\sum_i\phi_i=v(N)-v(\varnothing)\). This efficiency identity is not itself a coalition-optimality or causal guarantee.

## 4. Theorem III — interaction-feature improvement under a specified model

Let \(X_1,\ldots,X_d\) be independent Rademacher variables and
\(\chi_S(X)=\prod_{i\in S}X_i\). These product features are orthonormal in \(L^2(P_X)\). Suppose
\[
f^*(X)=\sum_{S\subseteq[d]}\theta_S\chi_S(X),\quad
Y=f^*(X)+\epsilon,\quad E[\epsilon\mid X]=0,\quad |Y|\le M.
\]
Use squared risk \(R(g)=E[(Y-g(X))^2]\), and restrict candidate predictors to be bounded by \(M\). Orthogonality yields
\[
R(g_a)-E[\epsilon^2]=\sum_S(\theta_S-a_S)^2.
\]

Fix a degree limit \(r\). The baseline class contains only degree-\(\le r\) product polynomials, so every baseline predictor has excess risk at least
\[
A_B=\sum_{|S|>r}\theta_S^2.
\]
Let \(A\) be an interaction set selected independently of the final fitting sample, and let \(\mathcal H_R(A)\) be a finite, bounded coefficient-grid class of size \(N_A\). Define its exact approximation error
\[
A_R(A)=\min_{a\in\mathcal H_R(A)}
\sum_S(\theta_S-a_S)^2.
\]
With \(m\) i.i.d. support observations, an empirical risk minimizer \(\widehat g_R\) obeys, with probability at least \(1-\delta\),
\[
R(\widehat g_R)-E[\epsilon^2]
\le A_R(A)+8M^2\sqrt{\frac{\log(2N_A/\delta)}{2m}}.
\]
If optimization error is at most \(\epsilon_{\rm opt}\) in empirical risk, add \(\epsilon_{\rm opt}\) to the right-hand side.

**Proof.** Squared loss lies in \([0,4M^2]\). Hoeffding plus a union bound over \(N_A\) predictors gives uniform deviation at most \(4M^2\sqrt{\log(2N_A/\delta)/(2m)}\). Approximate ERM contributes twice this deviation plus \(\epsilon_{\rm opt}\). The orthonormal expansion gives the exact approximation error. \(\square\)

Therefore, if
\[
\boxed{
A_B>A_R(A)+8M^2\sqrt{\frac{\log(2N_A/\delta)}{2m}}+\epsilon_{\rm opt},
}
\]
the RID interaction class has lower population risk than every predictor in this specified degree-\(r\) baseline class, with probability at least \(1-\delta\).

If FLIS selects \(A\) from a finite family \(\mathcal C\) using an independent discovery sample, and its estimates of \(F(A)=A_B-A_R(A)\) have simultaneous error at most \(\eta\), then its selected set has approximation regret at most \(2\eta\). The final bound becomes
\[
R(\widehat g_R)-E[\epsilon^2]
\le A_R(A^*)+2\eta+
8M^2\sqrt{\frac{\log(2N_{\rm joint}/\delta_{\rm stat})}{2m}}
+\epsilon_{\rm opt},
\]
where \(N_{\rm joint}\) counts the full allowed selected-set/coefficient predictor family if selection and fitting reuse data. If discovery and fitting are separated, the fitting class cardinality can be conditional on the frozen selected set. Combine FLIS and fitting failure probabilities by a union bound.

This theorem compares against a deliberately degree-limited baseline. It does not lower-bound unrestricted neural networks, transformers, or GNNs, which may represent the same interactions.

## 5. Theorem IV — derivative approximation to higher-order FLIS

For nonempty \(T\subseteq N\), let \(r=|T|\), and define the Boolean-corner dividend of a \(C^{r+1}\) extension \(f\):
\[
\Delta_T f=\sum_{S\subseteq T}(-1)^{r-|S|}f(1_S).
\]
Repeated use of the one-dimensional fundamental theorem of calculus gives the exact integral identity
\[
\Delta_T f=
\int_{[0,1]^r}D_Tf\!\left(\sum_{i\in T}t_ie_i\right)\,dt,
\quad
D_T=\prod_{i\in T}\partial_i.
\]
Suppose on the entire unit \(T\)-face,
\[
|\partial_kD_Tf(x)|\le M_{T,k}
\quad\text{for every }k\in T.
\]
Then
\[
\boxed{
|\Delta_Tf-D_Tf(0)|
\le\frac12\sum_{k\in T}M_{T,k}.
}
\]

**Proof.** By the multivariate mean-value bound along the axis-aligned path,
\[
|D_Tf(x(t))-D_Tf(0)|
\le\sum_{k\in T}M_{T,k}t_k.
\]
Integrating over the unit cube and using \(\int_0^1t_kdt_k=1/2\) proves the result. \(\square\)

For activation magnitudes \(a_i\), define the rectangular finite difference
\[
\Delta_T(a)=\sum_{S\subseteq T}(-1)^{r-|S|}
f\!\left(\sum_{i\in S}a_ie_i\right).
\]
If the derivative bounds hold on the full rectangle between \(0\) and each \(a_i\), then
\[
\boxed{
\left|\Delta_T(a)-\left(\prod_{i\in T}a_i\right)D_Tf(0)\right|
\le
\frac12\left|\prod_{i\in T}a_i\right|
\sum_{k\in T}|a_k|M_{T,k}.
}
\]

For pairwise FLIS, \(T=\{i,j\}\), so the leading approximation is the off-diagonal Hessian entry \(H_{ij}(0)\), and the unit-square error is at most \((M_{ij,i}+M_{ij,j})/2\). Diagonal Hessian entries are single-coordinate curvature, not pairwise interactions.

**Important qualification.** The bound is useful only if the derivative bounds are certified or otherwise justified over the entire face/rectangle. A Hessian evaluated at one point, finite-difference agreement on sampled points, or a numerical autodiff result alone is not a certified remainder bound. For neural networks with nonsmooth activations, use a smooth model, an almost-everywhere/generalized derivative theorem with suitable regularity, or exact coalition evaluation; do not silently assume \(C^{r+1}\).

## 6. Counterexamples: why the assumptions are necessary

1. **Same graph, different task.** \(G_c=G_d\) gives \(d_G=0\), but if label functions differ (for example \(Y_c=X\), \(Y_d=1-X\)), query risks need not agree. Shared task semantics are essential.
2. **Noncontractive updates.** For \(L(\theta)=\lambda\theta^2/2\), gradient descent gives \(\theta_{t+1}=(1-\eta\lambda)\theta_t\). If \(\eta\lambda>2\), differences expand; the \(q<1\) theorem does not apply.
3. **Pure higher-order interaction.** \(f(x_1,x_2,x_3)=x_1x_2x_3\) has zero singleton and pair dividends but a third-order dividend equal to one. Pair-only FLIS misses it.
4. **Development/future mismatch.** A score can be estimated exactly on discovery tasks yet reverse on future tasks. Exact attribution does not imply transfer; the target objective must be future-task query utility or have a separately bounded proxy mismatch.
5. **Uncontrolled Hessian remainder.** \(f(x,y)=xy+Cx^2y\) has \(f_{xy}(0,0)=1\) but Boolean interaction \(1+C\). Without a derivative bound, the approximation error is unbounded as \(C\) varies.
6. **Unaligned parameters.** Euclidean parameter closeness is meaningless when parameter coordinates are not aligned or function maps are arbitrarily sensitive.

## 7. What is established and what remains empirical

The recurrence, Möbius inversion, Shapley efficiency, finite-family \(2\epsilon\) regret, Hoeffding finite-class bound, and derivative integral remainder are mathematical consequences of their stated assumptions. They are not, by themselves, novel mathematical discoveries.

A claim about the actual RID implementation still requires model-specific evidence for: parameter alignment; an invariant region; contraction or an alternative stability condition; graph-distance-to-update perturbation; query-risk regularity; certified derivative bounds (if Hessian FLIS is used); valid task/cluster sampling; optimizer error; and a leakage-free FLIS selection protocol.

| Implemented component | What is established here | What is not established |
|---|---|---|
| `RidgeFewShotRegressor` | Closed-form perturbation bound under aligned support/query feature and norm assumptions; numerical check against the implementation | That any particular RID graph encoder supplies the required Lipschitz constants |
| NumPy `RIDModel` (ReLU MLP) | The abstract finite-step theorem applies if its hypotheses are proved | Global contractivity, invariant-region bounds, or certified higher derivatives across ReLU region changes |
| GNN / GINE experiment adapters | No new global guarantee is asserted | Graph-distance-to-gradient bounds, stochastic-training stability, and derivative certificates |
| Exact `compute_flis` / state-intervention FLIS | Exact finite coalition Möbius decomposition for supplied coalition values | Statistical estimation, causal interpretation, or future-task transfer from the exact transform alone |

**No theorem in this document establishes universal RID superiority, real-world efficacy, or that the current neural/GNN implementation meets the assumptions.** The abstract conditional results and the ridge-specific corollary are mathematically developed and numerically checked; neural/GNN instantiation, real-task FLIS concentration, and independent mathematical review remain open.
