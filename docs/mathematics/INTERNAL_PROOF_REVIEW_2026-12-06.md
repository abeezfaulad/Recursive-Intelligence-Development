# RID M1–M6 internal adversarial proof review

**Review date:** 2026-12-06  
**Reviewed baseline:** \`main\` at \`d3012cc57d6e3f6c799979ba401e2051ccb31d58b5bf41c1b934acf13841a7e2\`  
**Review type:** internal AI-assisted mathematical and implementation audit  
**Independence:** this is not an external mathematician's review, a signed peer review, or a novelty certification.

## Executive verdict

The central deterministic proofs in M2, M4, M5, and M6 are algebraically correct under their stated assumptions. They are mostly applications of standard Möbius inversion, multivariate Taylor's theorem, operator-norm inequalities, strong convexity, contraction mappings, telescoping sums, and conditional interval logic. They do not establish a new mathematical primitive or show that RID improves future-task learning.

The review found two material weaknesses in the surrounding claims and implementation:

1. **Retention-ledger semantics were ambiguous and partly stated incorrectly.** A sum telescopes only when each entry bounds the consecutive risk increment from the active parent state to the proposed child state, evaluated on one fixed old-task distribution and metric protocol. Comparing every version only with the original model and summing those cumulative differences is not valid. The code's reference ID is metadata and cannot enforce the measurement protocol. The implementation docstring and research documentation have been corrected.
2. **The validated commit path did not apply the configured familywise adjustment to the two validation bounds.** It used the unadjusted \`confidence_z\` for both the future-gain lower bound and retention-damage upper bound. It now uses the two-claim Bonferroni critical value for the single validation candidate, and a regression test covers a borderline candidate that previously could pass.

A third issue remains unresolved by code changes: the evaluator uses normal critical values with an estimated sample standard deviation. Those are approximate/asymptotic intervals, not exact finite-sample intervals. A fourth remains: error probability is not allocated across repeated adaptive rounds.

## 1. Proof-by-proof findings

### M1 — Definitions and estimands

**Finding: mathematically coherent definitions; scope tightened.**

The typed relational structure, state, intervention, task episode, future risk, retention risk, gain, damage, and cost definitions are suitable as an abstract vocabulary. They are not themselves a theorem or a novelty claim.

**Clarification applied:** finite-valued expected risks require the loss to be measurable and integrable under the declared task and episode distributions. This is now stated explicitly. Application-specific schema, task distributions, learner semantics, and sampling designs remain caller-supplied.

### M2 — Exact finite-set FLIS

**Finding: proof passes.**

For
\[
\Delta(B)=\sum_{C\subseteq B}(-1)^{|B|-|C|}V(C),
\]
substitution into \(\sum_{B\subseteq A}\Delta(B)\) gives
\[
\sum_{C\subseteq A}V(C)
\sum_{B:C\subseteq B\subseteq A}(-1)^{|B|-|C|}.
\]
The inner sum is \((1-1)^{|A\setminus C|}\), hence zero unless \(C=A\), when it is one. Thus the reconstruction identity follows. This is standard Boolean-lattice Möbius inversion.

**Finding: second-order Taylor remainder proof passes conditionally.** The continuous relaxation must also satisfy the corner-matching condition \(L(1_C)=L(C)\) for every coalition. Without this modelling condition, the derivatives and Taylor remainder bound describe a different function and do not approximate the exact finite coalition table. This condition is now explicit in the mathematical specification. Moreover, the finite corner table does not uniquely determine a smooth extension, so the relaxation itself must be declared; different valid extensions can yield different baseline gradients/Hessians and therefore different approximate interactions.

For each coalition corner \(x_C\), apply one-dimensional Taylor's theorem to \(t\mapsto L(tx_C)\). If \(L\) is \(C^3\) on a neighbourhood of the cube and
\[
\sup_{x\in[0,1]^n}\|D^3L(x)\|_{\mathrm{op}}\le M_3,
\]
where
\[
\|D^3L(x)\|_{\mathrm{op}}
=\sup_{\|u\|_2=\|v\|_2=\|w\|_2=1}
|D^3L(x)[u,v,w]|,
\]
then
\[
|L(x_C)-P_2(x_C)|\le \frac{M_3}{6}\|x_C\|_2^3
=\frac{M_3}{6}|C|^{3/2}.
\]
The empty-coalition remainder is zero. Summing absolute remainders over the Möbius coefficients yields
\[
|\Delta(B)-\widehat\Delta_2(B)|
\le \frac{M_3}{6}\sum_{m=1}^{|B|}{|B|\choose m}m^{3/2}.
\]
The multiplicities and constant \(1/6\) are correct.

**Limit:** the formula is rigorous only if the uniform \(M_3\) bound is actually valid on the full cube. The package does not certify it. Derivative-estimation error, numerical error, and sampling error are not included in this truncation bound.

**Clarification applied:** the trilinear operator norm and differentiability neighbourhood are now explicit. The order-variance definition now fixes the same initial state, intervention parameters, and evaluation protocol across all permutations and defines \(L_\pi\) as the final loss after applying the interventions in order \(\pi\).

### M3 — Candidate gate and statistical validity

**Finding: deterministic gate proposition passes conditionally.**

If \(G\ge G^-\), \(R\le R^+\), and the gate requires
\[
G^->0,\qquad R^+\le b,\qquad G^- - \rho R^+ - c>0,
\]
then \(G>0\), \(R\le b\), and
\[
G-\rho R-c\ge G^- - \rho R^+ - c>0.
\]
No independence assumption is needed for this algebraic implication once simultaneous interval coverage is granted.

**Material statistical limitation:** the implementation computes \(\bar X\pm z s_X/\sqrt n\), using a normal critical value with an estimated standard deviation. This is not an exact finite-sample interval just because observations are normal. Under i.i.d. Gaussian observations with unknown variance, the exact marginal interval uses a Student-\(t\) critical value with \(n-1\) degrees of freedom. For non-Gaussian observations, a finite-sample guarantee requires additional distributional assumptions and a suitable concentration or robust-inference method.

**Multiplicity finding:** discovery evaluation applies a Bonferroni adjustment across the finite candidate batch and its two one-sided claims. For discovery-stage batchwise coverage, the candidate batch must be fixed independently of discovery observations and the marginal bounds must be valid. In the validated path, selection on discovery data is protected only because the selected candidate is then tested on fresh independent validation data; the API cannot enforce that separation. The validated path previously omitted the corresponding two-claim adjustment for its single selected candidate. **Fix applied:** validation now uses
\[
z_{\mathrm{val}}=\max\left(z_{\mathrm{configured}},
\Phi^{-1}(1-\alpha_{\mathrm{FW}}/2)\right).
\]
A regression test demonstrates that a borderline candidate which passes with the old unadjusted \(z=1.645\) abstains under the two-claim \(z=1.96\) setting at familywise \(\alpha=0.05\).

**Still open:** the normal approximation remains approximate. The adjustment is per call, not across repeated adaptive rounds. A reused validation set can be overfit across rounds. A multi-round guarantee requires fresh untouched validation data per round under a predeclared protocol, a finite-horizon alpha-spending plan, or a valid time-uniform confidence sequence. The current API does not enforce these requirements.

### M4 — Few-shot ridge stability

**Finding: all displayed deterministic inequalities pass under the stated assumptions.**

1. **Gradient perturbation.** The identity
   \[
   Z_c^\top Z_c-Z_d^\top Z_d
   =Z_c^\top(Z_c-Z_d)+(Z_c-Z_d)^\top Z_d
   \]
   gives operator norm at most \(2B\delta_Z\). The label term is at most \(\delta_ZY\). For \(\|w\|\le W\), this yields
   \[
   \|\nabla F_c(w)-\nabla F_d(w)\|
   \le \delta_Z(2BW+Y)/s.
   \]
2. **Finite-step recurrence.** Add and subtract \(\nabla F_d(w_k^c)\). The \(L_*\)-Lipschitz gradient and gradient perturbation bound give
   \[
   d_{k+1}\le(1+\alpha L_*)d_k+\alpha\varepsilon_g.
   \]
   Solving the recurrence gives the stated geometric expression, including the \(d_0\ne0\) version.
3. **Contractive refinement.** Both Hessians have eigenvalues in \([\lambda,L_*]\). For \(0<\alpha<2/L_*\), the discrete gradient map has contraction factor
   \[
   q=\max(|1-\alpha\lambda|,|1-\alpha L_*|)<1.
   \]
   Adding the same gradient-perturbation term gives the stated geometric perturbation bound.
4. **Ridge minimiser stability.** Strong monotonicity of \(\nabla F_c\), together with \(\nabla F_c(w_c^*)=0\), \(\nabla F_d(w_d^*)=0\), and the perturbation bound at \(w_d^*\), gives \(\|w_c^*-w_d^*\|\le\varepsilon_g/\lambda\), provided the stated radius bound includes \(w_d^*\).
5. **Finite-query MSE bridge.** Add and subtract \(Q_cw_d\) to bound prediction difference. Then use
   \[
   |\|r_c\|^2-\|r_d\|^2|
   \le(\|r_c\|+\|r_d\|)\|r_c-r_d\|.
   \]
   The displayed finite-query result follows.

**Scope limitation:** these are ridge-linear-readout results for a fixed task/support set. They do not establish deep-GNN stability, population generalization, or that graph distance automatically implies a small feature-matrix mismatch. The query-side feature mismatch and residual norms must be measured or bounded separately.

### M5 — Retention and convergence

**Finding: telescoping identity and finite-state termination proposition pass.**

For \(r_t=J_O(S_t)-J_O(S_{t-1})\),
\[
\sum_{t=1}^T r_t=J_O(S_T)-J_O(S_0).
\]
If \(r_t\le b_t\), summing yields the cumulative upper bound. A finite-state transition system with a strictly increasing scalar potential cannot revisit a state, so it has at most \(|\mathcal K|-1\) transitions.

**Material documentation correction applied:** the fixed reference is the old-task evaluation distribution/dataset and metric protocol. Each ledger entry must bound the *consecutive model-state increment* \(J_O(S_t)-J_O(S_{t-1})\), measured on comparable episodes from that fixed evaluation reference. The fixed reference is not the original model snapshot. If every update is measured only against \(S_0\), those are cumulative differences and must not be summed. The code receives scalar bounds and an identifier; it cannot verify the evaluator's baseline, pairing, data identity, or coverage.

**Still open:** the package does not establish a true monotone potential, convergence of repeated evolution, or time-uniform validity of the sequential damage bounds. Rollback restores stored software state, not external side effects.

### M6 — Unified conditional commit theorem

**Finding: conditional implication passes.**

Given simultaneous valid bounds, structural admissibility, the required review/protocol conditions, and an atomic commit gate that only commits passing candidates, the same inequalities as M3 imply positive true gain, retention damage at most the stated per-round budget, and positive net utility.

**Scope clarification applied:** this is a per-round conditional implication. Across repeated adaptive rounds, its statistical premise must hold jointly over the whole sequence. The current API does not enforce independent fresh validation data or sequential error control.

## 2. Counterexample and stress-test checklist

| Claim | Stress case | Expected conclusion |
|---|---|---|
| FLIS Taylor certificate | Supply an arbitrary guessed \(M_3\) | Formula can be recomputed; certificate is not valid unless \(M_3\) is proved |
| Ridge stability | Let query feature norm grow without bound | Parameter closeness alone does not imply useful query-loss closeness |
| Ridge contraction | Choose \(\alpha\ge 2/L_*\) | Strict contraction is no longer guaranteed |
| Ridge strong convexity | Set \(\lambda=0\) with rank-deficient \(Z\) | Unique minimiser/contraction may fail |
| Retention sum | Compare \(S_1,S_2\) each only against \(S_0\), then add both differences | Sum does not telescope |
| Sequential validation | Reuse the same holdout adaptively over many rounds | Per-call coverage does not imply whole-run coverage |
| Query leakage | Let query labels influence proposal generation or tuning | M4 finite-query inequality may remain algebraically true, but confirmatory interpretation is invalid |

## 3. Changes made during this review

- Clarified the retention ledger's fixed evaluation-reference versus consecutive-model-increment semantics in the retention module docstring and user documentation.
- Added finite-integrability assumptions for the M1 risk definitions.
- Made the FLIS third-derivative operator norm explicit and clarified the order-variance experiment.
- Added an explicit statistical-coverage audit of the normal approximation and sequential multiplicity limitation.
- Corrected the validation path to apply the two-bound Bonferroni critical value before a commit.
- Added a regression test for the validation critical-value bug.
- Clarified that M6 is per-round and conditional.

## 4. Remaining actions before any external proof claim

1. Replace or supplement normal-approximation intervals with a method justified by the actual episode sampling design. If using exact Student-\(t\), state and defend i.i.d. Gaussian assumptions; otherwise use an appropriate bounded/sub-Gaussian/robust method.
2. Predeclare sequential error control across all adaptive commit rounds, or use fresh untouched validation data per round with an explicit finite-horizon budget.
3. Make the evaluator interface and experiment schema record the active parent version, fixed old-task dataset/protocol hash, paired episode IDs/seeds, and the exact risk-difference estimand. Reject missing or inconsistent provenance.
4. Obtain a mathematically defensible uniform \(M_3\) certificate for a concrete model class, or label the approximation intervals as uncertified estimates.
5. Have an independent mathematician review the exact commit and sign a written assessment. This AI-assisted audit is not a substitute.
6. Conduct a systematic literature review and confirmatory real-data experiments before making originality or performance claims.

## 5. Review disposition

- **M2 exact FLIS proof:** pass, standard identity.
- **M2 Taylor bound:** pass, conditional on certified uniform \(M_3\).
- **M3 gate algebra:** pass, conditional on simultaneous valid bounds.
- **M3 statistical implementation:** not certified; validation multiplicity bug fixed, finite-sample and sequential validity remain open.
- **M4 ridge stability proofs:** pass under stated boundedness and common-support assumptions.
- **M5 telescoping/finite-state propositions:** pass; retention measurement semantics corrected in documentation.
- **M6 unified theorem:** pass as a conditional per-round implication.
- **Independent external proof review:** pending.
- **Novelty certification:** pending.
- **RID future-task performance claim:** unproven.

**Bottom line:** no algebraic counterexample was found in the central deterministic proofs during this internal review. The most important discovered implementation defect was the missing joint validation critical-value adjustment; it has been fixed and regression-tested. The statistical assumptions, retention measurement protocol, third-derivative certificate, external review, and empirical claims remain open.
