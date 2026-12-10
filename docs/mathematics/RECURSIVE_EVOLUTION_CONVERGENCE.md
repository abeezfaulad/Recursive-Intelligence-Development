# Recursive evolution convergence: deterministic and stochastic guarantees

**Status:** conditional mathematical results; pending independent review.  
**Scope:** convergence of repeated RID-style structural/evaluation/commit cycles.  
**Non-claim:** this document does not establish that the current RID controller implements a potential function, satisfies the drift assumptions, or converges on real tasks. The results use standard descent and stochastic-approximation principles; no novelty claim is made.

## 1. Why a convergence theorem needs a declared state and potential

A recursive development controller repeatedly proposes changes to a state, evaluates them, and either commits or abstains. A sequence of accepted commits alone does not imply convergence. In particular:

- a bounded scalar score can oscillate while the underlying state does not converge;
- a non-increasing score can have infinitely many arbitrarily small decreases;
- noisy validation can accept regressions unless its error is controlled;
- a finite-state argument does not apply to continuous parameters or unbounded model state.

Let $(\mathcal X,d)$ be a metric state space, $x_t\in\mathcal X$ the state after round $t$, and $V:\mathcal X\to[0,\infty)$ a declared potential. A potential is a mathematical certificate, not merely a logged metric. Its definition, units, evaluation distribution, and relation to the accepted update must be fixed before applying the results below.

## 2. Finite-state strict-potential termination

**Theorem 1 (finite-state termination).** Suppose:

1. the set of reachable states $\mathcal X_R$ is finite;
2. every accepted transition $x\to x'$ satisfies $V(x')\le V(x)-\epsilon$ for one fixed $\epsilon>0$;
3. rejected proposals leave the committed state unchanged.

Then the number of accepted transitions is at most
\[
N_{\rm commit}\le
\left\lfloor\frac{V(x_0)-V_{\min}}{\epsilon}\right\rfloor,
\qquad V_{\min}=\min_{x\in\mathcal X_R}V(x).
\]
In particular, the process terminates after finitely many accepted transitions.

**Proof.** After $n$ accepted transitions, induction gives $V(x_n)\le V(x_0)-n\epsilon$. Since $V(x_n)\ge V_{\min}$, we have $n\epsilon\le V(x_0)-V_{\min}$. The stated bound follows. Rejected rounds do not change $x_t$ and cannot invalidate the bound. $\square$

**Boundary:** finiteness of the reachable state set and a uniform positive decrease are both essential to this finite bound. A finite-state process with merely strict decreases has termination if $V$ is injective along transitions or if the finite set of potential values has a positive minimum gap; strict decrease over a finite set of values supplies such a gap. This theorem does not apply to arbitrary neural weights, continuous structural embeddings, or a controller whose potential is not explicitly defined.

## 3. Deterministic inexact descent

A useful continuous-state alternative is a sufficient-decrease condition with a summable error.

**Theorem 2 (summable-error descent).** Let $V_t=V(x_t)$ be bounded below by $V_{\inf}$. Suppose every accepted transition obeys
\[
V_{t+1}\le V_t-a_t+e_t,
\qquad a_t\ge0,\quad e_t\ge0,
\]
and
\[
\sum_{t=0}^{\infty}e_t<\infty.
\]
Then $V_t$ converges to a finite limit and
\[
\sum_{t=0}^{\infty}a_t<\infty.
\]
Consequently, $a_t\to0$. If additionally $a_t\ge c\,q_t^p$ for constants $c>0$, $p>0$, and non-negative update residuals $q_t$, then $q_t\to0$.

**Proof.** Define the corrected potential
\[
W_t=V_t+\sum_{k=t}^{\infty}e_k.
\]
The tail sum is finite and tends to zero. The assumed inequality gives
\[
W_{t+1}=V_{t+1}+\sum_{k=t+1}^{\infty}e_k
\le V_t-a_t+e_t+\sum_{k=t+1}^{\infty}e_k
=W_t-a_t.
\]
Thus $W_t$ is non-increasing and bounded below by $V_{\inf}$, so it converges. Summing $W_{t+1}\le W_t-a_t$ yields $\sum_t a_t\le W_0-V_{\inf}<\infty$. Hence $a_t\to0$, and the lower bound $a_t\ge c q_t^p$ implies $q_t\to0$. Since the error tail tends to zero, $V_t=W_t-\sum_{k=t}^{\infty}e_k$ also converges. $\square$

This result guarantees convergence of the potential and vanishing of the specified residual. It does **not** by itself guarantee convergence of $x_t$, uniqueness of a limit point, or global optimality.

## 4. Stochastic recursive evolution

For noisy evaluation, let $(\Omega,\mathcal F,(\mathcal F_t),\mathbb P)$ be a filtered probability space. The committed state and potential $V_t\ge0$ are adapted to $\mathcal F_t$. Let $a_t,b_t$ be non-negative, integrable, $\mathcal F_t$-measurable variables.

**Theorem 3 (Robbins–Siegmund drift condition).** If
\[
\mathbb E[V_{t+1}\mid\mathcal F_t]
\le (1+b_t)V_t-a_t+c_t
\]
almost surely, where $\sum_t b_t<\infty$ and $\sum_t c_t<\infty$ almost surely (with the standard integrability conditions for the process), then $V_t$ converges almost surely to a finite random variable and
\[
\sum_{t=0}^{\infty}a_t<\infty
\quad\text{almost surely}.
\]
If $a_t\ge \kappa q_t^p$ for fixed $\kappa,p>0$, then $q_t\to0$ almost surely.

**Proof status.** This is the Robbins–Siegmund almost-supermartingale convergence theorem applied with $X_t=V_t$, multiplicative error $b_t$, negative drift $a_t$, and additive error $c_t$. The stated conclusion is exactly its convergence and summability conclusion. The theorem is imported as a standard result; RID does not claim to have newly proved it. An implementation applying it must verify the filtration, measurability, integrability, and almost-sure summability premises.

### 4.1 A common bounded-noise sufficient-decrease condition

Suppose a controller proposes a direction $g_t$ and the conditional expected potential satisfies
\[
\mathbb E[V_{t+1}\mid\mathcal F_t]
\le V_t-\eta_t\|g_t\|^2+r_t,
\]
where $\eta_t\ge0$, $r_t\ge0$, and $\sum_t r_t<\infty$ almost surely. Taking $a_t=\eta_t\|g_t\|^2$, $b_t=0$, and $c_t=r_t$ gives
\[
V_t\text{ converges a.s.},\qquad
\sum_t\eta_t\|g_t\|^2<\infty\text{ a.s.}
\]
If $\inf_t\eta_t>0$, then $\|g_t\|\to0$ almost surely. If $\eta_t\to0$, the summability result alone does not imply $\|g_t\|\to0$; additional step-size and regularity assumptions are needed.

This is a drift condition on the **true conditional expected potential**, not a guarantee obtained merely by observing a noisy empirical score decrease.

## 5. What these results do and do not say about RID

The theorems provide three different guarantee levels:

| Setting | Valid conclusion | Not implied |
|---|---|---|
| Finite reachable state set + uniform strict decrease | Finite number of commits | Applicability to continuous model states |
| Bounded-below potential + summable deterministic errors | Potential convergence; summable descent residual | State convergence or global optimum |
| Almost-supermartingale conditional drift | Almost-sure potential convergence and drift summability | Correctness of the empirical estimator or future-task superiority |

For a RID deployment to claim one of these results, it must publish and test:

1. the exact state space and potential $V$ (including its evaluation distribution and version);
2. a proof that every accepted transition satisfies the relevant decrease/drift inequality;
3. a bound or summability argument for deterministic or stochastic evaluation error;
4. the assumptions on dependence, adaptivity, and fresh validation data;
5. the mapping from the descent residual to a meaningful controller residual;
6. failure/abstention behavior and whether all committed paths obey the same rule.

The current package's candidate gate, version store, and sequential-validation ledger do not by themselves supply such a potential or verify these drift premises. A finite number of tests, successful commits, or monotone values on a synthetic benchmark are not a convergence proof.

## 6. Falsifiable validation plan

A future implementation-level claim should be tested on predeclared synthetic systems with known potentials before real-task experiments:

- **Finite-state test:** enumerate every reachable state and transition; verify the minimum accepted potential gap and compare observed commit count with Theorem 1's bound.
- **Deterministic descent test:** inject controlled errors $e_t$ with known finite sum; verify potential convergence and residual summability. Include a non-summable-error negative control.
- **Stochastic drift test:** generate bounded martingale-difference noise under a known filtration; verify empirical drift and residual trends across independent seeds. Include biased-noise and dependent-sample negative controls.
- **Counterexample tests:** construct a bounded non-monotone potential, a monotone potential with non-convergent states, and a step-size sequence $\eta_t\to0$ with non-vanishing $q_t$ to ensure the software/reporting does not overstate conclusions.

Passing these tests would validate the implementation against the synthetic assumptions only. It would not establish the assumptions for real RID tasks.

## 7. References and review requirements

- Robbins, H. and Siegmund, D. (1971), *A convergence theorem for non negative almost supermartingales and some applications*, in **Optimizing Methods in Statistics**, Academic Press, pp. 233–257.
- Bertsekas, D. P. and Tsitsiklis, J. N. (1996), *Neuro-Dynamic Programming*, Athena Scientific — standard stochastic approximation and dynamic programming context.
- Independent mathematical review must check the precise integrability hypotheses of the selected Robbins–Siegmund formulation, the deterministic error accounting, and every implementation-to-assumption mapping.

**Review status:** pending independent review. **RID implementation status:** no convergence guarantee claimed.
