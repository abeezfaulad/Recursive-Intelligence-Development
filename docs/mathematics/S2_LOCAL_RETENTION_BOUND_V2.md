# S2 v2 design note: a conditional local retention bound

**Status:** mathematical design note only. It does not change the frozen S2 v1 protocol or its **NOT PASSED** result, and it is not empirical evidence that the current RID update satisfies the assumptions.

## 1. Setup

Let \(L_j(\theta)\) be the loss on an already learned task \(j\), evaluated in a fixed parameterization. Let \(\theta\) be the current parameter vector and \(\delta\) a proposed update. Assume:

1. The segment \(\{\theta+t\delta:t\in[0,1]\}\) lies in a domain on which \(L_j\) has a \(\beta_j\)-Lipschitz gradient.
2. An estimate \(\widehat g_j\) of \(g_j=\nabla L_j(\theta)\) satisfies the deterministic certificate \(\|g_j-\widehat g_j\|_2\le\eta_j\).

The first assumption is a uniform smoothness condition along the whole update segment, not merely a Hessian value measured at \(\theta\). The second is a certified gradient-error bound; an empirical replay gradient alone does not provide it.

## 2. Theorem

**Theorem (one-step old-task loss-increase bound).** Under the assumptions above,

\[
L_j(\theta+\delta)-L_j(\theta)
\le
\widehat g_j^\top\delta
+\eta_j\|\delta\|_2
+\frac{\beta_j}{2}\|\delta\|_2^2.
\]

**Proof.** By the descent lemma for a \(\beta_j\)-smooth function,

\[
L_j(\theta+\delta)-L_j(\theta)
\le g_j^\top\delta+\frac{\beta_j}{2}\|\delta\|_2^2.
\]

Write \(g_j=\widehat g_j+e_j\), where \(\|e_j\|_2\le\eta_j\). Cauchy–Schwarz gives \(e_j^\top\delta\le\eta_j\|\delta\|_2\). Substitution proves the result. \(\square\)

For a finite set of old tasks \(J\), if the proposed update satisfies

\[
\widehat g_j^\top\delta+\eta_j\|\delta\|_2+
\frac{\beta_j}{2}\|\delta\|_2^2\le\varepsilon_j
\quad\text{for every }j\in J,
\]

then each old-task loss increase is at most its declared budget \(\varepsilon_j\). The mean increase is at most \(|J|^{-1}\sum_j\varepsilon_j\), and the worst-task increase is at most \(\max_j\varepsilon_j\). For non-negative budgets, \(\delta=0\) is feasible.

Each constraint is a convex sublevel constraint when \(\beta_j,\eta_j\ge0\). Thus projecting a proposed update onto the intersection of these constraints is a convex feasibility/projection problem, provided the certificates and parameterization are valid.

## 3. What this does and does not establish

- It is a standard smoothness consequence, not a novel RID theorem.
- It bounds one update in a fixed parameterization. It does not automatically apply to a graph edit or structural change unless that change is mapped to a parameter update with a valid norm.
- A minibatch Hessian or observed gradient norm is not a uniform \(\beta_j\) or \(\eta_j\) certificate.
- It does not provide a population-risk guarantee from a finite replay buffer.
- It does not show the current RID update satisfies the constraints or improves the S2 v1 results.
- A future empirical study must use a fresh stream and untouched query data; it must not tune against the S2 v1 query outcomes.

The implementation in src/rid/benchmarks/retention_bounds.py only evaluates the algebraic upper-bound expression from caller-supplied certificates. Its tests verify the inequality on deterministic quadratic examples; they do not certify the assumptions for a neural model.

## 4. Required next steps before an S2 v2 experiment

1. Define the parameterization and update norm for the actual RID structural update.
2. Establish valid task-wise smoothness upper bounds over each complete update segment, or replace the parameter-space theorem with a separately proved output-space bound.
3. Establish valid gradient-estimation error bounds for retained old-task data.
4. Freeze a new update-admission rule, task stream, data split, and practical harm margins before any new query access.
5. Compare against matched replay and conventional constrained-update baselines under equal memory and compute budgets.

Until those conditions are met, this note is a conditional design result, not an S2 pass.
