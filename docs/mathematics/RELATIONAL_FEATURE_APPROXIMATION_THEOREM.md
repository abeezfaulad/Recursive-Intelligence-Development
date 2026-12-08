# RID relational feature approximation: a conditional low-rank theorem

**Status:** proved conditional approximation result; not a theorem of empirical superiority.  
**Scope:** the quadratic feature slice induced by a learned relation dictionary. It does not cover the full nonlinear GINE encoder, its training dynamics, or the current five-arm experiment without additional assumptions.

## 1. Setup

Let \(h\in\mathbb R^d\) be a pooled representation and suppose \(\|h\|_2\le R\). Consider a task-specific target of the form

\[
f_\tau(h)=\beta_\tau^\top h+h^\top M_\tau h+c_\tau,
\]

where \(M_\tau=M_\tau^\top\in\mathbb R^{d\times d}\). This is a quadratic target model; it is an assumption on the target family, not a universal model of tasks.

Let \(A\in\mathbb R^{d\times K}\) be a shared relation dictionary. The relation coordinates are \(r=A^\top h\). A second-order relation predictor is

\[
\widehat f_\tau(h)=\beta_\tau^\top h+
(A^\top h)^\top B_\tau(A^\top h)+c_\tau,
\]

where \(B_\tau=B_\tau^\top\in\mathbb R^{K\times K}\). Equivalently, the approximating quadratic matrix is \(A B_\tau A^\top\).

The exact error matrix is

\[
E_\tau=M_\tau-A B_\tau A^\top.
\]

## 2. Theorem: uniform approximation error

**Theorem 1 (bounded-input relational approximation).** For every task \(\tau\), every \(h\) with \(\|h\|_2\le R\), and every symmetric \(B_\tau\),

\[
\boxed{
|f_\tau(h)-\widehat f_\tau(h)|
\le R^2\|M_\tau-A B_\tau A^\top\|_{\mathrm{op}}.
}
\]

Consequently,

\[
\sup_{\|h\|_2\le R}|f_\tau(h)-\widehat f_\tau(h)|
\le R^2\inf_{B=B^\top}
\|M_\tau-A B A^\top\|_{\mathrm{op}}.
\]

**Proof.** The affine and constant terms cancel. By the definition of the operator norm and Cauchy–Schwarz,

\[
\begin{aligned}
|f_\tau(h)-\widehat f_\tau(h)|
&=|h^\top(M_\tau-A B_\tau A^\top)h|\\
&\le \|h\|_2\,\|(M_\tau-A B_\tau A^\top)h\|_2\\
&\le \|h\|_2^2\|M_\tau-A B_\tau A^\top\|_{\mathrm{op}}\\
&\le R^2\|M_\tau-A B_\tau A^\top\|_{\mathrm{op}}.
\end{aligned}
\]
Taking the supremum and then the infimum gives the second statement. \(\square\)

The result is deterministic. It contains no statistical or optimization claim.

## 3. Corollary: spectral truncation

Suppose the dictionary \(A\) has orthonormal columns spanning the top-\(K\) eigenspace of \(M_\tau\), with eigenvalues ordered by decreasing absolute value:

\[
|\lambda_1|\ge\cdots\ge|\lambda_d|.
\]

Set \(B_\tau=A^\top M_\tau A\). Then

\[
\|M_\tau-A B_\tau A^\top\|_{\mathrm{op}}
=|\lambda_{K+1}|,
\]

and hence

\[
\boxed{
\sup_{\|h\|_2\le R}|f_\tau(h)-\widehat f_\tau(h)|
\le R^2|\lambda_{K+1}|.
}
\]

This follows from the spectral theorem: the residual is the omitted spectral tail, whose operator norm is its largest absolute eigenvalue. This is a task-adaptive oracle statement because the top eigenspace depends on \(M_\tau\). A shared dictionary across tasks requires a separate joint approximation argument.

## 4. Shared dictionary across tasks

For a fixed shared dictionary \(A\), define its worst-task residual over a declared task family \(\mathcal T_0\):

\[
\varepsilon_K(A)=
\sup_{\tau\in\mathcal T_0}
\inf_{B=B^\top}
\|M_\tau-A B A^\top\|_{\mathrm{op}}.
\]

Theorem 1 gives the uniform family bound

\[
\sup_{\tau\in\mathcal T_0}
\sup_{\|h\|_2\le R}
|f_\tau(h)-\widehat f_\tau(h)|
\le R^2\varepsilon_K(A).
\]

Thus a useful shared relation dictionary exists only if the task family has a common low-dimensional interaction subspace (or an acceptably small approximation residual). Similarity of graph structures alone does not imply that such a common subspace exists.

## 5. Restriction to off-diagonal relation products

Some implementations include only \(r_k r_\ell\) for \(k<\ell\), not \(r_k^2\). This corresponds to restricting \(B_\tau\) to have zero diagonal. Define

\[
\varepsilon_K^{\mathrm{off}}(A)=
\sup_{\tau\in\mathcal T_0}
\inf_{\substack{B=B^\top\\\operatorname{diag}(B)=0}}
\|M_\tau-A B A^\top\|_{\mathrm{op}}.
\]

The same proof yields the bound \(R^2\varepsilon_K^{\mathrm{off}}(A)\). The spectral-truncation corollary does **not** automatically apply under this zero-diagonal restriction; the constrained residual must be measured or separately bounded. This distinction matters for the current learned-relation implementation, which appends cross-channel products and does not append every relation-channel square.

## 6. From prediction approximation to bounded-loss approximation

Assume the prediction target and predictor lie in a domain on which a loss \(\ell(y,\cdot)\) is \(L_\ell\)-Lipschitz in its prediction argument, uniformly over admissible \(y\). Then Theorem 1 implies

\[
|\ell(y,f_\tau(h))-\ell(y,\widehat f_\tau(h))|
\le L_\ell R^2
\|M_\tau-A B_\tau A^\top\|_{\mathrm{op}}.
\]

For a finite query set, averaging preserves this upper bound. A population-risk statement requires the same bound to hold almost surely under the query distribution and requires the loss to be integrable. For unbounded losses such as unrestricted squared loss, a bounded prediction/residual domain or a separate loss-growth condition is needed.

## 7. What is required to connect this to few-shot transfer

The theorem above controls representation approximation error only. To obtain a few-shot adaptation guarantee, one additionally needs all of the following:

1. **Task-family assumption:** the future-task predictors are well approximated by a shared dictionary, with a stated bound on \(\varepsilon_K(A)\).
2. **Dictionary estimation:** if \(A\) is learned from data, bound its estimation error and account for the data used to choose it.
3. **Few-shot estimation:** bound the error in estimating task-specific \(\beta_\tau,B_\tau,c_\tau\) from the support sample. The complexity must cover every selectable relation dictionary if selection and fitting reuse the same data.
4. **Optimization:** bound optimization error for the actual adaptation procedure.
5. **Query protocol:** keep query labels out of dictionary fitting, adaptation, stopping, and model selection.
6. **Matched comparator:** compare against a declared conventional class under a fixed parameter and compute budget. The approximation upper bound does not prove that RID beats an unrestricted or even a specified baseline.

A finite candidate-class estimation bound may be combined with the approximation error, but only when the candidate family is fixed independently of the fitting sample (or its selection complexity is included). For example, if a finite predictor family \(\mathcal H\) has loss in \([0,B]\), then with probability at least \(1-\alpha\),

\[
R(\widehat h)
\le \inf_{h\in\mathcal H}R(h)
+2B\sqrt{\frac{\log(2|\mathcal H|/\alpha)}{2m}}
+\epsilon_{\mathrm{opt}}.
\]

This is the standard finite-class ERM inequality. It is not directly applicable to the complete trainable GINE family without a valid finite-class reduction or a suitable complexity/stability analysis.

## 8. Implementation correspondence and limitations

The learned relation GINE arm currently constructs trainable relation channels and their pairwise products after graph pooling. Its matched adapter control is parameter-count matched at the configured hidden width. The theorem above corresponds only to a quadratic function of a fixed pooled vector \(h\) with a fixed dictionary \(A\) and task-specific coefficient matrix \(B_\tau\).

The current implementation additionally has a learned nonlinear graph encoder, finite-sample training, regularization selection, and a support-fitted logistic head. Therefore:

- this theorem does not certify the full network's approximation error unless its learned encoder and head are shown to instantiate the stated form;
- it does not prove that the learned dictionary is stable across tasks;
- it does not prove a gradient/Hessian FLIS approximation bound;
- it does not prove improved held-out query loss;
- it does not establish novelty of low-rank quadratic approximation.

## 9. Falsifiable consequences

The theorem motivates measurable checks:

- estimate the task-wise best constrained residual \(\inf_B\|M_\tau-A B A^\top\|_{\mathrm{op}}\) on synthetic tasks with known \(M_\tau\);
- compare shared-dictionary residuals with task-specific oracle dictionaries as \(K\) varies;
- separately test the off-diagonal-only restriction;
- verify the observed uniform prediction error never exceeds the computed deterministic certificate on bounded synthetic inputs;
- test whether support-fitted coefficients recover future-task risk on held-out tasks;
- compare against parameter-matched dense quadratic, low-rank adapter, and kernel controls.

These tests validate this theorem's scope and the implementation. They do not replace the S1 confirmatory study.
