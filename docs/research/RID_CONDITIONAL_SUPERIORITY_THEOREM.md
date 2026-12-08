# Conditional RID superiority: a structural approximation theorem

**Status:** conditional theorem with a finite-class statistical bound and a synthetic separation example.  
**Claim boundary:** this proves superiority only when the stated representation-separation and learning assumptions hold. It does not show that current RID implementations satisfy them or that RID is universally superior.

## 1. Objective

Let \(P\) be a fixed task distribution, \(\ell\in[0,1]\) a loss, and
\[
R(h)=\mathbb E_{(X,Y)\sim P}[\ell(h(X),Y)].
\]
Let \(R^*=\inf_h R(h)\) be the Bayes risk over all measurable predictors. We compare a baseline hypothesis class \(\mathcal H_B\) with an RID hypothesis class \(\mathcal H_R\), using the same \(m\) i.i.d. support examples.

The question is not whether one class is larger. It is whether RID's structural inductive bias captures a dependency that the baseline class cannot represent, and whether the resulting approximation advantage is large enough to survive few-shot estimation error.

## 2. Assumptions

**S1 — Common task and protocol.** Both methods are evaluated on the same distribution \(P\), with the same support examples, loss, and information available at prediction time.

**S2 — Baseline approximation lower bound.** There is a \(\beta_B>0\) such that
\[
\inf_{h\in\mathcal H_B}R(h)\ge R^*+\beta_B.
\]
This is a task-specific representational limitation. It must be established for the actual baseline class, not assumed merely because the baseline has a different name.

**S3 — RID approximation upper bound.** There is a \(\beta_R\ge0\) such that
\[
\inf_{h\in\mathcal H_R}R(h)\le R^*+\beta_R.
\]
This requires RID's hypothesis class to express a sufficiently good predictor for the task.

**S4 — Finite RID class and ERM.** The class \(\mathcal H_R\) is finite, and RID returns an empirical risk minimizer
\[
\widehat h_R\in\arg\min_{h\in\mathcal H_R}
\widehat R_m(h),
\qquad
\widehat R_m(h)=\frac1m\sum_{i=1}^m\ell(h(X_i),Y_i).
\]
A finite discretization or a finite candidate set after support-independent construction satisfies this assumption. An adaptively support-generated class requires a separate complexity argument; it cannot simply be treated as fixed.

## 3. Theorem: conditional few-shot superiority

**Theorem 1.** Under S1–S4, with probability at least \(1-\delta\) over the \(m\) support examples,
\[
R(\widehat h_R)
\le R^*+\beta_R+
2\sqrt{\frac{\log(2|\mathcal H_R|/\delta)}{2m}}.
\]
Every baseline predictor \(h_B\in\mathcal H_B\) satisfies
\[
R(h_B)\ge R^*+\beta_B.
\]
Consequently, if
\[
\boxed{
\beta_B-\beta_R>
2\sqrt{\frac{\log(2|\mathcal H_R|/\delta)}{2m}},
}
\]
then, with probability at least \(1-\delta\),
\[
\boxed{R(\widehat h_R)<R(h_B)
\quad\text{for every }h_B\in\mathcal H_B.}
\]

### Proof

For any fixed \(h\in\mathcal H_R\), Hoeffding's inequality and \(\ell\in[0,1]\) give
\[
\Pr\bigl(|R(h)-\widehat R_m(h)|>\epsilon\bigr)
\le 2e^{-2m\epsilon^2}.
\]
A union bound over the finite class gives, with probability at least \(1-\delta\),
\[
\sup_{h\in\mathcal H_R}|R(h)-\widehat R_m(h)|
\le
\epsilon_m:=
\sqrt{\frac{\log(2|\mathcal H_R|/\delta)}{2m}}.
\]
On this event, let \(h_R^*\) minimize population risk over \(\mathcal H_R\). By empirical optimality,
\[
\begin{aligned}
R(\widehat h_R)
&\le \widehat R_m(\widehat h_R)+\epsilon_m\\
&\le \widehat R_m(h_R^*)+\epsilon_m\\
&\le R(h_R^*)+2\epsilon_m\\
&\le R^*+\beta_R+2\epsilon_m.
\end{aligned}
\]
S2 gives \(R(h_B)\ge R^*+\beta_B\) for every baseline predictor. The strict margin condition makes the RID upper bound smaller than the baseline lower bound. This proves the theorem. \(\square\)

## 4. What the theorem says—and does not say

The theorem identifies the required source of advantage:
\[
\text{baseline representation gap}
-
\text{RID representation gap}
>
\text{RID few-shot estimation penalty}.
\]

It is not enough for RID to have more features, more parameters, or more expressive power. A larger class can have a larger estimation penalty. The structural representation must reduce approximation error by enough to offset that penalty.

The result is distribution-specific. It does not imply superiority on arbitrary tasks, nor does it establish compute efficiency. If RID uses a learned representation, the class complexity must include the cost of learning that representation. If the class is infinite, replace the finite-class union bound with a justified Rademacher-complexity, covering-number, PAC-Bayes, or other generalization bound.

## 5. Exact synthetic separation example: a relational XOR task

Let \(X_1,X_2\) be independent uniform random variables on \(\{-1,+1\}\), and define
\[
Y=X_1X_2.
\]
Use deterministic prediction and zero-one loss.

Consider the baseline class of affine linear threshold predictors
\[
\mathcal H_B=
\left\{(x_1,x_2)\mapsto
\operatorname{sign}(a x_1+b x_2+c):
a,b,c\in\mathbb R\right\}.
\]
No affine threshold classifies all four XOR points correctly. Its minimum error under the uniform distribution is \(1/4\): a threshold can correctly label three of the four points, but not all four. Thus
\[
\inf_{h\in\mathcal H_B}R(h)=\frac14,
\qquad R^*=0,
\qquad \beta_B=\frac14.
\]

Now let RID expose the explicit relationship feature
\[
z=X_1X_2
\]
and include \(h_R(x_1,x_2)=\operatorname{sign}(z)\). Then
\[
R(h_R)=0,\qquad \beta_R=0.
\]
For the singleton RID class \(\mathcal H_R=\{h_R\}\), the empirical minimizer is \(h_R\) for every support sample, and the finite-class estimation penalty is zero because \(|\mathcal H_R|=1\) and the predictor is fixed independently of the sample. Therefore RID strictly outperforms this affine-threshold baseline on this task, even with one or zero support examples, because the target rule is already encoded in the feature.

**Interpretation:** this is a proof that an explicit pairwise relationship feature can beat a specified non-relational baseline on a task whose label is exactly that relationship. It is not evidence that the full RID architecture beats Transformers, GNNs, or modern neural networks. Those baselines may also represent the product interaction.

## 6. How to turn this into an RID-specific result

The crucial remaining work is to replace abstract \(\beta_R\) and \(\beta_B\) with quantities tied to RID's actual modules:

1. Define the task family where label-relevant structure is generated by relationship interactions.
2. Prove an approximation bound for the RID relationship/FLIS representation on that family.
3. Prove a lower bound for a precisely specified baseline class. Do not claim a lower bound for "Transformers" or "GNNs" without specifying depth, width, positional/relational inputs, and parameter constraints.
4. Bound the statistical cost of estimating RID's structural interactions from few support examples.
5. Include optimization error if RID's actual learner does not perform exact ERM.
6. Validate the predicted margin using paired, task-level experiments and held-out task families.

A useful next theorem would derive \(\beta_R\) from a bounded-order interaction model and derive the few-shot estimation penalty from the number and magnitude of active RID interaction terms. That would connect FLIS to an actual positive transfer guarantee rather than only to stability or selection regret.
