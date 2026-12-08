# RID Interaction-Based Improvement Theorem

## Status and scope

This document gives a conditional population-risk comparison for an explicit interaction-feature model. It formalizes one mathematical mechanism that RID is intended to exploit: representing predictive higher-order relationships that a specified lower-order baseline cannot represent.

The result is not a theorem that the current RID implementation, every RID configuration, or RID in general outperforms PyTorch, TensorFlow, transformers, GNNs, or another unrestricted learner. The baseline restriction and all statistical assumptions below are part of the theorem.

## 1. Task model

Let X=(X_1,...,X_d) have independent Rademacher coordinates under P_X, so P(X_i=1)=P(X_i=-1)=1/2. For each subset S of {1,...,d}, define the product interaction

  chi_S(x) = product_{i in S} x_i, with chi_empty(x)=1.

The functions {chi_S} form an orthonormal basis of L2(P_X):
  E[chi_S(X) chi_T(X)] = 1 if S=T, and 0 otherwise.

Assume the regression target has the finite expansion
  f*(x) = sum_{S subseteq [d]} theta_S chi_S(x).

The observation is Y=f*(X)+epsilon, where E[epsilon | X]=0. Assume |Y|<=M almost surely. Then |f*(X)|<=M almost surely because f*(X)=E[Y|X]. All hypothesis classes below contain only predictors g satisfying |g(X)|<=M almost surely. The risk is squared prediction risk
  R(g)=E[(Y-g(X))^2].
The irreducible noise term E[epsilon^2] is common to all predictors.

For any coefficient vector a=(a_S), orthogonality gives the exact identity
  R(g_a)-E[epsilon^2]
    = ||f*-g_a||^2_{L2(P_X)}
    = sum_S (theta_S-a_S)^2.

This identity is the key approximation calculation; it is not an empirical claim.

## 2. Baseline and RID hypothesis classes

Fix an integer r>=0. The baseline is restricted to bounded degree-at-most-r polynomials:
  H_B = { sum_{|S|<=r} a_S chi_S : a in R and |g(X)|<=M almost surely }.
Its best possible approximation error is exactly
  A_B = sum_{|S|>r} theta_S^2.

This is a lower bound on every member of this specified baseline class. It is not a lower bound on unrestricted neural networks, which can represent interactions.

Let A be a candidate interaction set selected without using the final query/test data. It may contain interactions of degree greater than r. Let G_A be a finite coefficient grid for the features indexed by A, retaining only coefficient vectors whose polynomial is bounded by M almost surely, with N=|G_A| predictors. Define
  H_R(A) = { sum_{S in A} a_S chi_S : a in G_A }.

Define its exact best grid approximation error
  A_R(A) = min_{a in G_A} sum_{S notin A} theta_S^2
                           + sum_{S in A}(theta_S-a_S)^2.
Because the product features are orthonormal and the predictors are not clipped after construction, this expression is exact for the stated finite class.

In particular, if every selected coefficient is represented exactly by an admissible grid vector, then
  A_R(A)=sum_{S notin A} theta_S^2.
The first term is the omitted-interaction energy; the second is coefficient quantization error.

## 3. Few-shot statistical guarantee

Let S_m={(X_i,Y_i)}_{i=1}^m be m iid support examples. Let g_hat_R be an empirical risk minimizer over the finite class H_R(A), with a deterministic tie-breaking rule. No query examples are used for fitting, selecting A, or stopping.

Since predictions and labels lie in [-M,M], squared loss lies in [0,4M^2]. A finite-class Hoeffding uniform-convergence argument gives, with probability at least 1-delta over S_m,

  R(g_hat_R) <= inf_{g in H_R(A)} R(g)
                  + 8 M^2 sqrt(log(2N/delta)/(2m)).

Therefore,
  R(g_hat_R)-E[epsilon^2]
    <= A_R(A) + E_fewshot,

where
  E_fewshot = 8 M^2 sqrt(log(2N/delta)/(2m)).

This is a deliberately transparent, potentially loose finite-class bound. It is not a claim that this is the optimal sample complexity for RID. If A is selected using the same support sample, the candidate family must include every allowed selected set and grid predictor, and N in the bound must be replaced by the cardinality of that full family (or by a justified complexity bound). Alternatively, selection can use independent discovery data and the final m examples can be reserved for fitting.

## 4. Optimization error

If the implementation returns g_tilde rather than an exact ERM, assume its empirical risk is within epsilon_opt>=0 of the minimum empirical risk over H_R(A). The same argument yields

  R(g_tilde)-E[epsilon^2]
    <= A_R(A) + E_fewshot + epsilon_opt.

The optimization term is an explicit assumption/measurement. A numerical optimizer's convergence must be checked separately; the theorem does not guarantee it.

## 5. Conditional improvement theorem

**Theorem (interaction-based conditional improvement).**
Under the task, boundedness, independence, finite-class, and support/query separation assumptions above, with probability at least 1-delta,

  R(g_tilde)-E[epsilon^2]
    <= A_R(A) + E_fewshot + epsilon_opt.

Every predictor g in H_B satisfies

  R(g)-E[epsilon^2] >= A_B.

Consequently, if

  A_B > A_R(A) + E_fewshot + epsilon_opt,

then, with probability at least 1-delta, g_tilde has strictly smaller population squared risk than every predictor in H_B.

### Proof

For each fixed g in the finite class, Hoeffding's inequality applies to its bounded loss in [0,4M^2]. A union bound over N predictors gives a uniform deviation bound. Combining the uniform deviation bound with the (possibly approximate) empirical minimization inequality gives
  R(g_tilde) <= inf_{g in H_R(A)} R(g) + E_fewshot + epsilon_opt.
The orthonormal expansion computes the infimum's excess risk as A_R(A). For the baseline, orthogonality makes all coefficients with |S|>r unavailable, so their squared coefficient energy A_B remains in the residual for every baseline predictor. The boundedness restriction does not change this lower bound; it only restricts the baseline further. The strict inequality in the theorem therefore separates the RID upper bound from the baseline lower bound. QED.

## 6. Where FLIS enters

The theorem above accepts A as a candidate set; it does not by itself prove that FLIS finds a good set. A separate selection guarantee is required.

One valid route is to define the population utility of a set B by
  F(B) = A_B - A_R(B),
where A_B is the fixed baseline approximation error and A_R(B) is the best achievable approximation error using B under a specified coefficient budget. If FLIS estimates this utility uniformly over a finite predeclared family C and
  sup_{B in C} |F_hat(B)-F(B)| <= eta_FLIS,
then a maximizer of F_hat has utility regret at most 2 eta_FLIS:
  F(B*)-F(B_hat) <= 2 eta_FLIS.

This is the standard finite-family argmax inequality. To turn it into a transfer theorem, the candidate-set comparison must be evaluated on the same target/task distribution and the final selected set must be accounted for in the statistical complexity term. If FLIS is used to choose A on the final support set, use a joint finite-family bound or sample splitting. A ranking score alone does not imply positive transfer.



### FLIS-to-risk corollary

Let C be a finite family of admissible interaction sets. For each B in C, let A_R(B) be its best bounded-grid approximation error, and define F(B)=A_B-A_R(B). Suppose FLIS produces estimates satisfying
  max_{B in C} |F_hat(B)-F(B)| <= eta_FLIS,
and choose A_hat in argmax_{B in C} F_hat(B). If A* maximizes F over C, then
  F(A*)-F(A_hat) <= 2 eta_FLIS,
so
  A_R(A_hat) <= A_R(A*) + 2 eta_FLIS.

Combining this with the few-shot theorem gives, with probability at least 1-delta (conditional on the stated uniform FLIS event, or with its failure probability added by a union bound),

  R(g_tilde)-E[epsilon^2]
    <= A_R(A*) + 2 eta_FLIS + E_fewshot + epsilon_opt.

Therefore, the selected RID interaction model is guaranteed to beat every degree-r baseline predictor whenever
  A_B > A_R(A*) + 2 eta_FLIS + E_fewshot + epsilon_opt.

This is the explicit FLIS-to-transfer bridge: FLIS estimation error consumes part of the available approximation gap. It does not guarantee that the best candidate set has positive utility; that must be established for the task family. If the uniform FLIS event holds with probability at least 1-delta_FLIS and the support-sample bound holds with probability at least 1-delta_stat, the combined guarantee holds with probability at least 1-delta_FLIS-delta_stat by the union bound. Independence between those events is not required for this union-bound statement.

## 7. A concrete XOR separation

Let d=2, f*(x)=x_1 x_2, and M=1. Take r=1. Then theta_{ {1,2} }=1 and all other coefficients are zero. Every degree-one polynomial bounded by 1 has A_B=1. If A={{1,2}} and the grid contains coefficient 1, then A_R(A)=0. In the noiseless case, the RID interaction predictor x_1x_2 has zero population risk, while every bounded affine degree-one predictor has excess squared risk at least 1.

This is an exact separation for the stated feature classes and distribution. It does not establish that a modern neural network or a transformer cannot learn XOR; such models are not restricted to degree-one functions.

## 8. Limitations and obligations for the RID implementation

To apply this theorem to an actual RID system, experiments and/or further proofs must establish:

1. The task's relevant interaction representation is meaningful and the features are computed correctly.
2. The selected interaction family and coefficient grid are specified before evaluating the held-out query/test set.
3. FLIS utility estimates satisfy a uniform error guarantee, or selection complexity is included in the statistical bound.
4. The actual optimizer achieves a measured or proved epsilon_opt.
5. The baseline is stated fairly and is not artificially prevented from representing interactions unless that restriction is the intended scientific comparison.
6. The assumptions on bounded labels/loss and the input distribution are appropriate, or a replacement concentration/generalization argument is proved.

The theorem is about squared regression risk under an orthonormal product basis. Classification, dependent inputs, noisy feature extraction, learned graph encoders, and unrestricted neural baselines require additional analysis.

## 9. Falsifiable experimental predictions

For synthetic tasks with independent Rademacher inputs and a known sparse interaction target:

- As the target's predictive energy moves from degrees <=r to degrees >r, the degree-r baseline's approximation error should increase by exactly the moved squared coefficient energy.
- A correctly specified interaction model containing those terms should reduce approximation error by the captured energy, subject to estimation and optimization error.
- Increasing support size should reduce the empirical estimation gap; the finite-class theorem predicts a conservative O(sqrt(log N/m)) upper bound.
- If selected interactions have no predictive coefficient energy, adding them should not create a population approximation advantage and may worsen finite-sample performance through estimation error.

These predictions can be tested with controlled synthetic data and held-out tasks. They are not yet experimental evidence about RID's current package.
