# Mathematical foundations and guarantees

This page distinguishes identities, conditional theorems, diagnostics, and empirical claims. A proof under assumptions is not evidence that a concrete neural implementation satisfies those assumptions.

## Finite-set interaction decomposition
For a finite ground set N and set function F: 2^N -> R, the Möbius dividend is
Delta(A) = sum over B subset A of (-1)^(|A|-|B|) F(B).
The inverse relation is F(S) = sum over A subset S of Delta(A).
The Shapley allocation is phi_i = sum over A containing i of Delta(A)/|A|, with sum_i phi_i = F(N)-F(emptyset). These are finite combinatorial identities. Interpretation depends on how F is defined and estimated.

## Conditional few-shot transfer result
Let T_c^tau and T_d^tau be adaptation maps for two structural representations on the same task and support data. Suppose:
- both operate in a common normed parameter space and invariant region;
- T_c^tau is q-contractive, 0 <= q < 1;
- map discrepancy is uniformly bounded by eta K_g d_G;
- initial parameter distance is d_0;
- query risk is L_Q-Lipschitz in parameters and has direct structural discrepancy at most K_R d_G.

Then after T adaptation steps:
||theta_(c,T)-theta_(d,T)|| <= q^T d_0 + eta K_g d_G (1-q^T)/(1-q).

The corresponding query-risk difference is bounded by:
L_Q q^T d_0 + (L_Q eta K_g (1-q^T)/(1-q) + K_R)d_G.

This is a conditional stability/transfer statement. It does not prove that a particular RID encoder is contractive, that its structural perturbation constant is small, or that RID outperforms another architecture. Those require separate implementation-specific proofs or validated diagnostics.

## FLIS selection regret
For a finite, predeclared candidate family A, if sup over S in A of |F_hat(S)-F(S)| <= epsilon, an empirical maximizer has regret at most 2 epsilon relative to the best candidate in A. This requires uniform estimation error over the entire family; pointwise intervals do not automatically establish it after adaptive selection.

## Validation and safety
Finite-sample Hoeffding bounds require independent samples and valid deterministic outcome ranges. Simultaneous quantities require error-probability allocation. If candidate selection uses the same validation data, selection multiplicity or a fresh validation split must be handled. Sequential reuse requires an anytime-valid method or a fixed stopping rule.

## Local diagnostics
For a quadratic objective with symmetric Hessian H and gradient step size alpha, the linear update matrix is I-alpha H. Its Euclidean operator norm is max_i |1-alpha lambda_i(H)|. This is exact for the stated quadratic model, not a global neural-network stability certificate.

## Claims not established
The current theorem collection does not establish universal few-shot transfer from graph similarity alone, global contraction of the full RID neural architecture, causal interpretation of all FLIS dividends, generalization beyond tested protocols, or superiority to PyTorch, TensorFlow, or state-of-the-art models.
