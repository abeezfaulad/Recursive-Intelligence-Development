# S1 mechanism redesign: theory-to-experiment plan

**Status:** design specification; not a preregistration and not confirmatory evidence.  
**Parent:** GOOD-PCBA S1 attempt 1 implementation at `936f7457ee9579bcee8eef30238fefb0ed5a009a2bd2558c3df0525079760396`.  
**Gate:** overall S1 remains ACTIVE. S2–S6 remain blocked until S1 passes.

## 1. What attempt 1 established

The fixed eight-latent-pair relational GINE did not demonstrate lower five-shot query loss on the 30 development assays. Its expanded-grid mean paired difference (RID minus plain GINE) was +0.00268984; the crossed task/scaffold/class interval crossed zero. The relational model also had 5.59% more parameters. This is evidence against that fixed-relation configuration on that development sample, not evidence that all relational mechanisms fail.

The principal design defects to address are:
1. The eight relation slots were fixed latent-channel pairings, without evidence that those pairings encode task-stable semantic or predictive structure.
2. The comparison was not parameter-matched; an apparent gain could have come from added capacity.
3. The development inference procedure's coverage has not been calibrated under the actual task/scaffold/missingness dependence.
4. The conditional transfer theorems are not yet instantiated for the complete learned GINE adaptation map.
5. The 31 reserved confirmatory assay identities have not been opened and must remain sealed until a new protocol and exact code revision are frozen.

## 2. Falsifiable S1 claim

For a prespecified population of unseen assay tasks, using identical support examples and a fixed five-positive/five-negative support budget, the redesigned RID learner has lower expected class-balanced query log loss than the strongest parameter- and compute-matched conventional control.

Let task (j) have held-out query risk (L_{R,j}) for RID and (L_{B,j}) for the control. Define
[
Delta = mathbb E_j[L_{R,j}-L_{B,j}].
]
Negative (Delta) favors RID. The confirmatory claim must be stronger than (Delta<0): it must exceed a practically meaningful margin (delta_{min}>0), fixed before confirmatory outcomes are accessed:
[
H_0:Deltage -delta_{min},qquad
H_1:Delta<-delta_{min}.
]
The value of (delta_{min}), target power, and task population are preregistration decisions, not values to tune after seeing confirmatory results.

## 3. Candidate mechanism to investigate

Replace arbitrary fixed channel-pair edges with a task-transfer-motivated, meta-trained low-rank relation dictionary.

For pooled graph representation (hinmathbb R^d), define (K) relation channels
[
r_k(h)=a_k^	op phi(h),quad k=1,ldots,K,
]
where (phi) is a fixed, documented feature map or a shared low-rank projection. Define pair interactions
[
u_{kell}(h)=r_k(h)r_ell(h),quad k<ell.
]
A sparse, regularized gate (g_{kell}) selects which interactions enter the prediction head:
[
z(h)=[h,r_1,ldots,r_K,{g_{kell}u_{kell}}_{(k,ell)in E}].
]
The relation dictionary and gates are trained only on meta-training assay identities. No development or confirmatory query labels may be used to discover relations. The architecture must be deterministic at evaluation (or its stochasticity must be fixed and included in the protocol).

This is a candidate hypothesis, not an assertion that the mechanism is novel or superior. A simpler first-order relation model may be preferable if pair interactions do not add held-out task value.

## 4. Required comparison arms

All arms receive identical graph inputs, training examples, assay-task allocation, support/query partitions, optimizer-step budget, and random seeds.

1. **Plain GINE:** original baseline.
2. **Capacity-matched conventional control:** plain GINE plus a conventional MLP/head or low-rank dense feature block with the same trainable parameter count as the RID relation block.
3. **RID first-order:** learned relation dictionary, no pairwise relation interactions.
4. **RID second-order:** learned relation dictionary plus selected pairwise interactions.
5. **Shuffled-relation control:** same dimensions and parameter count, but relation assignments permuted under a prespecified permutation scheme.
6. **No-relation ablation:** relation branch present but gated off, to detect implementation side effects.

Parameter count and measured training/inference FLOPs or wall-clock cost must be reported per arm. The primary comparison is RID second-order against the strongest conventional matched control selected using development data only. All other arms are explanatory/ablation comparisons and cannot replace the primary baseline after confirmatory data are seen.

## 5. Data and leakage controls

- Keep the existing 60 meta-training and 30 development task identities as development resources.
- Keep the 31 reserved assay identities and official OOD-test outcomes sealed.
- Relation discovery, regularization, early stopping, and baseline selection may use meta-training and development information only, according to a written split-specific rule.
- Within each assay, support examples are sampled from the permitted training partition and are scaffold-disjoint from query examples.
- The same support molecules are supplied to all arms for each task/seed.
- Query examples are evaluation-only. No query labels may influence encoder fitting, relation selection, adaptation, stopping, or threshold selection.
- If more independent confirmatory tasks are required, define an outcome-blind feasibility rule using only permitted metadata and support-side labels; record the rule and identities before test outcomes are opened.

## 6. Mathematical obligations before confirmation

### 6.1 Representation statement

For a declared task family, specify a target decomposition
[
f_	au(h)=b_	au^	op h+
sum_{k=1}^{K}c_{	au k}r_k(h)+
sum_{(k,ell)in E}d_{	au kell}r_k(h)r_ell(h)+epsilon_	au(h).
]
Prove or bound the approximation error of the RID feature class for this family. State the assumptions on bounded inputs, relation dictionary, coefficient sparsity, and approximation residual.

### 6.2 Matched-baseline lower/upper comparison

Do not claim a lower bound for unrestricted neural networks. Define the conventional control class precisely (architecture, width, depth, parameter budget, and inputs). Derive a task-family-specific approximation comparison. If no nontrivial lower bound for the control can be proved, describe the theorem as an RID upper bound only and leave empirical comparison to experiment.

### 6.3 Few-shot estimation penalty

For a finite candidate family (mathcal H_R) with bounded loss in ([0,B]), the standard finite-class ERM argument yields
[
R(hat h_R)le inf_{hinmathcal H_R}R(h)
+2Bsqrt{rac{log(2|mathcal H_R|/alpha)}{2m}}
+epsilon_{m opt}
]
with probability at least (1-alpha), when the candidate family is fixed independently of the (m) fitting examples. If relations are selected using those same examples, the complexity term must cover the entire selectable family; alternatively use independent relation-discovery data. Neural encoders require an appropriate complexity or stability argument rather than treating their function class as finite without justification.

### 6.4 Optimization and adaptation

State the actual adaptation map and optimizer. The existing finite-step stability theorem requires a common parameterization, an invariant region, a contractive update map, a uniform structural gradient-perturbation bound, and query-risk regularity. The quadratic diagnostic and post-pooling feature-map bounds do not establish these conditions for the full nonlinear GINE. Either prove a valid model-specific bound, or explicitly limit the theoretical claim to the feature-map slice and avoid claiming a full-network transfer theorem.

## 7. Statistical analysis plan to calibrate

The primary estimand is the equal-task mean paired difference in class-balanced query log loss. Within each task, class weights are fixed at one half; scaffold groups receive equal weight within class. The unit of generalization is the unseen assay task, while scaffold dependence must be modeled in the within-task query estimator.

Before confirmation:
1. Simulate the complete planned estimator under null and alternative effects using the observed task/scaffold/missingness pattern from development data only.
2. Check type-I error, interval coverage, bias, and power across plausible task heterogeneity and scaffold dependence.
3. Compare a task-level paired analysis, a crossed task/scaffold bootstrap, and a hierarchical model. Do not select the method solely because it gives the narrowest interval.
4. Freeze one primary inferential procedure, one primary endpoint, one direction of effect, multiplicity handling, missingness rules, and the practical margin.
5. If the 31 reserved tasks cannot achieve the predeclared power, increase the confirmatory task count using a label-blind rule before any confirmatory outcome access. If this is infeasible, report the power limitation; do not weaken the margin after observing outcomes.

## 8. Confirmatory freeze checklist

A confirmatory run is prohibited until all items are committed and hashed:
- exact dataset snapshot and split manifest;
- task identities and their roles;
- source commit and dependency lock;
- architecture and all parameter counts;
- relation construction and selection rule;
- matched baseline and compute budget;
- support sampling and adaptation procedure;
- endpoint, practical margin, inference method, and power analysis;
- random seeds and missing-data rules;
- a script-level audit proving query labels cannot enter training/selection;
- protocol digest and sealed-test access procedure.

Only after the freeze may confirmatory predictions be generated and scored. Report all predeclared arms and outcomes, including negative results.

## 9. S1 pass/fail logic

S1 passes only if the frozen confirmatory analysis demonstrates the predeclared practically meaningful reduction in held-out few-shot query loss against the strongest matched conventional control, with valid calibrated uncertainty and no leakage. A favorable development result, CI success, a theorem under assumptions not verified by the implementation, or a synthetic XOR example is insufficient.

A failed attempt closes that attempt, not the overall milestone. S1 remains ACTIVE while a valid, non-leaking, feasible design remains. It may be designated NOT DEMONSTRABLE WITHIN SCOPE only after a documented feasibility analysis shows no valid confirmatory design under the declared scope/resources, or the project explicitly retires that scope.

## 9A. Implemented development control (not yet experimentally validated)

The first mechanism-redesign implementation adds a non-relational quadratic-feature control to the same GOOD-PCBA GINE backbone. For hidden width (d=64), the RID arm appends eight fixed latent-pair products and their 28 pairwise products, for 36 extra head inputs. The control appends 36 coordinate-wise squared pooled channels instead.

The two arms therefore have:
- identical GINE encoder architecture and hidden width;
- identical head input width (100 in the default configuration);
- exactly identical trainable parameter counts (including the prediction head);
- identical task/data/seed/training loop and support/query protocol.

For (T) meta-training assay outputs, (d) pooled channels, and (q=36) appended features, both heads have
[
P_{\rm head}=T(d+q)+T=T(d+q+1)
]
trainable parameters (weights plus bias). The shared encoder contributes the same (P_{\rm enc}) parameters, so
[
P_{\rm RID}=P_{\rm control}=P_{\rm enc}+T(d+q+1).
]
The two feature maps differ only in the appended coordinates:
[
\Phi_{\rm RID}(h)=
[h,\{h_{u_e}h_{v_e}\}_{e=1}^{8},
\{(h_{u_e}h_{v_e})(h_{u_f}h_{v_f})\}_{e<f}],
]
[
\Phi_{\rm control}(h)=[h,h_1^2,\ldots,h_{36}^2].
]
This isolates the empirical value of the chosen cross-channel relationship basis against a same-width coordinate-wise nonlinear expansion, while not equating compute or the inductive bias of the feature maps.

This is an exact **parameter-count match**, not a FLOP, wall-clock, or inductive-bias match. The control is a specified conventional nonlinear feature expansion, not a universal strongest baseline. Development results must compare RID against this control and the plain GINE; any stronger conventional control selected on development data must be frozen before confirmation.

The implementation now exposes three distinct structural configurations:
- fixed RID: `GoodPCBAGNN(rid_structure=...)`, retaining the original fixed latent-pair feature map;
- learned RID: `GoodPCBAGNN(learned_relation_channels=8)`, learning an 8-channel linear relation dictionary and appending its 28 pairwise products;
- matched conventional control: `GoodPCBAGNN(nonrelational_quadratic_features=36, nonrelational_adapter_rank=4)`, applying a rank-4 residual adapter and appending 36 coordinate-wise squares.

At hidden width 64, the learned relation projection has 8*64=512 weights. The control adapter has 4*64 + 64*4=512 weights. Both append 36 features, so their prediction heads have equal dimensions and the complete models have exactly equal trainable parameter counts. This is a parameter-count/head-width match only; it does not match FLOPs, wall-clock cost, inductive bias, or optimization geometry.

The development runner now includes five arms:
- `plain_gine`;
- `matched_nonrelational_control` (the prior fixed-RID-width quadratic control);
- `rid_relational_gine` (fixed relation slots);
- `learned_rid_relational_gine`;
- `learned_rid_matched_adapter_control`.

The primary learned-mechanism development contrast is learned RID versus its low-rank adapter control. The older fixed-RID comparison remains diagnostic. The code includes tests for feature dimensions, exact parameter equality, forward compatibility, gradient flow through the learned dictionary, and invalid configurations. These are software-contract tests only. The development runner has been updated, but its corrected workflow run must finish and its artifacts must be inspected before any experimental claim is made.

## 10. Immediate implementation order

1. Measure parameter counts, FLOPs, and wall-clock cost for every arm; the current match is parameter-only.
2. Add a shuffled-relation negative control and first-order-only ablation.
3. Verify that learned relation parameters are trained only on meta-training assay identities and audit query-label isolation.
4. Calibrate the task/scaffold inference procedure by simulation under plausible dependence and missingness.
5. Inspect the five-arm development results and select the strongest conventional control using development data only.
6. Reassess confirmatory task count and power without opening the 31 reserved outcomes.
7. Freeze and hash the full protocol, then run confirmatory evaluation only after the freeze.

**No S2 experiment is authorized by this design note. S2 remains blocked until S1 passes.**
