# RID preliminary originality and prior-art audit

**Status:** preliminary, evidence-based audit; not a legal patentability opinion or an exhaustive systematic literature review.  
**Review date:** 2026-12-08.  
**Purpose:** distinguish established mathematics and engineering from plausible RID-specific contributions and claims that remain unproven.

## Executive conclusion

The current RID implementation does **not** introduce a new mathematical primitive in the sense of inventing Möbius inversion, Shapley interaction allocation, polynomial feature interactions, graph structure learning, or differentiable graph neural networks. Those ingredients have substantial prior art.

The potentially differentiating RID research question is narrower:

> Can a learning system use exact or approximate interaction dividends over *candidate structural interventions*, measured on few-shot adaptation loss, to select structural changes that improve future-task performance while satisfying an independently tested old-task retention constraint?

This is a plausible systems/method contribution, not yet an established novelty claim. It needs a precise algorithm, matched baselines, independent replication, and a much broader prior-art review. The current code and synthetic result establish an executable prototype and one mechanism-isolation result, not a new general learning theory.

## 1. Prior art: established ingredients

| RID component | Established prior art | Consequence for novelty |
|---|---|---|
| Exact coalition interaction decomposition | Möbius transform on set functions; Harsanyi dividends in cooperative game theory | The transform and inversion identity are not new RID mathematics |
| Allocation of interaction dividends to individual interventions | Shapley value and Shapley interaction indices | Shapley allocation is established mathematics |
| Higher-order interaction attribution | Shapley-Taylor interaction index (2020) | Higher-order attribution is established; RID must distinguish its objective and intervention semantics |
| Explicit multiplicative feature interactions | Polynomial features, factorization machines (2010), higher-order factorization machines (2016) | Product features and higher-order interactions are not new |
| Detecting interactions in neural models | Neural Interaction Detection (2018), Neural Interaction Transparency (2018) | Neural interaction discovery is an established research area |
| Learning/refining graph structure for GNNs | Graph Structure Learning (GSL), surveyed in 2021 and 2026 | Learning graph structure jointly with task models is not new |
| Few-shot transfer and graph few-shot learning | Broad meta-learning and graph few-shot literature | Few-shot adaptation alone is not novel |
| Hessian/Taylor approximation with derivative remainder | Standard multivariate Taylor theory and smoothness bounds | The approximation theorem is a standard analytical technique when assumptions hold |
| GINE/GNN latent representations | Existing graph neural network architectures | Applying a feature map to pooled hidden channels is an integration choice, not a new GNN primitive |

### Selected references

1. Denneberg, D. and Grabisch, M. (1999), “Interaction transform of set functions over a finite set,” *Information Sciences* 121, 149–170. [DOI: 10.1016/S0020-0255(99)00099-7](https://doi.org/10.1016/S0020-0255(99)00099-7). Establishes an interaction transform for set functions and its relation to interaction indices.
2. Sundararajan, M., Dhamdhere, K. and Agarwal, A. (2020), “The Shapley Taylor Interaction Index,” *ICML / PMLR 119*, 9259–9268. [Paper](https://proceedings.mlr.press/v119/sundararajan20a.html). Formalizes attribution to feature subsets up to a selected interaction order.
3. Rendle, S. (2010), “Factorization Machines,” *IEEE ICDM*. [DOI: 10.1109/ICDM.2010.127](https://doi.org/10.1109/ICDM.2010.127). Models pairwise feature interactions with factorized parameters.
4. Blondel, M., Fujino, A., Ueda, N. and Ishihata, M. (2016), “Higher-Order Factorization Machines,” *NeurIPS 29*. [Paper](https://proceedings.neurips.cc/paper/2016/hash/158fc2ddd52ec2cf54d3c161f2dd6517-Abstract.html). Gives efficient arbitrary-order feature interaction models.
5. Tsang, M., Cheng, D. and Liu, Y. (2018), “Detecting Statistical Interactions from Neural Network Weights,” *ICLR*. [Paper](https://mlanthology.org/iclr/2018/tsang2018iclr-detecting/). Detects statistical interactions encoded in feed-forward network weights.
6. Tsang et al. (2018), “Neural Interaction Transparency (NIT): Disentangling Learned Interactions for Improved Interpretability,” *NeurIPS*. [Paper](https://proceedings.neurips.cc/paper/2018/file/74378afe5e8b20910cf1f939e57f0480-Paper.pdf). Learns/disentangles neural feature interactions.
7. Zhu et al. (2021), “A Survey on Graph Structure Learning: Progress and Opportunities.” [arXiv:2103.03036](https://arxiv.org/abs/2103.03036). Reviews graph structure learning methods and objectives.
8. Zhou et al. (2026), “A survey on graph structure learning,” *Neurocomputing* 696, 134114. [DOI: 10.1016/j.neucom.2026.134114](https://doi.org/10.1016/j.neucom.2026.134114). Recent taxonomy and benchmark review; its stated primary coverage is through early 2025.

This list is a starting set, not proof that every adjacent method has been found.

## 2. What is currently implemented in RID

### 2.1 Set-function interaction analysis

For a candidate set (N) and coalition utility (V:2^N\to\mathbb R), RID computes the Möbius coefficients

\[
\Delta(S)=\sum_{T\subseteq S}(-1)^{|S|-|T|}V(T),
\qquad
V(S)=\sum_{T\subseteq S}\Delta(T).
\]

This is the standard Möbius/Harsanyi decomposition. The RID-specific choice is the coalition value supplied to it: measured few-shot adaptation utility or loss after applying selected structural interventions.

The implementation's Shapley-style allocation of interaction dividends to individual candidate interventions is also based on established cooperative-game mathematics. The exact RID code path and sign conventions should be documented against the cited interaction-index definitions before claiming equivalence to any particular Shapley interaction index.

### 2.2 Structural representation

For a relationship (e=(u_e,v_e,w_e)), the current core map includes

\[
z_e(x)=w_ex_{u_e}x_{v_e},
\qquad
z_{e,f}(x)=z_e(x)z_f(x).
\]

This is a deterministic polynomial feature map over selected pairs. Its use inside a versioned structural-intervention workflow is a RID design choice; the multiplication itself is standard.

In GINE, the same map is applied to pooled hidden channels. The channels are latent coordinates, not semantically validated entities. The scalar endpoint product is symmetric even though relationship metadata stores direction and type.

### 2.3 Validation and retention gate

RID's implementation separates:
- discovery evaluation used to rank candidate interventions;
- fresh validation evaluation used to decide whether to commit;
- retention-damage measurement on a fixed reference distribution;
- versioned commit/rollback.

This separation is an important engineering safeguard. It does not by itself establish statistical validity: the sampling assumptions, stopping rules, repeated testing correction, task population, and leakage boundaries must all be stated and verified for each experiment.

## 3. Candidate RID-specific contribution

A defensible candidate contribution to investigate is the *joint protocol*:

1. Define a candidate intervention set over a structural state.
2. For each coalition, start from the same initial state and run a fixed few-shot adaptation protocol.
3. Compute exact or controlled-approximation interaction dividends on discovery-task utility.
4. Allocate interaction effects to interventions and propose a bounded structural update.
5. Validate the proposed update on fresh tasks not used in discovery.
6. Commit only if a prespecified future-task improvement criterion and old-task retention constraint both pass.
7. Preserve an auditable version history and rollback path.

The novelty question is whether this combination yields a new algorithmic guarantee or an empirically meaningful capability beyond existing GSL, interaction attribution, meta-learning, and safe model-selection methods. The current implementation is not sufficient to answer that.

## 4. Claims that must not be made yet

The available evidence does not justify claims that:
- RID has invented Möbius interaction analysis, Shapley interaction attribution, polynomial feature crosses, or graph structure learning;
- the RID relationship feature map is inherently more expressive than standard neural networks, kernels, factorization machines, or GNNs;
- RID has a proven universal few-shot transfer guarantee;
- a positive interaction dividend necessarily predicts improvement on future task distributions;
- the current GINE latent channels have causal, semantic, or human-interpretable meaning;
- RID outperforms PyTorch or TensorFlow as a framework;
- the current synthetic experiment establishes real-world generalization.

## 5. Falsifiable research hypotheses

These are hypotheses, not conclusions.

**H1 — interaction-guided structural selection.** Under a preregistered task family with genuine higher-order structural synergy, exact FLIS selects a better intervention coalition than singleton-only, greedy, random, and matched polynomial/kernel/GNN baselines at the same adaptation and search budget.

**H2 — approximation validity.** When a valid uniform derivative bound is supplied, the Hessian-based FLIS approximation's observed error remains within its stated bound. The bound's tightness and computational value must be measured separately.

**H3 — retention-constrained transfer.** On independent future tasks, RID's validated commits improve mean future-task utility while keeping old-task damage below a prespecified non-inferiority margin.

**H4 — robustness to incorrect proposals.** As the candidate pool receives more distractor or adversarial interventions, RID's validation gate rejects harmful changes at a controlled false-acceptance rate.

**H5 — scaling.** Approximate interaction analysis provides a measurable compute/accuracy advantage over exact coalition enumeration as the number of candidate interventions grows, without invalidating the error certificate.

A failed hypothesis is useful evidence and must be reported, not tuned away.

## 6. Required next prior-art and experiment work

1. Compare the exact RID FLIS score algebraically with Harsanyi dividends, Shapley interaction indices, Shapley-Taylor, Banzhaf interaction, and common feature-attribution variants. State which quantity RID actually computes.
2. Review graph structure learning algorithms that use task loss, bilevel optimization, graph rewiring, differentiable edge gates, and graph topology search.
3. Review safe policy improvement, sequential hypothesis testing, selective prediction, and non-inferiority testing for the validation/retention gate.
4. Add matched hyperparameter and compute budgets for sparse polynomial, factorization-machine, kernel, and GNN baselines.
5. Run multiple independent task families, including distribution shifts where the useful relationship changes between discovery and future tasks.
6. Preregister a real-data study with frozen partitions, candidate definitions, adaptation budgets, metrics, and a rule prohibiting official test access during development.

## 7. Current decision

**Classification:** combination of established mathematics and established ML mechanisms, with a potentially useful systems-level research hypothesis.

**Novelty status:** not established.

**Publication readiness:** suitable as a transparent prototype/positioned research hypothesis after the protocol and limitations are stated; not yet suitable for a claim of a new mathematical foundation or superior general-purpose AI architecture.


### Shapley allocation identity used by the current code

The structural-transfer benchmark allocates each Möbius dividend equally among
the members of its coalition:

\[
\phi_i=\sum_{S\ni i}\frac{\Delta(S)}{|S|}.
\]

This is exactly the ordinary Shapley value of the improvement game
(v(A)=V(A)-V(\varnothing)). To see this, write
(v(A)=\sum_{S\subseteq A}\Delta(S)). In a uniformly random permutation,
the marginal contribution of player (i) includes dividend \(\Delta(S)\)
if and only if (i) is the last member of (S) to appear. That event has
probability (1/|S|). Taking the expectation of the marginal contribution
therefore gives the displayed identity.

A regression test now checks this equality against the direct permutation
definition for a nontrivial three-player set function. This validates the
implementation identity; it is not a new Shapley theorem or a new interaction
index.


### Additional adjacent prior art: baseline-relative safe improvement

The discovery/validation/retention commit gate also has conceptual overlap with
safe policy improvement (SPI) in offline reinforcement learning. SPIBB
(Laroche et al., ICML 2019) uses a baseline-relative rule and uncertainty-aware
fallback to avoid adopting changes that cannot be supported by available
data. Simão et al. (AAMAS 2020) study safe improvement relative to an estimated
baseline. These methods solve policy-improvement problems in MDPs, not RID's
specific structural-intervention selection problem, so they are not identical
algorithms. They nevertheless establish that baseline-relative, uncertainty-
constrained acceptance of a learned change is an existing research idea.

References:
- Laroche, R., Trichelair, P. and Tachet des Combes, R. (2019), “Safe Policy
  Improvement with Baseline Bootstrapping,” ICML/PMLR 97, 3652–3661.
  [Paper](https://proceedings.mlr.press/v97/laroche19a.html).
- Simão, T. D., Laroche, R. and Tachet des Combes, R. (2020), “Safe Policy
  Improvement with an Estimated Baseline Policy,” AAMAS.
  [Paper](https://arxiv.org/abs/1909.05236).

Therefore RID's validation gate cannot be claimed as novel merely because it
uses a baseline and a reject/accept decision. A defensible difference would
need to come from the structural-intervention objective, interaction-based
coalition search, task-transfer setting, or a new guarantee that is not
already implied by existing safe-improvement theory.
