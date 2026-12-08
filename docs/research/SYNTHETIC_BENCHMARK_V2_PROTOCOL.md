# Synthetic benchmark v2: corrected protocol

## Status and purpose

This is an exploratory simulator, not a confirmatory experiment and not
evidence that RID outperforms other AI systems. Earlier v2 outputs are retained
as historical results. In particular, runs produced before the observable-cost
correction used latent simulator costs in policy selection; do not pool those
outputs with runs from this corrected implementation.

Run from a source checkout:

```bash
python -m rid.benchmarks.synthetic_v2 --seeds 100
```

The default output directory is benchmark-results-v2/.

## Design and information boundary

1. **Matched target-task distribution.** Discovery support, independent
   validation support, and query evaluation use the same target-task generator.
   For partial/major shift scenarios, the shift is present in all three target
   samples. Separate old-task samples estimate retention damage.
2. **Observable policy inputs.** Policies receive noisy discovery and
   validation samples for target gain, old-task damage, and intervention cost.
   The latent simulator damage and true costs are used only for final held-out
   scoring. Cost observations are independently generated and clipped to [0,1].
3. **Frozen validation.** The conservative and adaptive policies choose one
   action using discovery data, freeze it, and validate only that action on
   independent samples. The one-sided Hoeffding radii use a Bonferroni split
   across gain, damage, and cost. This relies on independent observations and
   the declared bounded ranges.
4. **Interaction semantics.** Historical FLIS estimates the reward dividend
   ΔG(i,j)=G({i,j})−G({i})−G({j})+G(∅). Adaptive FLIS also computes the
   net-utility dividend ΔU(i,j)=U({i,j})−U({i})−U({j})+U(∅), where
   U(S)=G(S)−λD(S)−C(S). It considers singletons as well as pairs; singleton
   candidates remain eligible when pair interactions are negative.
5. **Admission metrics.** Coverage is the fraction of runs with an
   intervention. Conditional false-admission rate is harmful admissions
   divided by all admissions and is null when there are no admissions. Harm
   means non-positive realized query net utility; this is descriptive simulator
   scoring, not a calibrated population type-I error.
6. **Bounded outcomes.** Target rewards are clipped to [-1,1], damage and cost
   observations to [0,1]. The Hoeffding bounds are valid only under independent
   sampling and these deterministic ranges. Repeated adaptive rounds require
   alpha-spending or a time-uniform method.

## Policies

- no-change: abstain.
- random: choose uniformly from empty, singleton, and pair actions.
- greedy: choose the singleton with the highest discovery mean gain.
- risk-adjusted-single: choose the singleton maximizing observed gain less
  estimated retention penalty and observed intervention-cost estimate.
- FLIS: historical pair-only policy; admit a pair only when its estimated
  reward dividend and total estimated net utility are positive.
- adaptive-FLIS: consider all singletons and pairs with positive net-utility
  dividends, choose by estimated net utility, and apply independent validation.
- RID-conservative: choose one action on discovery data and validate its frozen
  action with independent gain, damage, and cost bounds.

The risk-adjusted-single policy is not an autodifferentiated gradient method.

## Neural experiment

The separate command
python -m rid.benchmarks.synthetic_v2_neural
trains a DeepSets-style PyTorch interaction scorer on disjoint synthetic
training episodes, uses a separate validation partition for early stopping,
and evaluates on held-out test seeds. Query outcomes and latent utility values from disjoint training episodes
provide supervised labels; separate validation episodes provide early-stopping
labels. Untouched test query outcomes and latent test utility values are used
only for final scoring. The neural model's predicted variance is a ranking signal,
not a calibrated confidence interval. An independent statistical admission
gate remains authoritative.

## Limitations

- Candidate actions and reward generators are stylized and do not model
  arbitrary knowledge graphs or real continual-learning systems.
- The risk/cost model omits cumulative multi-round interference and
  non-additive retention damage.
- The neural scorer's performance is conditional on the synthetic generator
  and its training distribution.
- The benchmark does not establish real-world transfer or superiority over
  GNNs, Transformers, PyTorch, TensorFlow, or foundation models.
- Freeze the protocol and independent generator seeds before confirmatory
  evaluation; do not tune on the final test seed set.

## Required analysis

Report scenario-level means, standard errors, paired per-seed differences,
coverage, admission counts, conditional false-admission rates, and uncertainty
intervals. Inspect whether any apparent gain is driven by a single scenario.
