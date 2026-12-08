# Synthetic benchmark v2: corrected protocol

## Status and purpose

This is an exploratory simulator intended to repair specific design defects in
the first policy benchmark. It is not a confirmatory experiment and does not
establish that RID outperforms other AI systems. The previous benchmark and
its archived outputs remain unchanged as a historical record.

Run from a source checkout:

```bash
python -m rid.benchmarks.synthetic_v2 --seeds 100
```

The default output directory is `benchmark-results-v2/`.

## Design corrections

1. **Matched target-task distribution.** Discovery support, independent
   validation support, and query evaluation all use the same target-task
   generator. For partial/major shift scenarios, the shift is present in all
   three target samples. Separate old-task samples estimate retention damage.
   Thus the experiment is few-shot adaptation to a shifted target distribution,
   not unobservable zero-shot shift evaluation.
2. **No retention oracle in policy selection.** Policies receive noisy old-task
   damage observations from independent discovery and validation samples.
   Hidden simulator damage is used only after selection to score realized
   outcomes. The conservative gate freezes one discovery-selected action,
   then computes a one-sided Hoeffding lower bound for target gain and upper
   bound for retention damage on independent validation samples.
3. **Actual pair interaction dividend.** FLIS estimates
   `Δ(i,j)=μ({i,j})−μ({i})−μ({j})+μ(∅)`. It admits a pair only when the
   estimated dividend and the pair's estimated total net utility are both
   positive. This is different from reconstructing the pair total and calling
   it an interaction score.
4. **Correct admission metrics.** Coverage is the fraction of runs with an
   intervention. Conditional false-admission rate is harmful admissions divided
   by all admissions; it is `null` when there are no admissions. Harm is
   defined by non-positive realized query net utility, so this remains a
   descriptive simulator metric, not a calibrated population type-I error.
5. **Bounded inference assumptions.** Target rewards are clipped to
   `[-1,1]`; old-task damage observations are clipped to `[0,1]`.
   The conservative policy uses Hoeffding radii with independent validation
   task samples. This is valid only under the simulator's independent sampling
   and declared bounded-outcome assumptions. It is intentionally conservative.

## Policies

- no-change: abstain.
- random: choose uniformly from empty, singleton, and pair actions.
- greedy: choose the singleton with the highest discovery mean gain.
- risk-adjusted-single: choose the singleton maximizing discovery gain less
  estimated retention penalty and observed intervention-cost estimate.
- FLIS: historical pair-only policy; select a pair only when its estimated
  reward dividend and estimated net utility are positive.
- adaptive-FLIS: consider all singletons and pairs with positive net-utility
  dividends, then validate the frozen discovery-selected action using
  independent gain, damage, and cost samples.
- RID-conservative: choose one action on discovery data; validate that frozen
  action with independent target and old-task samples and one-sided bounds.

The risk-adjusted-single policy is deliberately named accurately; it is not
claimed to be an autodifferentiated gradient method.

## Important limitations

- This simulator's candidate actions and reward generator are stylized.
- The risk/cost model is simple and does not model cumulative multi-round
  interference or non-additive retention damage.
- The FLIS rule is a first test of interaction-aware selection, not a proof
  that FLIS improves decisions in general.
- The validation bound is per frozen candidate per run. Repeated adaptive
  rounds need alpha-spending or another time-uniform procedure.
- The normal/heavy-tailed/skewed feature distributions do not imply bounded
  raw rewards; clipping is part of the explicit statistical model.
- The simulation is exploratory. Freeze a protocol and independent generator
  seeds before making confirmatory claims.

## Required analysis after execution

Report scenario-level means, standard errors, paired per-seed utility differences against no-change, coverage, admission count,
conditional false-admission rate, and paired per-seed net-utility differences
against no-change. Inspect whether any apparent gain is driven by one scenario.
Do not select a policy based on the final confirmatory seed set.
