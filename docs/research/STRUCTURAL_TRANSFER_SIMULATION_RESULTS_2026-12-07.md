# RID structural transfer simulation — first CI results

**Run:** [GitHub Actions run 47912525805](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47912525805)  
**Source revision:** `e84097605e0a2909f156e18fc90581566734b8495413a3e33fbef99b1d054ae3`  
**Artifact:** `rid-structural-transfer-results`  
**Status:** completed synthetic simulation; not a real-data experiment.

## Results

The default run used 20 independent seeds, 12 discovery episodes and 24 fresh validation episodes per seed, 24 support examples and 256 query examples per episode, and Gaussian observation noise with standard deviation 0.1. Lower validation MSE is better.

| Method | Mean validation MSE | SE across seeds | True pair selected |
|---|---:|---:|---:|
| No change | 1.4040 | 0.0461 | — |
| Random pair | 1.5313 | 0.1753 | 20% |
| Greedy pair | 0.6233 | 0.1734 | 65% |
| Singleton-only | 1.6873 | 0.1421 | 10% |
| Exact FLIS | **0.0830** | 0.0038 | **100%** |
| All four relationships | 0.2764 | 0.0089 | — |
| Polynomial degree-four crossing | 0.1371 | 0.0046 | — |
| Oracle true pair | 0.0830 | 0.0038 | 100% |

Exact FLIS selected the two signal relationships in all 20 seeds. The greedy two-step selector selected the exact pair in 13/20 seeds. The singleton-only selector did so in 2/20 seeds. The random pair selected it in 4/20 seeds.

Paired seed-level MSE differences (exact FLIS minus comparator) were:
- no change: -1.3210, approximate normal 95% interval [-1.4114, -1.2305];
- greedy pair: -0.5403, approximate normal 95% interval [-0.8786, -0.2019];
- singleton-only: -1.6042, approximate normal 95% interval [-1.8840, -1.3245];
- all four relationships: -0.1933, approximate normal 95% interval [-0.2085, -0.1781];
- polynomial degree-four crossing: -0.0540, approximate normal 95% interval [-0.0635, -0.0446].

These intervals are descriptive seed-level paired intervals, not a preregistered confirmatory test or a correction for a broader family of hypotheses.

## What this does show

Under this deliberately constructed task family, the target contains a product of two latent relationship features. Each relationship by itself is weak, while the interaction between the two creates the target feature. Exact FLIS identifies this coalition and recovers the oracle pair in all 20 simulation seeds. This is evidence that the implementation can detect the designed higher-order synergy in this controlled setting.

The polynomial baseline includes every degree-four crossing over the five raw input features and uses the same fixed ridge penalty (1.0). It performs substantially better than no-change, but worse than the selected two-relationship RID representation in this run. The polynomial baseline has not yet received a separate hyperparameter-tuning budget; the observed gap must not be treated as proof that RID is superior to polynomial/kernel methods.

## What this does not show

- It does not show that RID beats PyTorch, TensorFlow, graph neural networks, polynomial feature crossing, or kernel methods under a comprehensive matched benchmark.
- It does not establish novelty: standard ML frameworks can represent the same multiplicative feature if a user supplies it.
- It does not establish that RID can discover semantically valid relationships in arbitrary real data.
- It does not measure old-task retention or catastrophic forgetting.
- It does not establish performance under distribution shift, larger graphs, many candidate interventions, or noisy/incorrect graph proposals.
- It does not provide a real-world future-task transfer guarantee.

The task generator was intentionally designed so that the RID pairwise relationship-interaction feature can represent the target exactly. The oracle is available only because the simulation knows the ground-truth pair.

## Next experiment

1. Give the polynomial/kernel baseline a predeclared hyperparameter-tuning budget matched to RID's selection budget.
2. Add a graph neural network baseline with matched tuning budget and compute.
3. Add an adversarial task family where the relationship structure changes between discovery and future tasks.
4. Add old-task retention measurements and explicit retention gates.
5. Increase candidate count and report coalition-evaluation compute cost.
6. Freeze a preregistered protocol before running confirmatory real-data experiments.

**Interpretation:** promising mechanism-level result, not proof of a superior AI framework.


## Follow-up baseline implementation status

The numerical table above predates the matched-baseline extension. It reports the
original polynomial degree-four crossing with fixed ridge penalty 1.0. A later
implementation adds two separate comparators:
- polynomial ridge over all monomials through selected degree 1–4, tuned over
  16 degree/regularization configurations;
- RBF kernel ridge, tuned over 16 length-scale/regularization configurations.

Both tune only on discovery episodes and report on the held-out validation
episodes. The original table must not be interpreted as a comparison against
these tuned baselines. The updated multi-seed CI artifact is the source of
truth once the latest branch checks complete; until then, no numerical claim
about the tuned baselines is made here.


## Baseline specification correction

The first follow-up run used a dense polynomial basis including repeated powers
(125 non-constant features for five inputs). Its discovery-tuned result was
poor (mean validation MSE 1.2593), and the tuner mostly selected degree one.
That is a high-dimensional baseline under a 24-example support budget.

The polynomial comparator has therefore been tightened to a compact,
interaction-only square-free basis: all subsets of raw variables of degree
1–4, giving 30 non-constant features for five inputs. This includes every
four-way raw-feature crossing while avoiding repeated powers. It retains the
same 16-configuration degree/regularization tuning budget and discovery-only
selection. The table above is historical and must not be presented as the
result of this revised polynomial comparator. Fresh results from the updated
CI artifact are required.


## Actual results from the revised 20-seed CI artifact

**Latest artifact:** workflow run 47919637387, code head
`61c9bede3fb0b77738a44079766ac4bfca34bbd57cab5c64ac54968d0c3b37b6`.
The revised experiment uses the compact square-free polynomial feature basis
(30 non-constant features for five raw inputs) and the 16-configuration
discovery-only tuning budget.

| Method | Mean validation MSE | SE across seeds | Selected pair |
|---|---:|---:|---:|
| Exact FLIS | **0.0830** | 0.0038 | Designed pair 100% |
| Oracle pair | **0.0830** | 0.0038 | Designed pair 100% |
| Fixed degree-four crossing + main effects | 0.1371 | 0.0046 | N/A |
| All four RID relationships | 0.2764 | 0.0089 | 4 relationships |
| Greedy pair | 0.6233 | 0.1734 | Designed pair 65% |
| Tuned square-free polynomial ridge | 0.6394 | 0.0118 | N/A |
| Tuned RBF kernel ridge | 1.0404 | 0.0248 | N/A |
| No change | 1.4040 | 0.0461 | N/A |
| Random pair | 1.5313 | 0.1753 | Designed pair 20% |
| Singleton-only | 1.6873 | 0.1421 | Designed pair 10% |

Paired seed-level differences (exact FLIS minus comparator; approximate
normal 95% intervals) were:
- fixed degree-four crossing: -0.0540, [-0.0635, -0.0446];
- tuned square-free polynomial: -0.5564, [-0.5798, -0.5330];
- tuned RBF kernel: -0.9574, [-1.0065, -0.9082].

The tuned polynomial selected degree 4 in all 20 seeds, with ridge penalties
0.1 in 11 seeds and 1.0 in 9. The RBF tuner selected length scale 1.0 in all
20 seeds, with alpha 0.1 or 1.0. The tuned polynomial's poorer performance
than the sparse fixed crossing is a warning: adding all pairwise and
three-way terms under a 24-example support budget introduces estimation
variance. It is not evidence that a properly regularized or selected
polynomial/kernel method is inherently inferior. The fixed crossing is
actually the strongest non-RID comparator in this run.

The result supports a narrower conclusion: in this task generator, the
selected RID representation is more sample-efficient than the tested
non-structural feature maps. The generator was deliberately constructed so
that the target is the product of two relationship features. This is not a
general superiority result and needs independent task families, stronger
regularization baselines, and a matched GNN comparison.
