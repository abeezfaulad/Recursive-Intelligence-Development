# S3 FLIS attribution — v2 exploratory result audit

**Final workflow:** [#48140948234](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48140948234)  
**Final artifact:** #16204402731 (`rid-s3-flis-attribution`)  
**Final code revision:** `9cee12b290f3858b063be0121ff26c231479e1251f8a3a74517349a7ece03ce7`  
**Initial v2 workflow:** [#48140734024](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48140734024), artifact #16205555984.  
**Status:** exploratory synthetic mechanism evidence; S3 remains in progress.

## Configuration and execution

- 50 independent signal-generating seeds.
- 256 independent no-interaction null replicates per signal seed.
- Four candidate relations and all 16 coalition outcomes per replicate.
- Null preserves additive singleton effects and noise but removes the planted pair interaction.
- Null statistic is the maximum absolute pairwise interaction across all six pairs.
- 750 exact-vs-Hessian intervals checked.
- Learner-level experiment: 10 discovery episodes and 20 held-out validation episodes per seed; 24 support examples and 128 query examples.

The final workflow completed its focused tests, full 50-seed audit, and evidence upload successfully. The final artifact was downloaded and audited after the metric-label cleanup.

## Results

### Exact FLIS attribution versus no-interaction null

- Planted true-pair dividend was positive in **50/50 seeds (100%)**.
- Median empirical no-interaction-null p-value: **0.003891** (the minimum attainable with 256 null replicates).
- The null was rejected at 0.05 in **50/50 seeds (100%)**.

This is a generator-specific diagnostic: the null is deliberately additive with a planted interaction in the signal data. It is not a real-world population p-value.

### Approximation

- Exact interaction values were inside the second-order Taylor intervals in **750/750 cases (100%)**.
- Maximum observed absolute approximation error: **0.024886**.
- Maximum certified absolute-error bound: **0.505494**.

The supplied analytic third-derivative bound was valid for the synthetic polynomial. The certificate is conservative and does not certify derivative bounds for arbitrary neural networks.

### Few-shot learner intervention

Mean held-out validation MSE across 50 seeds (lower is better):

| Method | Mean validation MSE |
|---|---:|
| Exact FLIS | **0.085723** |
| Oracle pair | 0.085723 |
| Polynomial-crossing non-relational baseline | 0.137955 |
| Greedy pair | 0.949661 |
| No change | 1.440277 |
| Random pair | 1.433445 |
| Shuffled-relation FLIS | 1.532432 |
| Singleton-only | 1.631671 |

- Exact FLIS selected the planted pair in **50/50 seeds (100%)**.
- Shuffled-relation FLIS selected it in **8/50 seeds (16%)**, close to the 1/6 chance rate across six candidate pairs.
- Paired exact-FLIS minus polynomial-crossing MSE: **−0.052232**, descriptive seed-level normal 95% interval **[−0.058574, −0.045890]**.
- Paired exact-FLIS minus shuffled-FLIS MSE: **−1.446709**, descriptive seed-level normal 95% interval **[−1.647547, −1.245871]**.

The generator deliberately plants the same higher-order interaction that FLIS is designed to recover. These results validate behavior under that controlled construction; they are not an unbiased estimate of expected gains on real tasks.

## Decision

**S3 synthetic mechanism smoke: PASSED for this declared generator. S3 research milestone: NOT COMPLETE.**

What is supported:
- Exact FLIS recovers the planted pair under this finite synthetic design.
- The no-interaction control is discriminated in this generator.
- The Taylor intervals contain exact interactions under the supplied analytic bound.
- FLIS-guided selection beats the declared learner baselines on this planted-interaction simulation.

What remains:
- Real-data learner interventions on independently sourced task episodes.
- A frozen, preregistered real-data protocol with source/task/scaffold-aware inference.
- Approximation validation where derivative estimates and third-derivative bounds are obtained defensibly from the actual learner.
- Independent review of the design and analysis.

Do not generalize these synthetic outcomes to real-world performance, causality, population generalization, or mathematical novelty.
