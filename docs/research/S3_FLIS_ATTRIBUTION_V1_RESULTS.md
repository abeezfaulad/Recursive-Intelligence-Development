# S3 FLIS attribution — v1 exploratory result audit

**Workflow:** [#48140217425](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48140217425)  
**Artifact:** #16204465941 (`rid-s3-flis-attribution`)  
**Code revision:** `8e57099c09dc982a7968ff3f04944e9c2dfb7142700d666d73a7f962b8130706`  
**Status:** exploratory synthetic result; the v1 attribution-null diagnostic was not informative and was superseded by protocol v2.

## Execution

- 50 seeds.
- 256 coalition-outcome permutations per seed.
- 750 exact-vs-Hessian intervals checked across 50 polynomial objectives.
- Learner-level validation used 20 held-out episodes per seed after selection/tuning on 10 discovery episodes.

## Results

### Exact attribution and shuffled learner control

- Exact FLIS recovered the planted true pair in **50/50 seeds (100%)**.
- The learner-level shuffled-relation FLIS arm selected the true pair in **8/50 seeds (16%)**, close to the 1/6 chance rate among six possible pairs.
- Mean validation MSE:
  - Exact FLIS: **0.08572** (SE across seeds 0.00514)
  - Oracle pair: **0.08572**
  - Polynomial-crossing non-relational baseline: **0.13796**
  - Greedy pair: **0.94966**
  - No change: **1.44028**
  - Random pair: **1.43345**
  - Shuffled FLIS: **1.53243**
  - Singleton-only: **1.63167**
- Paired exact-FLIS minus polynomial-crossing MSE: **−0.05223**, descriptive seed-level normal 95% interval **[−0.05857, −0.04589]**.
- Paired exact-FLIS minus shuffled-FLIS MSE: **−1.44671**, descriptive seed-level normal 95% interval **[−1.64755, −1.24587]**.

The generator deliberately contains a two-relation interaction, so these figures validate the mechanism under a favorable controlled construction. They are not estimates of performance on real tasks.

### Approximation

- Exact-vs-Hessian intervals contained **750/750 exact interactions (100%)**.
- Maximum observed absolute approximation error: **0.02489**.
- Maximum certified absolute-error bound: **0.50549**.

The intervals were valid but conservative. The analytic bound was supplied from the known synthetic polynomial; no arbitrary neural-model derivative bound was estimated or certified.

### v1 coalition-outcome permutation diagnostic — not informative

The v1 method shuffled the 16 coalition loss values across coalition identities. It yielded:
- Median empirical permutation p-value: **0.48249**.
- Runs with p-value at or below 0.05: **0/50**.
- The 95th percentile of the null maximum pair interaction exceeded the observed planted-pair dividend in all 50 seeds.

This control redistributed the planted interaction signal among arbitrary coalition identities, producing a broad null. It did not answer the intended additive/no-interaction question. It is therefore **not evidence against exact FLIS**, but it is a failed diagnostic and cannot be used as positive evidence either. Protocol v2 replaces it with an explicit no-interaction null that preserves additive effects and noise while removing the planted pair interaction. The v1 data and decision remain unchanged.

## Decision

**S3 is not complete.** The v1 synthetic run supports exact FLIS recovery and learner selection under the planted interaction generator, and the second-order intervals contain exact interactions under the supplied analytic bound. The v1 null-control design was non-discriminating. Real-data learner interventions, a valid independent study design, and independent review remain outstanding.
