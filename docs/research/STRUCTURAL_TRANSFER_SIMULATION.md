# Few-shot higher-order relationship discovery simulation

## Status

This is a synthetic mechanism-isolation experiment. It is not real-world
validation and must not be described as proof that RID is more capable than
PyTorch, TensorFlow, or established learning algorithms.

## Hypothesis

When a future-task target depends on the interaction of two latent
relationships, a selection method that evaluates relationship coalitions may
identify the useful pair even when each relationship has little standalone
value. Exact FLIS should expose this as a positive higher-order interaction.
A singleton-only selector can miss it.

## Generative process

Each episode draws a task coefficient c and independent standard-normal
support/query feature rows x in R^5. The target is

[
y=c x_a x_b x_c x_d+0.15x_a-0.1x_e+\epsilon,
]

where epsilon is Gaussian observation noise. Each episode supplies a small
support set for fitting a ridge readout and a separate query set for measuring
episode loss.

The candidate relationship set contains:
- r_ab: a to b (signal relationship);
- r_cd: c to d (signal relationship);
- r_ae: a to e (distractor);
- r_be: b to e (distractor).

RID's relationship feature map creates z_ab=x_a x_b and z_cd=x_c x_d.
Their pairwise interaction is exactly x_a x_b x_c x_d, the nonlinear term in
the task generator. The distractors do not form an equivalent complementary
pair in this five-node design.

For every coalition of candidate relationships, a ridge model is fitted from
that episode's support examples and evaluated on its query examples. The
discovery loss for a coalition is the mean query MSE over discovery episodes.
Exact FLIS decomposes the coalition improvements into Möbius interaction
dividends. Shapley allocation of those dividends is used to rank the four
candidate relationships; the top two are selected.

## Comparators

- no_change: no relationship features;
- random_pair: seeded random two-relationship selection;
- greedy_pair: two-step forward selection from discovery coalition losses;
- singleton_only: top two relationships by singleton improvement, without
  credit for higher-order interaction dividends;
- exact_flis: top two relationships by Shapley allocation of exact FLIS
  dividends;
- all_edges: all four candidate relationships;
- polynomial_crossing: a non-structural ridge model with all degree-four
  raw-feature crossings over the five input variables;
- oracle: the known signal pair, available only because this is a simulation.

All methods receive the same discovery and validation episode generators and
the same support/query sizes. Selection uses discovery episodes only.
Validation episodes are fresh and are not used to select the method's graph.

## Default configuration

- 20 independent seeds;
- 12 discovery episodes per seed;
- 24 validation episodes per seed;
- 24 support examples and 256 query examples per episode;
- Gaussian noise standard deviation 0.1;
- ridge penalty 1.0;
- metrics: validation MSE, standard error across seeds, and true-pair
  selection rate.

The seed-level standard error is descriptive. This initial runner does not
yet perform a preregistered confirmatory hypothesis test, multiplicity
correction, old-task retention measurement, or external dataset validation.

## Run

Install the optional simulation dependency:

```bash
python -m pip install "ridpy[structural]"
rid-structural-transfer --seeds 20
```

Or run from a source checkout:

```bash
python -m pip install -e ".[dev]"
python -m rid.benchmarks.structural_transfer --seeds 20
```

The runner writes raw per-seed CSV, summary CSV, and JSON results. Preserve
those artifacts with the source commit and exact command used.

## Interpretation and falsification

The design intentionally contains a two-relationship synergy. A positive
result would show that the implementation can detect that constructed
interaction under this data-generating process. It would not show that RID
discovers unknown useful relationships in arbitrary data.

The claim is weakened or falsified if exact FLIS fails to recover the signal
pair reliably under the default setting, if the advantage disappears under
small noise/support perturbations, or if a fair polynomial feature-crossing
baseline matches it at lower cost. A strong follow-up must add:
1. a polynomial/kernel baseline with access to the same candidate feature
   family;
2. a graph-neural-network baseline with equal support/query and compute;
3. a task family where structural relations change between task domains;
4. a separate untouched final test set after validation;
5. retention measurements on old tasks;
6. real datasets with valid semantic relationships and predeclared splits.

The initial 20-seed CI simulation completed before the polynomial baseline
was added. A refreshed run is triggered by the updated comparator set; its
results will supersede the initial report once its artifact is reviewed.
All results remain mechanism-level evidence only.


## Matched non-structural baselines (follow-up implementation)

The simulation now includes two additional baselines:

- **Tuned polynomial interaction ridge:** all square-free interaction monomials of degree 1 through a selected maximum degree (1–4), with ridge penalty selected from a fixed four-value grid. For five raw features, the maximum-degree-four map has 30 features; repeated powers are excluded to keep the low-shot baseline compact.
- **Tuned RBF kernel ridge:** Gaussian RBF kernel with length scale selected from a fixed four-value grid and regularization selected from the same four-value grid.

Each baseline receives 16 configurations. Hyperparameters are selected using discovery episodes only; validation episodes are held out for final scoring. This prevents using validation results to tune the baselines. The earlier `polynomial_crossing` row remains as a historical fixed-penalty reference and should not be confused with the new tuned polynomial baseline.

The updated experiment adds `polynomial_tuned` and `rbf_kernel_tuned` method rows. Fresh multi-seed results are pending the current CI run. Until those artifacts are available, do not reuse the earlier fixed-penalty polynomial comparison as evidence against tuned polynomial or kernel methods.

A matched GNN baseline is not included in this synthetic tabular-feature simulation. The repository's categorical GOOD-PCBA GINE is a separate real-data model adapter; a scientifically matched comparison requires the same episode partitions, adaptation budget, candidate pool, and frozen validation/query roles.
