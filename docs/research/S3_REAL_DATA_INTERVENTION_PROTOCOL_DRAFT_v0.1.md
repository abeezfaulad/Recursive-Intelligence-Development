# S3 real-data learner-intervention study — protocol draft v0.2

**State:** design draft for implementation review; **not yet a completed preregistration**. No dataset outcomes, test labels, or test metrics have been accessed for this study. Before any benchmark execution, commit a data manifest containing exact source URLs, retrieval dates, archive SHA-256 hashes, row/column counts, target encoding, and deterministic split hashes. That manifest and final protocol version must be committed before any test partition is opened.

**Parent work:** synthetic S3 v2 is reported separately in `S3_FLIS_ATTRIBUTION_V2_RESULTS.md`. This study tests whether FLIS-attributed interactions between candidate feature relationships improve a learner on held-out real data. It does not retroactively upgrade synthetic evidence.

## 1. Research question and estimand

Does selecting a pair of feature relationships by exact finite-set FLIS interaction dividends, using development data only, improve held-out predictive risk compared with capacity-matched selection controls?

For dataset (d) and split seed (s), the primary paired effect is

`Delta_{d,s} = L_test(FLIS-selected relation pair) - L_test(additive-only model)`.

Negative values favor the FLIS intervention. The primary estimand is the equal-dataset-weighted mean of the three dataset-level mean paired effects. Dataset-level effects and all individual split effects will also be reported. No dataset may be dropped because its result is unfavorable.

This is a predictive intervention estimand for the specified learner and data sources. It is not a causal claim about the data-generating process, nor a claim about arbitrary tasks or neural networks.

## 2. Data sources and tasks

The fixed candidate sources are:

1. **Dry Bean (UCI ID 602):** 13,611 observations, 16 numeric image-derived features, seven bean classes. Classification. Official source: https://archive.ics.uci.edu/dataset/602/dry%2Bbean
2. **Rice (Cammeo and Osmancik; UCI ID 545):** 3,810 observations, seven numeric morphological features, two classes. Classification. Official source: https://archive.ics.uci.edu/dataset/545/rice
3. **Wine Quality (UCI ID 186):** UCI repository reports 4,898 instances and 11 physicochemical input features with an ordered quality score. To define a binary task in advance, target is quality >= 6 versus quality <= 5; rows with any other/missing target are excluded and counted. Red/white color is not used as a predictor. Official source: https://archive.ics.uci.edu/dataset/186/wine%2Bquality

Exact downloaded artifacts and hashes must be frozen in the data manifest before evaluation. If a source is unavailable, altered, or fails its prespecified schema check, the study pauses; replacement datasets require a new protocol version before test access.

## 3. Feature preprocessing and candidate relations

For each dataset, numeric predictors are standardized using training-partition means and standard deviations only. Zero-variance columns are dropped using training data only and logged. No target-derived preprocessing, feature selection, imputation, or scaling may use development or test labels. Missing rows/values are handled by a prespecified complete-case rule and counted; no silent row deletion.

Four candidate relations are fixed before execution for each dataset:

- Dry Bean: (Area, ConvexArea), (MajorAxisLength, MinorAxisLength), (Perimeter, Roundness), (Area, EquivalentDiameter).
- Rice: (Area, Convex_Area), (Major_Axis_Length, Minor_Axis_Length), (Perimeter, Major_Axis_Length), (Eccentricity, Aspect_Ration).
- Wine Quality: (free sulfur dioxide, total sulfur dioxide), (fixed acidity, pH), (density, alcohol), (volatile acidity, citric acid).

Names must be mapped to the exact UCI schema in the data manifest. If any listed field is absent or differs in meaning, stop and issue a protocol amendment before examining any outcomes. The candidate list is theory-informed and deliberately small; it is not claimed to be exhaustive or uniquely correct.

Each candidate relation (r_i=(x_a,x_b)) contributes exactly one standardized product column (z_a z_b). For a coalition (S) of candidate relations, the model contains all standardized main-effect columns plus exactly the product columns indexed by (S). All 16 coalitions of the four candidate relations are evaluated. The four relation columns are fixed before split outcomes are examined.

## 4. Splits and leakage prevention

Use 20 fixed split seeds: 1103 through 1122. Within each seed, make a stratified 60/20/20 train/development/test split with a fixed, recorded library version and deterministic random state. For Wine Quality, stratify on the prespecified binary target. If stratification is impossible because a class has too few observations, stop and document the failure; do not silently alter the split rule.

- **Train (60%):** fit preprocessing and model parameters.
- **Development (20%):** compute all coalition losses and FLIS dividends; select the relation pair. Development data may influence selection only.
- **Test (20%):** opened once after the code, protocol, data hashes, split indices, and analysis script are frozen. Test labels must not influence selection, tuning, feature mapping, or stopping.

The 20 split seeds are repeated partitions of the same three source datasets, not 60 independent source samples. Statistical summaries must not pretend otherwise.

## 5. Learner and exact FLIS attribution

Use multinomial logistic regression (binary logistic regression for Rice and Wine Quality) with L2 regularization, (C=1.0), lbfgs solver, maximum 2,000 iterations, and a fixed convergence tolerance recorded in the manifest. No hyperparameter search is permitted in this first study. If the optimizer fails to converge for any coalition/arm, mark the affected split non-evaluable for all arms and report it; do not selectively rerun only the failing arm.

For each split, fit all 16 coalition models on the same training rows. Define coalition value on development data as negative class-balanced log loss. Compute exact finite-set FLIS dividends over the four candidate relation variables. For each of the six unordered pairs ({r_i,r_j}), calculate the exact pairwise dividend after accounting for the empty coalition and both singleton contributions.

Select the pair with the largest positive pairwise FLIS dividend. If no pairwise dividend is positive, select no relation pair (the FLIS arm then equals the additive baseline). Ties are broken by lexicographic candidate index. This directly tests an interaction between two candidate relationships, rather than merely ranking the individual marginal value of one engineered feature.

## 6. Prespecified intervention arms

All arms use the same training rows, preprocessing, learner, regularization, and number of added columns. Every two-relation arm adds exactly two product columns (two coefficients):

1. **FLIS:** add the two relation columns in the pair selected by the largest positive exact FLIS pairwise dividend.
2. **Greedy:** add the two relation columns with the largest individual development-loss improvements over the empty coalition.
3. **Random:** add a uniformly sampled pair from the six candidates using a separate deterministic RNG stream.
4. **Shuffled-FLIS:** permute the six pairwise FLIS scores across the six pair identities with a deterministic, recorded permutation; select by the same positive-score rule.
5. **Capacity-matched non-relational control:** add two squared standardized main-effect columns (z_j^2), with features selected by a development-only deterministic rule (largest absolute univariate development association; ties by original feature order).
6. **Additive baseline:** no added relation columns.
7. **All-relations reference:** add all four relation columns. This is a secondary higher-capacity reference, not a parameter-matched comparator.

The primary comparison is FLIS versus additive baseline. The key specificity comparison is FLIS versus shuffled-FLIS. Greedy, random, and non-relational controls are secondary. If FLIS selects no pair, retain its zero-effect result; do not discard the split.

## 7. Outcomes and analysis

Primary outcome: class-balanced test log loss. Report paired `FLIS - additive` differences for every dataset and seed, dataset-level means, and the equal-dataset-weighted grand mean.

Secondary outcomes: balanced accuracy, macro-F1, Brier score where defined, pairwise FLIS selection frequency, no-positive-pair rate, and convergence/non-evaluable counts.

Inference:
- Report per-dataset paired mean differences and 95% t intervals across the 20 fixed split seeds as descriptive repeated-split variability, not population-level confidence intervals.
- Report an equal-dataset-weighted grand mean and a dataset-cluster bootstrap interval with only three dataset clusters, clearly labeling it as unstable and descriptive.
- Do not pool all 60 split rows as independent observations.
- No post-hoc subgroup analysis or threshold changes.
- Report every dataset and all prespecified arms, including failures and null results.

Practical relevance margin: a mean reduction of at least 0.01 class-balanced log-loss units versus additive baseline is the prespecified target for a potentially meaningful effect. This margin is investigator-selected and has not been externally validated. A positive overall result requires both (a) a grand mean at or below -0.01 and (b) no dataset-level mean effect above +0.01. The FLIS-versus-shuffled comparison is a specificity diagnostic and must be reported regardless of direction.

## 8. Reproducibility and stopping rules

Before opening test partitions, commit:
- this protocol at its final version;
- exact dataset archive hashes and source metadata;
- deterministic split-index hashes;
- dependency lock/environment information;
- source code and tests;
- a machine-readable configuration with all seeds, model settings, candidate mappings, and metric definitions.

The benchmark must write raw per-row predictions, split-level metrics, all 16 coalition values, exact FLIS dividends, selected relation pairs, convergence flags, and an immutable JSON summary. Preserve all artifacts.

Stop before test evaluation if data hashes/schema do not match, candidate feature names cannot be mapped exactly, split generation is nondeterministic, any preprocessing step uses development/test information, or focused tests fail. After test access, any implementation or protocol change creates a new study version and requires a fresh untouched test source; the existing test data cannot be relabeled “unseen.”

## 9. Claims this study cannot support

Even a positive result would support only the specified tabular datasets, fixed feature-pair candidates, logistic learner, and split protocol. It would not establish:
- general FLIS validity for arbitrary models or neural networks;
- causal effects or mechanistic truth of feature relationships;
- transfer to future tasks, retention, or general intelligence;
- superiority to all non-relational methods;
- mathematical novelty of FLIS or RID.

## 10. Status and next gate

This file is a design draft committed for review, **not a claim that preregistration is complete**. The next gate is implementation review plus a frozen data manifest and deterministic split hashes. Only then may the study be labeled preregistered. Test partitions remain unopened until that gate is satisfied.

## References

- UCI Machine Learning Repository, Dry Bean (ID 602), DOI: 10.24432/C50S4B.
- UCI Machine Learning Repository, Rice (ID 545).
- UCI Machine Learning Repository, Wine Quality (ID 186).
