# S3 real-data learner-intervention study — protocol draft v0.3

**State:** design draft for implementation review; **not a completed preregistration**. No test partitions, test labels, or test metrics have been accessed for this study. Before any benchmark execution, commit a data manifest containing exact source URLs, retrieval dates, archive SHA-256 hashes, raw and canonical schemas, row/column counts, target encoding, split-index hashes, and environment details. Freeze that manifest, this protocol, the code, and the analysis script before opening any test partition.

**Supersedes:** protocol draft v0.2. Version 0.2 contained incorrect candidate field names for the Rice and Dry Bean sources and underspecified feature scaling/control selection. The earlier draft remains in Git history as a record; this version is the operative design draft.

**Parent work:** synthetic S3 v2 is reported separately in `S3_FLIS_ATTRIBUTION_V2_RESULTS.md`. This study tests a narrow real-data learner intervention. It does not retroactively upgrade synthetic evidence.

## 1. Research question and estimands

Does selecting a pair of candidate feature relationships by exact finite-set FLIS pairwise interaction dividends, using development data only, improve held-out predictive risk compared with an additive model and direct-selection controls?

For dataset d and split seed s, the primary paired effect is

`Delta[d,s] = L_test(FLIS-selected pair) - L_test(additive model)`.

Negative values favor the FLIS-selected intervention. The primary summary is the equal-dataset-weighted mean of the three dataset-level mean paired effects. Report all three dataset means and all 60 split-level effects; do not drop a dataset because its result is unfavorable.

This is a predictive intervention estimand for the specified datasets, candidate relations, learner, and split procedure. It is not a causal estimand and does not establish performance on arbitrary tasks or neural networks.

## 2. Data sources and exact scope

1. **Dry Bean (UCI ID 602):** 13,611 rows, 16 numeric predictors, seven classes. Source: https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset
2. **Rice (Cammeo and Osmancik; UCI ID 545):** 3,810 rows, seven numeric predictors, two classes. Source: https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik
3. **Wine Quality (UCI ID 186):** use the **white-wine file only** (`winequality-white.csv`, 4,898 rows, 11 physicochemical predictors and quality target). Do not combine red and white files. Binary target is quality >= 6 versus quality <= 5. Source: https://archive.ics.uci.edu/dataset/186/wine%2Bquality

The UCI Wine Quality page describes both red and white variants while its instance count is 4,898 and lists separate files. This protocol explicitly selects the white-wine file to make the sample definition unambiguous. The raw file and exact target counts must be verified and hashed in the manifest.

Use the official UCI source artifacts or the official UCI repository API, and record the exact retrieved bytes. If a source artifact, row count, or schema differs from the manifest, stop. Do not substitute a mirror or replacement dataset without a new protocol version. UCI lists CC BY 4.0 licensing for these datasets; preserve the dataset citations and attribution in any report or redistributed artifact.

## 3. Candidate relation definitions and schema corrections

The candidate lists below are fixed before execution. Each relation r_i=(x_a,x_b) is represented by one product feature. Candidate relations may share base predictors; this overlap is intentional and must be retained and reported, not silently removed.

- **Dry Bean:** (Area, ConvexArea), (MajorAxisLength, MinorAxisLength), (Perimeter, Solidity), (Area, Extent).
- **Rice:** (Area, Convex_Area), (Major_Axis_Length, Minor_Axis_Length), (Perimeter, Major_Axis_Length), (Eccentricity, Extent).
- **Wine Quality white:** (free_sulfur_dioxide, total_sulfur_dioxide), (fixed_acidity, pH), (density, alcohol), (volatile_acidity, citric_acid).

These names follow the UCI variable metadata. The implementation manifest must map each raw file header to the canonical field name and record the exact mapping. In particular, do not use the earlier draft's `EquivalentDiameter` for Dry Bean (UCI metadata uses `EquivDiameter`) or `Aspect_Ration` for Rice (the Rice source has `Extent`, not `Aspect_Ration`). If any mapping is ambiguous or a required field is absent, stop before computing outcomes and amend the protocol.

The earlier Area–EquivDiameter candidate was removed because equivalent diameter is a deterministic transform of area (the diameter of a circle with equal area), so their product would not represent a genuine two-variable interaction. Area–Extent replaces it: extent is a bounding-box occupancy ratio and is not determined by area alone. The candidate list is deliberately small and theory-informed; it is not exhaustive and is not claimed to be uniquely correct.

## 4. Preprocessing and feature scaling

For each split:

1. Split rows first using the fixed procedure in Section 5.
2. Fit each main-effect predictor's mean and population standard deviation on the training partition only. Transform train, development, and test predictors with those training statistics. A zero training standard deviation is a prespecified data/schema failure; stop rather than silently dropping or replacing the feature.
3. For every candidate relation, form the raw product p_i = z_a z_b, where z_a and z_b are the training-standardized main effects. Compute the product column's mean and population standard deviation on the training partition only, then standardize that product column using those training-only statistics. Apply the same stored transformation to development and test. A zero training standard deviation is a prespecified failure.
4. For the non-relational control, form each candidate square q_j = z_j^2 from the training-standardized main effect, then standardize q_j using its own training-partition mean and population standard deviation. Use only the training statistics for all partitions. A zero training standard deviation is a prespecified failure.

No statistic used to transform features may be estimated from development or test data. No imputation or feature selection may use test labels. UCI metadata reports no missing values for the selected datasets; nevertheless, the loader must check and report missingness. If missing values are present in the retrieved artifact, stop and amend the protocol rather than silently applying complete-case deletion or imputation.

All model arms include the same standardized main-effect columns. A coalition S adds exactly the standardized product columns indexed by S. This gives 16 coalitions for four candidate relations.

## 5. Splits and leakage prevention

Use 20 fixed split seeds, 1103 through 1122. For each seed, create a stratified 60/20/20 train/development/test split with a frozen library version and deterministic random state. Stratify Wine Quality on the prespecified binary target. Verify that every class occurs in all three partitions; otherwise stop and report the failure without changing the split rule.

- **Train (60%):** fit preprocessing statistics and logistic-regression coefficients.
- **Development (20%):** compute coalition values and FLIS dividends; select features/pairs for the prespecified arms. Development outcomes may influence selection only.
- **Test (20%):** do not load test labels or calculate test metrics until the data manifest, split-index hashes, source revision, environment, protocol, tests, and analysis script are frozen and committed.

The 20 seeds are repeated partitions of the same source dataset. They are not independent dataset samples, and the 60 split rows must not be treated as 60 independent draws from a population of datasets.

Derive deterministic random streams from a stable hash of the tuple (protocol version, dataset ID, split seed, arm name). Record the derived integer seeds in the manifest. Do not reuse one mutable RNG stream across arms.

## 6. Learner, score, and exact FLIS definition

Use scikit-learn logistic regression with L2 regularization, C=1.0, solver=`lbfgs`, `max_iter=2000`, and `tol=1e-4`. For Dry Bean use multinomial multiclass logistic regression; for Rice and Wine Quality use binary logistic regression. Freeze the scikit-learn version in the manifest. No hyperparameter search is allowed in this study.

Define class-balanced log loss for a dataset with K classes and n_c observations in class c as

`L = -(1/K) * sum_c [(1/n_c) * sum_{i:y_i=c} log(p_i,c)]`.

Before taking logs, clip predicted class probabilities to [1e-15, 1] and renormalize each row to sum to one. Coalition value on development data is v(S) = -L_dev(S), so larger values are better. Apply this exact score implementation to every coalition and arm.

For each split, fit all 16 coalition models on the same training rows. Compute exact finite-set Möbius/FLIS dividends. For each unordered pair i<j, the second-order dividend is

`I_ij = v({i,j}) - v({i}) - v({j}) + v(empty)`.

This is the exact second-order Möbius coefficient for the pair. It is not a causal interaction and does not by itself imply that the pair model has the best development or test loss.

FLIS selects the pair with the largest strictly positive I_ij. If no pair has a strictly positive dividend, select no pair and make the FLIS arm identical to the additive model. Break exact ties by ascending candidate indices. Do not add an unprespecified tolerance or change this rule after seeing outcomes.

## 7. Prespecified arms

All arms use the same train rows, preprocessing, logistic-regression settings, and main-effect columns. Every two-feature arm adds exactly two standardized columns and therefore the same number of model coefficients.

1. **FLIS pair:** the pair selected by the largest positive exact second-order dividend; otherwise no pair.
2. **Best-development pair:** among the six two-relation coalition models, select the pair with the lowest development class-balanced log loss, but select no pair if none strictly improves on the additive model's development loss. Break ties by ascending candidate indices. This is the direct-selection baseline needed to test whether FLIS adds value beyond simply choosing the best pair on development data.
3. **Greedy singleton pair:** rank the four relations by singleton development improvement v({i})-v(empty), select the top two only if both improvements are strictly positive; otherwise select no pair. Break ties by ascending candidate indices.
4. **Random pair:** uniformly select one of the six pairs using the arm-specific deterministic RNG stream.
5. **Shuffled-FLIS:** permute the six pairwise dividend scores across the six pair identities using the arm-specific deterministic RNG stream, then apply the same strictly-positive maximum rule and tie-break. This preserves the observed score multiset while breaking its relation-to-score assignment.
6. **Capacity-matched non-relational control:** select two distinct original main-effect predictors with the largest class-balanced one-way eta-squared association with the development labels. For predictor j, compute class means μ_cj, their unweighted mean μ_bar_j, between-class term B_j=(1/K) sum_c (μ_cj-μ_bar_j)^2, and total term T_j=(1/K) sum_c [(1/n_c) sum_{i:y_i=c}(z_ij-μ_bar_j)^2]. Rank by eta²_j=B_j/T_j; if T_j=0, define eta²_j=0. Ties use original predictor order. Add the standardized square features z_j² for the selected two predictors. This is a development-selected nonlinear but non-relational control.
7. **Additive baseline:** no added columns.
8. **All-relations reference:** add all four relation columns. This is a higher-capacity descriptive reference, not a matched comparator.

The primary contrast remains FLIS pair versus additive baseline. The key specificity comparisons are FLIS versus shuffled-FLIS and FLIS versus best-development pair. Greedy, random, non-relational, and all-relations results are secondary and must all be reported. If FLIS selects no pair, retain its zero-effect result.

## 8. Outcomes and decision summary

Primary outcome: class-balanced test log loss. Report for every dataset and seed the test loss of every arm and paired differences for FLIS-minus-additive, FLIS-minus-shuffled-FLIS, and FLIS-minus-best-development-pair.

Secondary outcomes: balanced accuracy, macro-F1, multiclass Brier score, pairwise selection frequencies, no-positive-dividend rate, and convergence/non-evaluable counts. Do not select a primary result based on secondary metrics.

The investigator-selected practical target is a grand mean FLIS-minus-additive reduction of at least 0.01 log-loss units (grand mean <= -0.01), with no dataset-level mean worse than +0.01. This margin is not externally validated. Treat it as a prespecified decision threshold, not as a population-level significance test.

Report per-dataset mean, standard deviation, median, minimum, maximum, and descriptive 95% t interval across the 20 repeated splits. Label these intervals as conditional repeated-split variability summaries, not population confidence intervals. Report the equal-dataset-weighted grand mean and the three dataset means; do not use a three-cluster bootstrap as inferential evidence. No pooled 60-row inferential test, post-hoc subgroup analysis, or threshold changes.

A result meeting the practical target is only a positive signal for this narrow learner/data setup. It does not establish general FLIS efficacy.

## 9. Convergence, failure, and stopping rules

If any coalition or arm fails to converge for a split, mark that split non-evaluable for **all** arms and preserve the failure log. Do not selectively rerun only the failing arm. Report the number and identity of non-evaluable splits. If any class is absent from a partition, any required feature/product has zero training variance, or any schema/hash check fails, stop before test access and issue a protocol amendment.

Before test partitions are opened, commit:
- this protocol at the frozen version;
- exact source artifact hashes and retrieval metadata;
- raw-to-canonical schema mappings and row/column counts;
- deterministic split indices and hashes;
- dependency/environment lock and source revision;
- code, focused tests, machine-readable configuration, and analysis script.

The benchmark must preserve per-row test predictions after authorized test access, split-level metrics, all 16 development coalition values, exact dividends, selected pairs, convergence flags, and an immutable JSON summary. Keep development and test outputs clearly separated.

After any test labels have been accessed, a code or protocol change that could affect outcomes creates a new study version and requires a fresh untouched test source. Never relabel previously accessed test data as unseen.

## 10. Claims this study cannot support

Even a positive result would support only the specified three sources, fixed candidate relations, logistic learner, and split protocol. It would not establish:
- general FLIS validity for arbitrary models or neural networks;
- causal effects or mechanistic truth of feature relationships;
- few-shot future-task transfer, knowledge retention, or general intelligence;
- superiority to all non-relational methods;
- mathematical novelty of FLIS or RID.

## 11. Status and next gate

This file is a design draft, **not a completed preregistration**. The next gate is implementation review, exact raw schema verification, frozen archive hashes, and deterministic split hashes. Only after those artifacts and tests are committed may the study be labeled preregistered. Test partitions remain unopened until that gate is satisfied.

## References

- UCI Machine Learning Repository, Dry Bean (ID 602), DOI: 10.24432/C50S4B. https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset
- UCI Machine Learning Repository, Rice (ID 545), DOI: 10.24432/C5MW4Z. https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik
- UCI Machine Learning Repository, Wine Quality (ID 186), DOI: 10.24432/C56S3T. https://archive.ics.uci.edu/dataset/186/wine%2Bquality
