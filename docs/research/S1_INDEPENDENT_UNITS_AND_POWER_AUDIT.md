# S1 independent-unit and power sensitivity audit

**Status:** exploratory design audit; not a preregistration and not evidence of a treatment effect.
**Date:** 2026-12-09

## Frozen inputs and provenance

- MoleculeNet/DeepChem ToxCast source SHA-256: `02c8b96da666884a13746e4891fc10b4f81f51fa14e0060df1db7da0223b46c6`.
- Provisional task-to-family map SHA-256: `fe5439f58d35ec36b50659d6d7bbc787b4501fa516bcfa36d3366b6166635815`.
- Grouped preflight workflow: [48236135897](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48236135897).
- Downloaded preflight artifact manifest SHA-256: `88c40072a1b751dba76dd2f1def42c82275c638f58c40ae0b46cd6f20574f54b`.
- Manifest artifact ZIP SHA-256: `e234ccdd5db259a3a392272c9122c45289444a943f08d8eea548b798a280f9f0`.

The calculations below use only task/group allocation metadata. No confirmatory query labels or outcomes were read.

## Provisional family allocation

| Partition | Tasks | Provisional groups | Singleton groups | Multi-task groups |
|---|---:|---:|---:|---:|
| Meta-training | 332 | 189 | 115 | 74 |
| Development | 137 | 94 | 60 | 34 |
| Confirmatory | 148 | 95 | 54 | 41 |
| Total | 617 | 378 | 229 | 149 |

Confirmatory family-size distribution:

| Tasks in group | Number of groups |
|---:|---:|
| 1 | 54 |
| 2 | 34 |
| 3 | 4 |
| 4 | 2 |
| 6 | 1 |

Thus the provisional confirmatory partition has 95 candidate resampling clusters, but 54 are single-task groups and 41 contain multiple tasks. This does **not** prove 95 independent biological units. Name-based normalization can split or combine assays incorrectly; common source, platform, cell model, target, endpoint, and laboratory effects may induce dependence across groups.

## Unequal cluster-size sensitivity

For the confirmatory task counts, cluster sizes (m_j) satisfy:

- (sum_j m_j = 148)
- (sum_j m_j^2 = 294)
- (sum_j m_j^2 / sum_j m_j = 1.986486)

For an illustrative exchangeable within-cluster intraclass correlation (ho), the conventional unequal-cluster design effect is

[
DE(ho)=1+holeft(rac{sum_j m_j^2}{sum_j m_j}-1ight),
qquad n_{eff}(ho)=148/DE(ho).
]

| Assumed ICC (ho) | Design effect | Approximate effective task count |
|---:|---:|---:|
| 0.00 | 1.000 | 148.0 |
| 0.05 | 1.049 | 141.0 |
| 0.10 | 1.099 | 134.7 |
| 0.20 | 1.197 | 123.6 |
| 0.30 | 1.296 | 114.2 |
| 0.50 | 1.493 | 99.1 |
| 1.00 | 1.986 | 74.5 |

These are sensitivity calculations, not an estimated ICC and not a substitute for defining the independent unit. The table illustrates why treating all 148 task columns as independent is unjustified.

## Approximate paired-cluster power sensitivity

As a planning diagnostic only, consider a two-sided paired mean test at (alpha=0.05), using (n=95) genuinely independent family-level paired differences and a standardized effect (d) measured in units of the standard deviation of those paired differences. Noncentral-(t) calculations give:

| Assumed standardized effect (d) | Approx. power at 95 clusters | Approx. clusters needed for 80% power |
|---:|---:|---:|
| 0.20 | 0.488 | 199 |
| 0.25 | 0.674 | 128 |
| 0.30 | 0.825 | 90 |
| 0.40 | 0.971 | 52 |
| 0.50 | 0.998 | 34 |

This table is deliberately assumption-driven. It does not establish that the provisional 95 groups are independent, and it does not estimate the expected effect or variance from confirmatory outcomes. The standardized effect scenarios are not claims about RID performance. The calculation also omits uncertainty in the cluster mapping, missingness, multiplicity, and any reduction in usable clusters after independent review.

## Development-only variance pilot (workflow #645)

A larger development-only pilot was run after the 10-task smoke:

- Workflow: [#645](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48247227139)
- Artifact ID: `16257960415`
- Artifact ZIP SHA-256: `2d4f308a0e7b7cb60d5949913520e6b0b1a0aff68432c2eea24563916aef197e`
- Development output SHA-256: `360f413c9bf4f9c6a9516eec6bd347637af4f0661c2385949e770bde23b19b5d`
- Manifest SHA-256: `88c40072a1b751dba76dd2f1def42c82275c638f58c40ae0b46cd6f20574f54b`
- 60 development tasks, 39 provisional groups (20 singleton, 17 doubleton, 2 triple groups).
- Three seeds (2026, 2027, 2028), averaged within task; 3 epochs; 512 training graphs; hidden width 64; batch size 64.
- Confirmatory query labels accessed: false; primary parameter match passed.

For the candidate primary contrast (learned RID relational GINE minus learned matched adapter control), after averaging seeds within task and tasks within each provisional family:

- Equal-family-weighted mean: (-0.00006969) class-balanced query log-loss units.
- Sample standard deviation of family means: (0.00394202).
- Standard error: (0.00063123).
- Descriptive family bootstrap 95% interval: ([-0.00123060,; +0.00119438]), which includes zero.

Illustrative raw-effect power sensitivity using this development-only family SD, a two-sided paired (t)-test with (alpha=0.05), and 39 provisional clusters:

| Assumed absolute raw improvement (delta) | Standardized effect (delta/s) | Approx. power at 39 clusters | Approx. clusters for 80% power |
|---:|---:|---:|---:|
| 0.0005 | 0.127 | 0.121 | 490 |
| 0.0010 | 0.254 | 0.339 | 124 |
| 0.0020 | 0.507 | 0.870 | 33 |
| 0.0030 | 0.761 | 0.996 | 16 |

The (delta) values are illustrative scenarios, not selected practical-effect thresholds. This pilot's 512-graph/3-epoch training budget is deliberately reduced, and its 39 clusters are still name-based. Therefore this variance estimate is a planning input only, not a formal power analysis or evidence of RID benefit. A final power analysis must use the independently reviewed unit hierarchy, the final development-only training configuration, and a scientifically justified (delta).

## Candidate estimand choices that must be distinguished

For each task (t), the runner forms a paired difference in class-balanced query log loss:

[
Delta_t = L_{t,mathrm{candidate}}-L_{t,mathrm{control}}.
]

Negative values favor the candidate.

Two different population summaries answer different questions:

1. **Task-weighted estimand:** average (Delta_t) across assay tasks. Larger families contribute more because they contain more task columns.
2. **Equal-family-weighted estimand:** first average (Delta_t) within each validated family, then average family means equally. Each independent family contributes one unit.

The revised development runner reports both. Its family-cluster bootstrap interval targets the equal-family-weighted estimand by resampling family means, not by pooling all task observations inside sampled clusters. The task-weighted point estimate remains separately reported. This is a methodological clarification; the primary estimand must still be frozen in the protocol before confirmatory access.

## Proposed inferential plan (not yet frozen)

- Unit of resampling: independently reviewed assay family or higher-level cluster, not individual task columns.
- Primary candidate contrast under consideration: learned RID relational GINE versus learned parameter-matched adapter control.
- Primary metric under consideration: paired class-balanced query log loss; lower is better.
- Report task-weighted and equal-family-weighted estimates, but select exactly one as primary before preregistration.
- Average seed replicates within task before inferential aggregation; seeds are not independent experimental units.
- Use cluster-level uncertainty; compare percentile cluster bootstrap with a small-sample robust alternative after the independent unit is defined.
- Keep fixed RID versus plain GINE, learned RID versus plain GINE, and fixed RID versus matched non-relational control as secondary contrasts. Apply a predeclared multiplicity procedure to secondary claims.
- No interim efficacy looks, no confirmatory tuning, and no selective reruns.
- Freeze exclusions, missing-label rules, practical effect threshold, confidence level, stopping rule, and report format before opening confirmatory query labels.

## Current remaining blockers

1. Obtain independent scientific review of AID as the primary confirmatory cluster unit, including the remaining shared source and target-family dependencies.
2. Complete the development-only pilot on the AID split and estimate variance at the AID cluster level.
3. Replace the old 39-provisional-family power analysis with a power analysis based on the AID-level development pilot.
4. Freeze the primary estimand, effect threshold or estimation-only decision rule, confidence level, model settings, seeds, stopping rule, and exclusion rules.
5. Run the confirmatory evaluation once, after the protocol freeze, and publish the complete result including null or adverse outcomes.

The historical v2 source retrieval, exact 617-task crosswalk, AID/ACID/target-family split sensitivities, and AID-level blind support preflight are now complete. The former historical-source and task-name-grouping blockers are superseded.



## Historical EPA v2 hierarchy and candidate AID split — 2026-12-09

The official October 2015 EPA `invitrodb_v2` archive was retrieved and checksum-verified. The historical `Assay_Summary_151020.csv` and `hitc_Matrix_151020.csv` provide a nested hierarchy of endpoint (`aeid`), component (`acid`), assay (`aid`), and assay source (`asid`) identifiers.

The exact crosswalk maps all 617 DeepChem task names to 617 unique v2 AEIDs and to all 617 original hit-call matrix columns. There are no unmatched, ambiguous, normalized, or duplicate endpoint identities.

Pinned artifacts:

- Split-audit workflow run: `48256701692`; artifact: `16261153053`; artifact SHA-256: `aa12a835104b6ed370e548b9c17f67f80f9f43bf89a704cbad0ab535ccd055a7`.
- Crosswalk CSV SHA-256: `049ece8bc0d18c46b1270851ec857ded73d71124d3cf702f4c88ab1ffe423409`.
- AID preflight manifest SHA-256: `ecbb2774112752b717d06fb23992839fb8a2609a11c24e0ba84b301e7469065e`.
- AID group-map file SHA-256: `08a6213808c36a4cf397de46e43dc2db916f21f2db315cd22952370d8ad3cfd8`.
- Canonical AID mapping SHA-256 recorded in the manifest: `9afd6d9af1e6aa7fc045f6d5f41f412fd6180de8ae64ae9fb5cb4c0b5ef61172`.
- Preflight implementation SHA-256: `83c62a75018ed6f90f969a64f5da180208e1bd040526f7aa6ed8432826725bb8`.

The old name-heuristic split allowed 18 AID groups to cross meta-training, development, and confirmatory roles, affecting 333 tasks. ACID-only grouping is also too fine: under the task-balanced ACID sensitivity, 41 AID groups cross roles, affecting 430 tasks. Therefore the AID level is the current primary candidate: all endpoint components belonging to the same assay are held in one role.

The new deterministic allocator uses largest-group-first placement with SHA-256 tie-breaks to balance task counts while keeping each group intact. Its fixed proportions are 50% meta-training, 25% development, and 25% confirmatory. The AID split contains 219 assay groups:

| Partition | AID groups | Tasks | Five-shot support feasible |
|---|---:|---:|---:|
| Meta-training | 109 | 308 | — |
| Development | 55 | 154 | 154/154 |
| Confirmatory | 55 | 155 | 155/155 |

The confirmatory support sets contain five positives and five negatives drawn from distinct training scaffold groups. The preflight required at least 80 feasible confirmatory tasks and all 155 passed. It records `confirmatory_query_label_values_parsed: false`; development query and validation labels were also not parsed during preflight. The manifest status remains `preflight_passed_task_family_grouped_not_preregistered`, not a protocol freeze or scientific pass.

Hierarchy sensitivities:

- ACID-level: 511 groups; 256/127/128 groups and 309/154/154 tasks across meta-training/development/confirmatory. It is rejected as the primary split because the same AID can cross roles.
- ASID/source-level: 12 groups, below the preflight's 20-group minimum; not used for confirmatory inference.
- Intended target family: 23 groups, only 4 confirmatory groups. This is too coarse for the primary confirmatory estimate.
- Intended target subfamily: 93 groups, with 22 confirmatory groups. Retain as a strict biological-family sensitivity, not the primary test.

The AID split still shares 8 of 12 assay sources and 22 of 23 target families across partitions. Thus the current claim scope is transfer to unseen assay identities within a partially shared source/target-family landscape. It does not establish transfer to unseen assay sources or unseen biological target families. An independent reviewer must decide whether AID is an adequate independent unit for this narrower claim.

The old power calculations based on 39 provisional name-based groups are superseded. Recompute power only after the AID-level development pilot; do not open confirmatory query labels until the protocol and independent-unit decision are frozen.



## Full-budget AID development pilot and power analysis — 2026-12-09

The AID-level development pilot completed successfully in workflow run `48257976146` (artifact `16260784159`, digest `b55aff105788c84e5e83f6ca2b6ed0acc38c7dabd8baf693c0c512ddb9e7e1a9`). It used five seeds (2026–2030), five epochs, batch size 128, hidden width 64, CPU execution, and the full 6,509-compound training partition (no training-graph cap). Exact primary parameter matching passed.

The development loader retained 133 of 154 development tasks across 44 AID clusters. The other 21 tasks were excluded by the pre-specified query-feasibility rule: 16 failed validation-query feasibility, 4 failed discovery-query feasibility, and 1 failed both. All 154 still had feasible 5-positive/5-negative support sets. The confirmatory support preflight remains 155/155; confirmatory query labels have not been accessed.

Primary development contrast: learned RID minus matched adapter control (positive means higher/worse query loss for RID):

- Equal-AID-weighted mean: +0.00083143.
- Task-weighted mean: +0.00170407.
- 95% AID-cluster bootstrap interval from the runner (2,000 resamples): [−0.00241921, +0.00391158].
- Independent 10,000-resample AID bootstrap interval: [−0.00261595, +0.00395633].
- AID-cluster t interval: [−0.00255838, +0.00422124].
- AID clusters favouring RID: 36.4%; tasks favouring RID: 46.6%.

The low-budget three-seed/512-graph pilot had a negative point estimate, but the full-budget five-seed/full-training run moved the primary estimate slightly against RID. The low-budget result is therefore superseded for power planning. The full-budget interval includes zero; this is not evidence of an advantage or a definitive disadvantage.

The full development power analysis was generated in workflow run `48258892163` (artifact `16262001580`, digest `a88dd7c4f7dc44c0fdad3804b44cdab13a816f8e6f7cea28574185777c531a1e`). The power output SHA-256 is `8f9a525e15284d9dc1c9d21f5ba6f93f9c0580d72a75aa5f03af2d00f1a75ad3`. It uses 44 development AID means to estimate a cluster SD of 0.01114967 and SE 0.00168088. With 55 confirmatory AID clusters and two-sided alpha 0.05:

| Absolute effect in class-balanced query loss | Power at 55 confirmatory AIDs | Approx. AIDs required for 80% power |
|---:|---:|---:|
| 0.001 | 0.100 | 978 |
| 0.002 | 0.257 | 246 |
| 0.003 | 0.500 | 111 |
| 0.004 | 0.743 | 63 |
| 0.005 | 0.904 | 41 |

The 80%-power minimum detectable absolute effect at 55 AIDs is 0.00428874. The observed development effect magnitude (about 0.00083) is far smaller. At an effect magnitude of 0.002, the current confirmatory design has only about 26% power; approximately 246 independent AIDs would be required under the pilot variance estimate, more than the 219 AIDs available in this dataset. This dataset cannot deliver a well-powered confirmatory superiority test for an effect of that size while retaining meta-training and development partitions.

Alternative development aggregation sensitivities all have intervals containing zero:

| Cluster unit | Clusters | Equal-cluster mean | 95% bootstrap interval |
|---|---:|---:|---:|
| AID | 44 | +0.000831 | [−0.002630, +0.003913] |
| Assay source (ASID) | 8 | +0.000195 | [−0.002369, +0.002418] |
| Intended target family | 21 | +0.001087 | [−0.002489, +0.004499] |
| Intended target subfamily | 42 | +0.001150 | [−0.001876, +0.004067] |
| Source × target family | 32 | +0.000648 | [−0.002356, +0.003608] |

These are sensitivity summaries, not interchangeable primary estimands. Source and target-family clusters are few and remain shared across partitions. The result direction is consistently non-negative for learned RID across these aggregations, but every interval includes zero.

**Design consequence:** the current 55-AID confirmatory split is suitable for a one-time estimation exercise, but it is underpowered for small effects around 0.002. Do not label a null result as proof of equivalence. Either add a second independently sourced dataset before claiming a powered superiority test, or freeze S1 as an estimation-focused study with an explicit inconclusive outcome category. No confirmatory query labels were used for this power analysis.


## Reproducibility

## Reproducible analysis script

The allocation-only calculations can be regenerated from the preflight manifest without loading labels:

```bash
python scripts/s1_cluster_power_sensitivity.py \
  --manifest path/to/manifest.json \
  --output s1-cluster-power-sensitivity.json
```

The script uses the manifest's `task_to_group` and `task_identity_roles` fields only. It reports the partition cluster-size distributions, unequal-cluster design-effect sensitivity, and paired noncentral-(t) planning scenarios. It requires SciPy for the noncentral-(t) calculations. The synthetic-manifest regression test passed in validation workflow #644.

The family-size and power arithmetic is reproducible from the downloaded grouped preflight manifest and the formulas above. No model outcomes or confirmatory labels are used. The manifest and artifact hashes above identify the exact allocation artifact used for these calculations.
