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

## Remaining blockers

1. Download, checksum, and inspect the official annotation workbook and the historically compatible EPA release/crosswalk for the pinned MoleculeNet/DeepChem source.
2. Map all 617 task columns to source-version assay/component/endpoint identifiers; retain ambiguous and unmatched cases.
3. Independently review grouping and identify common-source/platform/cell-model/target dependencies that require merging clusters or using a higher-level unit.
4. Recompute the family split and support feasibility after the reviewed mapping; the present counts are provisional.
5. Estimate the paired-difference variance from development data only, then finalize a justified minimum detectable effect and power analysis.
6. Freeze one primary estimand and timestamp the protocol before any confirmatory query-label access.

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
