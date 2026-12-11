# Confirmatory future-task benefit protocol

**Status:** protocol specification only — not preregistered, not powered, and not executed.  
**Claim boundary:** this protocol does not establish RID benefit. No dataset, effect size, margin, sample size, or confirmatory result is invented here.

## 1. Primary hypothesis and estimand

Choose exactly one primary comparator before confirmatory access. For each independent task cluster i, run RID and the comparator on the same support/query split, initialisation policy, and paired random seeds. Define:

\[
D_i = L_i(\text{primary comparator}) - L_i(\text{RID}).
\]

Positive D_i favors RID. The primary estimand is the equal-cluster mean:

\[
\mu_D = \mathbb{E}_{i\sim P_F}[D_i],
\]

where P_F is the declared population of eligible future-task clusters. Equal-cluster weighting is the default because the independent sampling unit is the cluster.

The confirmatory hypotheses are H0: mu_D <= delta_min versus H1: mu_D > delta_min, where delta_min > 0 is a minimum practically meaningful benefit fixed before test access. A merely positive point estimate is insufficient.

**Safety co-primary:** define old-task retention damage R_i relative to a frozen reference and a domain-justified non-inferiority margin epsilon_ret > 0. The multiplicity-adjusted upper confidence bound for mean retention damage must be below epsilon_ret. Query benefit without passing retention is not a safe-improvement result.

## 2. Independent unit and data eligibility

The independent unit must be the highest defensible source/task cluster, such as source, scaffold family, entity family, institution, subject, or temporal block. The choice must follow the data-generating process, not the observed result.

- Aggregate graph/episode/seed outcomes within each cluster before primary inference.
- Multiple seeds within one cluster improve measurement precision but do not increase the independent cluster count.
- Keep cluster identity, cluster-size distribution, and every cluster-level paired outcome in immutable run artifacts.
- Audit exact and near duplicates, derived-source lineage, entity/task overlap, temporal leakage, public benchmark exposure, and prior RID development exposure.
- Confirm publisher, canonical citation, version, licence, terms, provenance, and redistribution constraints before using any dataset.

**Exclusions:** GOOD-PCBA/PCBA is retired and must not be downloaded, executed, packaged, or reused. OGB MolHIV is not approved as a confirmatory source. Historical ToxCast/S1 development and any previously inspected, reused, tuned-on, or ambiguously exposed tasks remain development-only unless an independent custodian certifies a genuinely untouched identity set. A new dataset name does not establish independence.

If lawful rights, untouched task identities, or defensible independent clusters cannot be established, stop at exploratory feasibility. Do not relabel it confirmatory.

## 3. Frozen policy and matched methods

Before confirmatory access, freeze and hash:

1. RID source commit, package version, environment lock, hardware/runtime configuration.
2. Candidate-generation rule, intervention grammar, FLIS settings, thresholds, confidence method, alpha schedule, retention reference, commit transform, and abstention behavior.
3. Learner architecture, initialisation, optimiser, support size, adaptation budget, stopping rule, and deterministic settings.
4. Structural executor and canonical before/after state hashes; candidate payloads must be executable operations, not labels only.
5. Episode generation, cluster mapping, preprocessing, split manifests, query evaluator, and analysis code.
6. Primary estimand, delta_min, epsilon_ret, confidence level, multiplicity family, sample size, exclusions, missing-run policy, and stopping rule.

Minimum method set:
- **RID:** frozen candidate policy and commit/abstention gate.
- **Primary comparator:** one preselected task-appropriate method with comparable tuning and compute.
- **No-change:** same learner and support data with structural edits disabled.
- **Random intervention:** seeded selection from the same eligible candidate pool.
- **Greedy intervention:** predeclared discovery-only greedy rule.
- **Strong established baseline(s):** only if selected before confirmatory access and included in the multiplicity plan.

All methods use the same ordered support examples, initialisation policy, eligible intervention pool where applicable, and compute budget. Search/evaluation overhead is part of compute and must be reported. Do not tune RID more extensively than comparators.

## 4. Split discipline and query firewall

Each episode has distinct roles: support, discovery, validation, query, and retention. Disjointness must be enforced at the highest relevant cluster identity, not just row IDs.

- Support is the only labelled data available to the learner for the declared few-shot adaptation.
- Discovery may rank candidate interventions but cannot access query labels.
- Validation is fresh and disjoint from discovery; it may accept/reject the already selected candidate but cannot be reused across adaptive rounds.
- Query labels are evaluation-only. They cannot influence candidate generation, ranking, hyperparameters, thresholds, early stopping, commit, exclusions, or analysis choices.
- Retention uses a frozen old-task panel and a fixed reference; it is not silently mixed with future-task discovery outcomes.

Prefer an independent data custodian to hold confirmatory query labels. Freeze the protocol, source manifests, code, environment, and analysis before release of confirmatory outcomes. If the team has already inspected confirmatory query outcomes, that source is no longer confirmatory.

The generic RID decision engine is not itself a graph editor or learner. The experiment must use a real executor that applies each candidate to a fresh copy of the same initial structure, records canonical hashes, adapts the learner, and proves callback-level query isolation. Passing synthetic gain/damage arrays tests the gate, not structural learning.

## 5. Sample size and statistical analysis

### 5.1 Distribution-free design bound

If each independent cluster-level paired difference is known to lie in [-1, 1], Hoeffding gives the one-sided lower bound:

L_D = mean(D) - sqrt(2 * log(1/alpha) / n)

with coverage at least 1 - alpha. To make this worst-case radius no larger than r, a sufficient design count is:

n >= 2 * log(1/alpha) / r^2

For M predeclared one-sided claims with Bonferroni control, replace alpha by alpha/M. This is a conservative radius guarantee, **not** a power calculation.

### 5.2 Power simulation

Before test access, use development-only nuisance estimates to simulate the full planned cluster design, including cluster sizes, paired covariance, missing/failed runs, seed aggregation, retention endpoint, and multiplicity correction. Evaluate type-I error, interval coverage, and power at delta_min over plausible effects and variance structures. Choose the cluster count to meet a predeclared power target (normally at least 80% or a stricter domain requirement). Archive simulation code, seeds, outputs, and assumptions.

If independent clusters are few, cluster sizes highly unequal, or dependence nested, do not rely on an ordinary row-level t-test or bootstrap. Select a justified cluster-level method and simulate its operating characteristics before freeze. Do not choose the inference method after seeing which method gives significance.

### 5.3 Primary analysis and multiplicity

- Compute one paired difference per independent cluster using D_i = comparator loss - RID loss.
- Estimate the equal-cluster mean and its predeclared one-sided lower confidence bound.
- Estimate retention damage and its one-sided upper confidence bound using the predeclared cluster-level procedure.
- Control familywise error across the two co-primary claims and every secondary confirmatory comparison using the predeclared method (e.g. Holm or Bonferroni).
- Report effect estimates, confidence intervals, raw cluster values, cluster count, cluster-size distribution, missingness, failures, abstention coverage, and all predeclared subgroup results.
- Report unconditional performance over all eligible tasks, including abstentions. Conditional performance among accepted tasks is secondary. An always-abstain policy cannot succeed.

No unplanned interim peeking or optional stopping. If sequential monitoring is required, preregister a valid sequential design and use fresh validation units with persisted alpha spending. Do not repeatedly inspect the confirmatory query set.

## 6. Confirmatory decision table

A positive conclusion requires all of the following:

1. Provenance/licensing and untouched holdout audit passes.
2. The frozen runner executes real interventions and passes query-firewall and matched-compute checks.
3. The multiplicity-adjusted lower confidence bound for mu_D is strictly greater than delta_min.
4. The multiplicity-adjusted upper confidence bound for retention damage is strictly below epsilon_ret.
5. RID has non-zero predeclared useful coverage and does not violate any family/domain harm ceiling.
6. The result survives predeclared missingness, failure, and sensitivity analyses.

| Result | Permitted conclusion |
|---|---|
| All gates pass | Evidence of practically meaningful benefit for this frozen policy and declared task population |
| Query benefit passes, retention fails | Benefit with unacceptable/uncertified retention harm; not safe improvement |
| Point estimate favors RID but lower bound does not clear delta_min | Inconclusive; no superiority claim |
| Data rights, independence, or query firewall fails | Invalid confirmatory study; exploratory only |
| RID abstains on all eligible tasks | No useful coverage; not a success |
| Independent replication fails | Initial result not robustly replicated; report discrepancy |

Even a successful single study does not prove universal superiority, recursive self-improvement, or novelty. Independent replication on a distinct lawful task family is required before broad generalisation claims.

## 7. Preregistration record — deliberately incomplete

Blank fields are blockers, not values to infer from the repository.

| Required field | Frozen value |
|---|---|
| Confirmatory dataset/source and canonical citation | **TBD — provenance and licence audit required** |
| Source version, terms, and redistribution status | **TBD** |
| Target future-task population P_F | **TBD** |
| Independent cluster definition and rationale | **TBD** |
| Prior-exposure/identity crosswalk and custodian | **TBD** |
| Primary comparator | **TBD** |
| Primary task metric and loss range | **TBD** |
| Minimum practical benefit delta_min | **TBD — owner must justify** |
| Retention damage metric and margin epsilon_ret | **TBD — domain owner must justify** |
| Confidence level and multiplicity family | **TBD** |
| Cluster count and power simulation | **TBD — cannot calculate without nuisance assumptions** |
| Support size, episode count, and seed policy | **TBD** |
| Intervention grammar and candidate budget | **TBD** |
| Compute budget and hardware | **TBD** |
| Exclusions, missingness, failures, stopping rule | **TBD** |
| Frozen code/environment/split hashes | **TBD — only after all choices** |
| Independent reviewer and custodian sign-off | **TBD** |

No entry has been preregistered or approved. Do not open a confirmatory query set while any required field remains unresolved.

## 8. Execution milestones and evidence labels

1. **Source audit:** lawful provenance, identity crosswalk, and untouched source certified.
2. **Engineering qualification:** real executor, immutable candidate hashes, split integrity, query firewall, matched controls, and compute accounting pass synthetic adversarial tests.
3. **Design simulation:** sample size, type-I error, coverage, and power validated using development-only data.
4. **Independent review:** protocol, code, and analysis plan reviewed before holdout access.
5. **Freeze:** archive commit, environment, source/split manifests, preregistration, and custodian attestation.
6. **Confirmatory execution:** run once under the frozen protocol and publish every outcome, including failures and abstentions.
7. **Replication:** independent team and distinct lawful task family reproduce the end-to-end result.

Evidence labels:
- **Protocol drafted:** design exists; no experiment implied.
- **Engineering-qualified:** synthetic contract tests pass; no learning benefit implied.
- **Preregistered:** all owner decisions and independent sign-offs are frozen before query access.
- **Confirmatory executed:** untouched data evaluated under the frozen plan.
- **Replicated:** independent reproduction completed.

**Current disposition:** protocol drafted only. No approved confirmatory dataset, completed power analysis, independent sign-off, or empirical RID future-task benefit is claimed.
