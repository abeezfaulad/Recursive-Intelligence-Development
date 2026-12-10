# RID confirmatory power-planning utility

This utility supports Priority 6 by turning development-only assumptions into transparent cluster-count planning estimates. It does not analyze confirmatory outcomes, approve a dataset, or establish that RID works.

## Independent unit

Count the highest defensible independent cluster (for example, scaffold, source, entity, institution, subject, or time block). Multiple seeds, examples, or tasks nested inside one cluster do not increase the independent sample size. Define and justify the cluster before examining confirmatory outcomes.

## Normal-approximation power

For paired cluster differences D_i = loss(comparator) - loss(RID), plan a one-sided test of H0: mean(D) <= delta_min against a prespecified alternative mean(D) = mu_1 > delta_min. With development-only SD estimate s:

    n ≈ ((z_(1-alpha) + z_(1-beta)) * s / (mu_1 - delta_min))^2

This is a normal approximation, not an exact small-sample t-test. Run sensitivity grids over plausible effects, SDs, cluster imbalance, missingness, and multiplicity before freezing the design.

## Distribution-free Hoeffding precision

For independent paired differences known to lie in [a,b], the one-sided Hoeffding radius is:

    r_n = (b-a) * sqrt(log(1/alpha) / (2n))

The reported sample count makes this radius no larger than the requested value. This is a confidence-bound precision calculation, not a power calculation. Use [-1,1] only if the metric and normalization genuinely guarantee those bounds.

## Usage

    python tools/rid_power_planner.py --effect 0.20 --margin 0.05 --sd 0.50 --alpha 0.025 --target-power 0.80 --hoeffding-radius 0.10

All numbers above are illustrative, not approved RID protocol decisions or nuisance estimates.

## Safeguards

- Estimate effect and variance only from development data disjoint from confirmatory query data.
- Prespecify comparator, metric direction, worthwhile margin, alpha allocation, retention margin, multiplicity, missingness, exclusions, and stopping.
- Use one paired difference per independent cluster for the primary analysis.
- Preserve failures, abstentions, and missing outcomes under the preregistered rule.
- Require independent source/provenance, identity, leakage, and query-isolation review.
- Do not use retired GOOD-PCBA/PCBA material or unapproved OGB MolHIV as confirmatory data.

## Validation

    python -m unittest discover -s tests -p 'test_rid_power_planner.py'

Tests cover arithmetic and input validation only. They do not validate assumptions, dependence, provenance, type-I error under clustering, or empirical RID benefit.
