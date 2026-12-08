# S1 confirmatory feasibility screen — 2026-12-08

**Status:** preliminary design sensitivity only; not a preregistration or power certificate.

## Inputs

The corrected development artifact gives learned RID minus the matched adapter mean +0.00404 and across-task standard deviation 0.012338 across 30 development assay tasks. The reserved confirmatory split contains 31 assay identities. Positive differences favor the adapter. The current point estimate is therefore not favorable to learned RID.

## Independent-task screening calculation

As a deliberately simplified screen, treat the 30 development task means as an estimate of the standard deviation of independent future task effects (s = 0.012338), use a one-sided t test at alpha = 0.05, and hypothetically set a non-inferiority/superiority boundary at −0.010 query-loss units. Under this approximation, for n = 31 tasks:

| Assumed true RID-minus-control effect | Approximate power to show mean below −0.010 |
|---:|---:|
| −0.010 | 5% |
| −0.015 | 71% |
| −0.020 | 99.7% |

The corresponding normal-approximation sample-size screen for 80% power is about 39 independent tasks to distinguish a true effect of −0.015 from a −0.010 boundary (a 0.005-unit gap); about 18 tasks for a −0.0175 true effect (0.0075-unit gap); and about 10 tasks for a −0.020 true effect (0.010-unit gap).

## Why this does not authorize confirmatory access

- The −0.010 boundary is illustrative only; no practical margin has been approved or frozen.
- The calculation treats task means as independent and does not model crossed scaffold dependence, missingness, task heterogeneity, seed variation, or multiplicity.
- The 30 development tasks may not represent the 31 reserved tasks.
- The crossed task/scaffold/class bootstrap needs simulation calibration under realistic dependence and missingness before it can support a confirmatory claim.
- The learned-RID development point estimate is +0.00404, not a hypothesized benefit of −0.015 or −0.020.

## Decision

This screen suggests the 31-task split could detect a large benefit, but may be underpowered for a modest benefit near a −0.010 boundary. It does not establish impossibility, equivalence, or confirmatory adequacy. Keep the 31 reserved task identities unopened until the endpoint, practical margins, dependence model, calibration, and exact analysis are frozen. If a −0.010 practical boundary is ultimately selected and the target effect is only −0.015, consider obtaining additional independent tasks rather than relying on an underpowered 31-task design.
