# Initial RID synthetic benchmark report (pre-multiplicity correction)

## Run identity and scope

- Benchmark: RID synthetic future-task policy benchmark.
- Verified GitHub Actions run: [47611273853](https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47611273853).
- Automated tests: 22 passed.
- Benchmark: 840 policy evaluations completed; CSV and JSON outputs uploaded as the `rid-benchmark-results` workflow artifact.
- Scenario families: 7.
- Policies: 6.
- Independent seeds per scenario: 20.
- Total policy evaluations: 840 (7 × 20 × 6).
- Task protocol: common generated world and support/query samples within each scenario/seed; query tasks were not used to select policies.
- This is a synthetic simulator, not a trained-model or real-world framework comparison.

## Equal-weight descriptive averages across the seven scenarios

| Policy | Mean future gain | Mean old-task damage | Mean net utility | False-admission rate | Mean selected changes |
|---|---:|---:|---:|---:|---:|
| No-change | 0.0000 | 0.0000 | 0.0000 | 0.0% | 0.000 |
| Random | 0.1937 | 0.2981 | -0.1079 | 40.0% | 1.850 |
| Greedy | 0.0871 | 0.1709 | -0.0863 | 44.3% | 1.000 |
| Gradient proxy | 0.1766 | 0.1542 | 0.0150 | 44.3% | 1.000 |
| FLIS | 0.1496 | 0.3286 | -0.1872 | 42.1% | 2.000 |
| RID conservative proxy | 0.0022 | 0.0012 | 0.0002 | 0.0% | 0.014 |

These are arithmetic averages of the seven scenario-level means, not pooled task-level estimates and not inferential comparisons. This report records the first successful benchmark before the subsequent Bonferroni correction for candidate selection; use the newest GitHub Actions artifact for current results.

## Main observations

1. The conservative RID proxy almost always abstained. Its mean number of selected changes was 0.014 per run; this is a strong caution signal about its current power, not evidence that the policy is optimal.
2. The conservative proxy had zero observed false admissions in this finite synthetic run, but it achieved that largely by making almost no changes. Zero observed false admissions does not establish a zero population risk.
3. FLIS selected pairs in every run and incurred the highest average old-task damage in this generator. Interaction information alone is not a retention policy.
4. The gradient proxy had the highest average net utility among changing baselines, but its false-admission rate was 44.3%; the mean is strongly affected by shifted scenarios.
5. Under major shift, all change-making baselines had positive mean future gain; under Gaussian, heavy-tailed, skewed and noisy scenarios, most change-making baselines had negative mean net utility.
6. No-change is a necessary baseline: it preserves old-task performance but cannot exploit genuine shifts.

## Limitations and required next experiments

- The task generator and intervention effects are synthetic and intentionally simple.
- The conservative policy uses a normal-approximation lower bound and known synthetic retention costs; a real system must estimate retention damage from independent old-task validation data.
- The benchmark's task distributions include feature shifts but do not cover broad real-world non-stationarity.
- The false-admission metric uses realized query mean gain within each run; it is not a calibrated statistical type-I error estimate.
- Equal-weight scenario averages can hide scenario-specific reversals. Always inspect the full per-scenario table in the run artifact.
- No paired confidence intervals, multiple-comparison correction, or independent test generator have yet been added.
- These results do not show that RID outperforms existing AI systems.

## Decision

The initial benchmark is useful as a diagnostic: the current conservative gate is too inactive in most scenarios, while aggressive policies incur retention damage and false admissions. The next iteration should tune and validate a nontrivial abstention policy using a development generator, then freeze it and evaluate on an independently generated test suite. Do not tune against this report and then reuse the same seeds as a final test set.
