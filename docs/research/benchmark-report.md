# RID synthetic benchmark report

## Verified execution

- GitHub Actions run: [47611641276](https://github.com/abeezfaulad/recursive-intelligence-development/actions/runs/47611433364)
- Automated tests: **30 passed**.
- Benchmark: **840 policy evaluations completed** (7 scenarios × 20 seeds × 6 policies).
- Outputs: `runs.csv`, `summary.csv`, and `results.json` uploaded as the `rid-benchmark-results` artifact (artifact ID 15971373100).
- Reproducibility: fixed deterministic seed streams; policies share the same generated world and support/query tasks within each scenario/seed.

## Policies

No-change, random, greedy, gradient proxy, FLIS, and RID conservative proxy.

The RID conservative proxy selects one candidate on a discovery split, then validates that preselected candidate on an untouched validation split. It uses a normal-approximation lower bound and known synthetic retention costs. It is not the full RID framework.

## Scenario families

Gaussian, heavy-tailed, skewed, correlated, increased noise, partial shift, and major shift.

## Equal-weight descriptive averages across the seven scenario means

| Policy | Mean future gain | Mean old-task damage | Mean net utility | False-admission rate | Mean selected changes |
|---|---:|---:|---:|---:|---:|
| No-change | 0.0000 | 0.0000 | 0.0000 | 0.0% | 0.000 |
| Random | 0.1937 | 0.2981 | -0.1079 | 40.0% | 1.850 |
| Greedy | 0.0871 | 0.1709 | -0.0863 | 44.3% | 1.000 |
| Gradient proxy | 0.1766 | 0.1542 | 0.0150 | 44.3% | 1.000 |
| FLIS | 0.1496 | 0.3286 | -0.1872 | 42.1% | 2.000 |
| RID conservative proxy | -0.0005 | 0.0006 | -0.0017 | 1.43% | 0.014 |

These are arithmetic averages of seven scenario-level means, not pooled task-level estimates or inferential comparisons.

## Interpretation

1. **The current conservative policy is too inactive to be useful.** It changed structure in only about 1.4% of runs on average. Its low false-admission rate is largely achieved by abstaining.
2. **It did not beat no-change on average net utility.** Its mean net utility was -0.0017 versus 0 for no-change. This is a negative result and must not be hidden.
3. **Aggressive policies frequently damaged retention.** FLIS selected pairs in every run and had the highest average old-task damage in this generator. FLIS interaction analysis is not, by itself, a safe selection policy.
4. **The gradient proxy had the best mean net utility among change-making baselines** (+0.0150), but its false-admission rate was 44.3%. This is not a robust or validated policy.
5. The major-shift scenario shows that future distribution changes can create gains for actions that were not predictable from the original support distribution. An agent cannot reliably optimize for an unknown shift without assumptions, side information, or a shift-detection mechanism.

## Limitations

- The task generator and intervention effects are synthetic and intentionally simple.
- The task distribution shifts are feature mean shifts, not a broad representation of real-world non-stationarity.
- The benchmark's false-admission metric is based on realized query mean gain within each run; it is not a calibrated population type-I error estimate.
- Normal-approximation bounds can be miscalibrated for small, heavy-tailed, or dependent samples.
- The retention cost is known in the simulator. A real system must estimate it using independent old-task validation data.
- The gradient proxy is a linear response baseline, not autodiff through a trained neural model.
- The benchmark does not compare RID with foundation models or established AI frameworks.
- No claim of superiority or production readiness follows from these results.

## Required next experiment

The conservative policy needs a principled way to improve power without increasing false admissions: for example, explicit shift evidence, larger independent support/validation samples, and a pre-registered development/test split. Tune only on development generators, freeze the policy, then evaluate once on an independent test generator with paired uncertainty intervals. Until it beats no-change under that protocol, no performance claim is justified.
