# Experiments and evidence

## Corrected synthetic v2 benchmark
The corrected simulator uses matched discovery, validation, and query samples from the target-task distribution, including shifted scenarios. Policies receive noisy observable samples; hidden simulator damage and cost parameters are used for final scoring only. The benchmark is exploratory and synthetic.

The recorded corrected run used 100 seeds across seven scenarios and completed 4,900 policy evaluations. A separate neural run used 100 training seeds, 40 validation seeds, 100 test seeds, and 100 epochs. A smaller neural smoke run checked execution.

## What the results show
The supplied neural summary shows substantial abstention in several stable/noisy scenarios. In the major-shift scenario, greedy and risk-adjusted-single baselines achieved higher mean utility and full coverage than the RID neural policy, which admitted only a small fraction of candidates. In partial shift, the neural policy was also highly conservative. These results do not support a claim that the neural policy is superior.

Zero observed harmful admissions in a small admitted sample is not proof of zero risk. Report numerator, denominator, and a confidence interval for every admission-risk metric.

## Important methodological limitations
1. **Privileged synthetic training labels:** the current neural benchmark labels training/early-stopping episodes using those episodes' query outcomes and hidden simulator damage/cost parameters. Test query outcomes are scoring-only. This is a simulator-oracle experiment, not an observable-only deployment training regime.
2. **Uncalibrated model uncertainty:** predicted sigma is a ranking penalty, not a calibrated confidence interval.
3. **Unequal safety constraints:** greedy and risk-adjusted-single baselines do not use the same formal retention-budget gate as RID policies.
4. **Missing retention violation summary:** harmful admission (net utility <= 0 conditional on admission) is not the same as violating the retention budget.
5. **Low coverage:** mean utility with near-zero admission should be accompanied by coverage and risk-coverage curves.
6. **No tuning on test:** calibration sweeps and threshold selection must use development/validation data; final test seeds must remain untouched.

## Required next experiments
- Add an observable-only training target derived solely from permitted discovery/validation observations or historical training episodes, without hidden simulator parameters or current episode query labels.
- Compare oracle-supervised and observable-only training as separate arms.
- Apply the same retention gate to greedy and risk-adjusted candidate selectors.
- Report utility, uncertainty, coverage, harmful admissions, retention-budget violation rate, and paired differences.
- Run a predeclared calibration sweep over validation sample sizes (for example 80, 250, 500, 1,000) and risk levels.
- Use independent task seeds and publish raw CSV/JSON, configuration, source revision, and environment details.

Until these experiments are run and independently reviewed, v2 should be described as a research candidate with mixed synthetic results and unresolved calibration questions—not as a validated improvement over established methods.
