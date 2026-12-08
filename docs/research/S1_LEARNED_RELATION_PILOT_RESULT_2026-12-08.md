# S1 learned-relation five-arm development pilot — 2026-12-08

**Decision: S1 remains ACTIVE. This pilot is complete as a software run, but it does not pass S1.**

Workflow: [RID S1 GOOD-PCBA Few-Shot Development Pilot #48108611967](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48108611967)  
Commit evaluated: `9e45f0141c62cbeb6cb2d67fcc61fdccda3f07fa1fc7ff360b6265e005f7fef8`  
Artifact: [development evidence ZIP](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48108611967/artifacts/16191024100)  
Job: `s1-development-pilot`, completed successfully.  
Run configuration: pinned GOOD-PCBA snapshot; 60 meta-training tasks; 30 development tasks; 31 reserved confirmatory task identities; three seeds (2026–2028); 50,000 training graphs; five encoder epochs; batch size 128; hidden width 64; CPU. Each task readout receives five positive and five negative support examples from ten distinct training scaffolds. Discovery and validation query scaffold groups are separated.

## Candidate arms

The run evaluated five arms:
1. plain bond-aware GINE;
2. parameter/head-width-matched non-relational quadratic control;
3. fixed latent-pair RID relational GINE;
4. learned eight-channel RID relation dictionary plus 28 pairwise products;
5. learned-RID matched rank-4 adapter control plus 36 quadratic features.

For arms 4 and 5, the learned relation projection and rank-4 adapter each add 512 parameters at width 64, and both expose 36 appended features. This is parameter-count/head-width matching only; it does not match FLOPs, optimization geometry, inductive bias, or runtime.

## Important distinction: the terminal summary's primary contrast

Code inspection after the run revealed that the top-level fields named `paired_validation_mean_rid_minus_matched_control` and `development_two_way_pigeonhole_bootstrap_not_confirmatory` aggregate **fixed-relation RID versus the earlier non-relational quadratic control**. They do **not** aggregate learned RID versus the learned rank-4 adapter control. The latter per-seed paired task and task/scaffold/class rows were generated and retained in the JSON result, but the old terminal summary did not compute a pooled estimate or interval for that contrast.

Therefore the following values must be attributed only to fixed RID versus the earlier quadratic control:

| Quantity | Result |
|---|---:|
| Mean paired difference | +0.0000314012 |
| SD across 30 task-level paired differences | 0.01197963 |
| 95% two-sided development bootstrap interval | [−0.00544046, +0.00876492] |
| One-sided 95% upper bound | +0.00684597 |
| Development tasks | 30 |
| Scaffold clusters | 4,749 |
| Observed task/scaffold/class cells | 92,699 |
| Bootstrap resamples | 2,000 |

Positive values mean fixed RID has higher/worse query loss than the quadratic control. This is inconclusive development evidence, not equivalence, not proof of no effect, and not a pass. It is a development-only bootstrap; its independent task/scaffold sampling assumptions and small number of task clusters require simulation-based calibration and sensitivity analysis.

**Learned RID versus matched adapter: not yet numerically reported in the terminal summary.** Do not reuse the fixed-RID estimate above as if it measured the learned-relation mechanism. A code correction is being made so the runner explicitly aggregates the learned-RID versus matched-adapter paired task effects, computes a separate crossed task/scaffold/class bootstrap, and exports the paired cell table. The corrected runner must be rerun before interpreting this central contrast.

## Data separation and integrity

The run log states that the official OOD-test file was not opened by the learner script and that official OOD-test values were not inspected for feasibility or used for model/hyperparameter selection or primary metrics. The 31 reserved assay identities remain confirmatory candidates. This report does not claim the confirmatory protocol is frozen or that a confirmatory run has occurred.

## Interpretation

1. The learned relational mechanism has not demonstrated an improvement over its matched learned non-relational control.
2. Parameter matching alone is not sufficient to isolate a relation-specific inductive bias. The adapter and relation projection differ in their functional geometry and optimization behavior.
3. The current development result does not justify selecting a new architecture by repeatedly tuning against the same 30 development tasks and then treating those same tasks as independent evidence.
4. The five-arm run's successful CI status is evidence that the pipeline executed and uploaded an artifact, not evidence that RID passed the scientific endpoint.
5. The report only records the primary learned-RID versus matched-adapter contrast exposed in the run summary. It does not invent or infer unreported pairwise contrasts among all five arms.

## Required next work before confirmatory evaluation

- Retrieve and independently inspect the full artifact tables, not only the terminal summary.
- Produce an arm-by-arm paired comparison table, seed-stratified effects, task-level distributions, and prespecified secondary metrics.
- Add relation-specific negative controls: shuffle relation-channel assignments across seeds/tasks while preserving feature count; compare first-order-only, diagonal/self terms, and pairwise interaction terms separately.
- Profile parameter count, forward/backward FLOPs, wall time, peak memory, and optimization stability for each arm.
- Calibrate the crossed task/scaffold interval procedure by simulation using the observed task sizes, scaffold multiplicities, class balance, and missingness; include task-only and scaffold-only sensitivity analyses.
- Define a scientifically meaningful practical improvement margin and power/assurance target *before* opening any confirmatory outcomes. Three seeds are not three independent task samples.
- Freeze the model, training budget, task allocation, support sampler, discovery-only hyperparameter selection, primary endpoint, exclusions, missingness handling, analysis code, and stopping rule.
- Only then run the 31 reserved task identities once as a confirmatory evaluation. If the prespecified confidence criterion is not met, report S1 as not demonstrated/inconclusive or failed according to the frozen decision rule; do not keep reusing the confirmatory set.

## Current gate

**S1 ACTIVE — NOT PASSED. S2–S6 remain BLOCKED.** A completed pilot does not close the overall S1 milestone. No confirmatory outcome has been generated by this run.
