# S2-S6 synthetic exploratory pilot results

**Date:** 2026-12-08  
**Branch:** `research/s2-s6-exploratory-kickoff`  
**Commit under test:** `8352f781b226dc03d304e206098a21bf87567fc602f5b628b4bca09890cd4450`  
**GitHub Actions:** [PR workflow run #48127816635](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48127816635)  
**Result artifact:** [`rid-s2-s6-exploratory-results`, artifact #16199186352](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48127816635)

## Evidence boundary

The project owner explicitly authorized exploratory S2-S6 outcome pilots. The suite completed on generated synthetic tasks. These results are mechanism-isolation and software/protocol evidence only. They do not establish real-world performance, causal validity outside the simulator, or a scientific milestone pass. No S1 reserved confirmatory task identities were opened.

CI reported **598 passed, 47 skipped**. The benchmark-and-test job completed successfully, including the S2-S6 suite, existing structural-transfer simulation, synthetic policy benchmark, and exact-versus-approximate FLIS scaling audit. The PyTorch backend job also completed successfully.

## S2 — sequential knowledge retention

**Design:** 30 independently generated task streams, six tasks per stream, four methods (sequential fine-tuning, uniform replay, relation-weighted replay, diagonal EWC). Each stream used a fixed old-task evaluation bank; each method was evaluated after every task update. Replay memory was capped at 80 examples in the six-task run. Metrics include forgetting, final old-task risk, new-task acquisition risk, and backward transfer.

| Method | Mean forgetting | Paired forgetting change vs fine-tuning (95% normal CI) | Paired acquisition-risk change |
|---|---:|---:|---:|
| Sequential fine-tuning | 1.1253 | Reference | Reference |
| Uniform replay | 1.1253 | +0.0001 [−0.0067, +0.0069] | +0.0004 [−0.0018, +0.0025] |
| Relation-weighted replay | 1.1286 | +0.0033 [−0.0024, +0.0091] | −0.0007 [−0.0023, +0.0010] |
| Diagonal EWC | 0.7999 | −0.3254 [−0.4236, −0.2272] | +0.0708 [+0.0553, +0.0862] |

**Interpretation:** diagonal EWC reduced forgetting by about 0.325 risk units relative to fine-tuning, but its new-task acquisition risk was materially worse by about 0.071. Replay and relation-weighted replay did not improve retention in this setup. The retention/acquisition trade-off means S2 does **not** pass. The relation-weighted replay method is a research proxy, not yet the complete RID structural update algorithm.

## S3 — relational learning and FLIS attribution

**Design:** 50 generated worlds; 10 discovery episodes and 20 held-out validation episodes per world; 24 support and 128 query examples per episode. Eleven methods include exact FLIS, shuffled-label FLIS, singleton-only, greedy, random pair, all edges, polynomial and RBF baselines, and an oracle.

| Method | Mean validation MSE | True interaction pair selected |
|---|---:|---:|
| Exact FLIS | 0.0857 | 100% |
| Oracle | 0.0857 | 100% |
| Polynomial crossing | 0.1380 | — |
| All edges | 0.2688 | — |
| Greedy pair | 0.9497 | 46% |
| RBF tuned | 1.0161 | — |
| No change | 1.4403 | — |
| Random pair | 1.4334 | 24% |
| Shuffled-label FLIS | 1.5324 | 16% |
| Singleton-only | 1.6317 | 10% |

**Interpretation:** in this constructed higher-order interaction world, exact FLIS selected the planted pair in all 50 seeds and matched the oracle; the shuffled-label negative control performed poorly. This is strong evidence that the implementation can recover the deliberately planted interaction under this simulator. It is not proof that FLIS identifies causal or useful relations in real learners. S3 remains exploratory, not passed.

## S4 — computational efficiency

**Design:** 40 repeated measurements per method on one fixed synthetic CPU workload (384 training rows, 256 query rows, 24 base features). Compare plain linear features with six added relation-product features.

| Method | Query MSE | Mean fit+predict time | Peak traced Python memory | Parameters |
|---|---:|---:|---:|---:|
| Plain linear | 0.15899 | 38.5 µs | 12,704 B | 25 |
| Six relation features | 0.01532 | 49.5 µs | 18,080 B | 31 |

**Interpretation:** the relation-feature model reduced query MSE by about 90% in this one synthetic workload, while taking about 1.29× the measured time and 1.42× the traced Python memory. This is a quality/overhead trade-off, not an efficiency win. It does not measure accelerator performance, FLOPs, energy, or end-to-end RID training. S4 does not pass.

## S5 — reliability and decision safety

**Design:** 100 seeds across nine synthetic stress scenarios (Gaussian, heavy-tailed, skewed, correlated, noisy, partial shift, major shift, missing-at-random, and missing-not-at-random), six policies; 5,400 policy evaluations. False admission means a policy changed structure but its realized query-task mean gain was non-positive.

| Policy | Mean net utility (equal scenario average) | Coverage | False admission conditional on admission |
|---|---:|---:|---:|
| Conservative RID policy | +0.0015 | 0.78% | 42.9% (3 of 7 admissions) |
| Gradient proxy | +0.0182 | 100% | 42.6% |
| FLIS | −0.0574 | 100% | 43.8% |
| Greedy | −0.0534 | 100% | 44.2% |
| Random | −0.0860 | 99% | 43.2% |
| No change | 0.0000 | 0% | Not defined |

The conservative policy abstained on every seed in three of the nine scenarios. Its low unconditional false-admission count is explained by near-zero coverage; among the seven actual admissions, three were false. The gradient proxy had positive average net utility in this simulator but a high false-admission rate. S5 does not pass: reliability is not demonstrated at useful coverage.

The current stress suite does not yet include all proposed operational failures (e.g. delayed/duplicate updates, corrupted checkpoints, or interruption recovery), nor does it test class-imbalance classification tasks.

## S6 — cross-family generalization

**Design:** 30 seed clusters, four synthetic families (molecular-graph-like, non-molecular-graph-like, tabular, and sequence-like), six discovery episodes per family and 12 held-out query episodes per family and seed. One shared relation dictionary was selected using discovery episodes pooled across families, then held fixed across all query families. Confidence intervals aggregate within seed first; the 30 seeds, not the 360 query episodes per family, are treated as independent replicates.

| Family | Shared relation core gain over linear (95% seed-cluster CI) | All-pairwise gain over linear |
|---|---:|---:|
| Molecular-graph-like | +0.0462 [+0.0322, +0.0602] | +0.0915 |
| Non-molecular-graph-like | +1.0578 [+1.0188, +1.0969] | +0.7288 |
| Tabular | −0.0099 [−0.0116, −0.0082] | +0.0013 |
| Sequence-like | +1.2467 [+1.2074, +1.2859] | +0.9695 |

**Interpretation:** the shared relation core improved three synthetic families but significantly worsened the tabular family. The effect is not consistent across families, so S6 does not pass. These are synthetic feature-family transformations, not real molecular, graph, tabular, or sequence datasets.

## Milestone decisions

| Milestone | Current decision | Reason |
|---|---|---|
| S2 | NOT PASSED | EWC retention gain came with worse acquisition; replay variants did not help |
| S3 | SYNTHETIC MECHANISM SUPPORTED; NOT PASSED | Planted interaction recovered, but only in the constructed simulator |
| S4 | NOT PASSED | Quality improved with runtime and memory overhead; no efficiency improvement |
| S5 | NOT PASSED | Useful coverage and low false-admission risk were not achieved together |
| S6 | NOT PASSED | Cross-family effect inconsistent; tabular regression |

## Next research work required

1. Replace the S2 replay proxy with the actual RID structural-update mechanism and add capacity/compute-matched controls.
2. Test S3 on a genuinely independent real task family, with preregistered intervention ranking and calibrated attribution uncertainty.
3. Expand S4 to end-to-end learner training, fixed-quality/fixed-compute curves, hardware profiling, FLOPs, and energy where available.
4. Add S5 operational failure injection (delays, duplicates, corrupted state, interrupted commits), calibration, and recovery/rollback tests; improve coverage without losing safety.
5. Test S6 on independent real datasets and source-level splits; investigate why the shared core harms tabular tasks.
6. Freeze practical margins and analysis before any confirmatory run.

**Overall:** S2-S6 now have a first reproducible synthetic outcome baseline. None is complete as a scientific milestone. S1 remains ACTIVE — NOT PASSED, and its reserved confirmatory identities remain sealed.


## S2 v1 closeout addendum — 2026-12-09

The S2 programme was extended from synthetic pilots to two corrected real-data pilots under the frozen decision protocol `S2_REAL_DATA_DECISION_PROTOCOL_v1.json`.

- Handwritten digits (10 seeds): RID-minus-matched-control forgetting −0.00120 [−0.00620, +0.00381]; acquisition-risk difference +0.04914 [+0.04366, +0.05461].
- UCI HAR (10 seeds, 21 training subjects, 9 official held-out subjects): forgetting difference +0.01764 [+0.00450, +0.03078]; acquisition-risk difference −0.05887 [−0.06804, −0.04970]; official external-subject risk difference +0.01312 [−0.00504, +0.03129].

Both datasets fail the frozen −0.02 forgetting-superiority rule. Digits also fails the +0.02 acquisition-harm guardrail. UCI HAR shows better acquisition and final old-subject risk but worse forgetting, with no external-subject advantage established.

**S2 is CLOSED FOR THE V1 EVALUATION — NOT PASSED.** The seed-level intervals quantify split/training randomness conditional on these fixed datasets; they are not population-level intervals over independently sampled people or datasets.

S3-S6 remain synthetic exploratory pilots and are not scientifically passed.
