# S4 fixed-quality resource curve v2 — exploratory result

**Status:** synthetic pilot completed; S4 remains NOT PASSED.
**Workflow:** https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48149773788
**Artifact:** rid-s4-fixed-quality-v2, artifact ID 16209613654
**Artifact ZIP SHA-256:** 67d6804103a3da08f83b0e591fa12c7ce0fab60a8f535dbf3884a4d0842c54f0
**Code revision:** 8020f6ddfa205d19cc1525003d1e4be8f6daa881872ee8b1c69cd19bcc4c1743

## Design

- 20 deterministic synthetic seed worlds.
- Train-size grid: 64, 128, 256, 512.
- Development size: 512; query size: 512.
- Predeclared development MSE target: 0.20.
- Seven repeated fit-plus-development-prediction timing measurements per selected arm/seed.
- Linear and three-product relational feature arms.
- Train-size selection uses development MSE only. Query data are first evaluated after the selected training size is fixed.
- Paired differences are relational minus linear; intervals are descriptive seed-level normal intervals over these generated worlds.

The MSE target of 0.20 is an investigator-selected engineering threshold for this generated workload; it is not an externally validated practical margin and must not be transferred to real datasets.

## Results

| Metric | Relational minus linear | Interpretation |
|---|---:|---|
| Development target attainment | 100% vs 85% | Relational arm reached target in all 20 seeds; linear in 17/20 |
| Selected training rows | −179.2; 95% interval [−253.47, −104.93] | Fewer rows needed at the declared development target |
| Median fit + development prediction time | +30.5 microseconds; interval [+20.1, +40.8] microseconds | Relational arm was slower |
| Peak traced Python allocation | +90,548 bytes; interval [+83,421, +97,675] | Relational arm used more traced allocation |
| Query MSE | −0.17211; interval [−0.18174, −0.16248] | Lower query error on this generated workload |

## Decision

This is a sample-efficiency / predictive-quality trade-off, not a computational-efficiency win. The relational arm used fewer training rows and had lower query MSE, but took more measured time and allocated more traced memory. It is a single synthetic workload family on CPU; the timings are very small and machine-dependent. The result does not measure FLOPs, energy, accelerator use, end-to-end RID training, or real-data efficiency.

**S4 remains NOT PASSED.** The next experiment must profile a real workload and report fixed-quality and fixed-compute curves with controlled hardware/software, stronger conventional baselines, peak resident memory, and reliable FLOP/energy measurements where available.


## Measurement-order correction and repeat — interleaved v2.1

The first two CI executions used a fixed arm order. Their timing differences varied materially (about +30.5 microseconds and +47.4 microseconds), so those timing estimates are not treated as reliable. The runner was changed to:
- randomize the order of the two arms within every timed repetition using the seed's RNG;
- interleave fit-plus-development-prediction timing across arms;
- measure Python allocation separately so tracemalloc does not contaminate wall-clock timing.

The revised code ran in workflow #48150064355 at revision 7f2ea0c706b3d8c00e7b763db1ccf1e4b50fd93b6e84c9b698e8a16bf3a687ff, with artifact #16210188295 (SHA-256 5f7700c8bf51af7ea5af29d4666e34a704692cac199db39e86152cda431b4259).

The deterministic data-dependent findings were unchanged:
- development target attainment: linear 17/20; relational 20/20;
- selected training rows: −179.2 [−253.47, −104.93];
- query MSE: −0.17211 [−0.18174, −0.16248];
- traced allocation difference: +90,557 bytes [83,427, 97,686].

With interleaved timing, relational-minus-linear median fit-plus-development-prediction time was +8.39 microseconds, with seed-level interval [−1.95, +18.72] microseconds. This interval crosses zero. The earlier fixed-order timings are superseded for interpretation; the interleaved estimate is still a small synthetic CPU measurement and is not a hardware-general efficiency result.

**Decision unchanged: S4 NOT PASSED.** The study suggests a sample-efficiency/predictive-quality trade-off with additional memory allocation. It does not demonstrate a reliable runtime advantage, a real-data Pareto improvement, or end-to-end RID efficiency.


## Expanded regression run — 2026-12-09

The interleaved runner was rerun with the expanded reliability/milestone test set in workflow #48150283974. **45 tests passed** across the S4 fixed-quality harness, S5 process-level stress test, existing SQLite reliability tests, and S2-S6 milestone harness regressions.

The 20-seed pilot repeated the same deterministic development-target, sample-count, query-MSE, and allocation results. Interleaved timing difference was +9.02 microseconds with interval [−1.32, +19.36] microseconds, again crossing zero. Artifact #16210596300 has ZIP SHA-256 730b0756cd6b133ac0de7651d7177e9a99710407e2a6f1e2d16dbccdc6b026b4.

This strengthens the engineering regression evidence, not the scientific claim. S4 remains NOT PASSED.
