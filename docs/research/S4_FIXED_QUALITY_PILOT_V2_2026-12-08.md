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
