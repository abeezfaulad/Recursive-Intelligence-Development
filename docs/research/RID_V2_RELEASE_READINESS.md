# RID research v2.1 release readiness

**Updated:** 2026-12-08  
**Research status:** 500-seed synthetic validation complete; research-release documentation prepared.  
**Software package status:** the existing Python distribution remains `ridpy==1.0.0`. This research release does not create a `ridpy==2.0.0` package.

## Completed

- [x] Corrected the v2.1 synthetic observation model: unbiased bounded uniform damage/cost noise, exact zero no-op observations, and matching Hoeffding widths.
- [x] Added retention-budget violation, harmful-admission, coverage, abstention, max-damage, and paired baseline metrics.
- [x] Documented the conditional fixed-action admission guarantee and proof, with assumptions and limitations.
- [x] Completed 500-seed classical runs across seven scenarios (24,500 rows; 49 summaries).
- [x] Completed neural runs with 500 training seeds, 200 validation seeds, and 500 held-out test seeds per scenario (3,500 training episodes, 1,400 validation episodes, 3,500 test episodes; 28,000 rows; 56 summaries).
- [x] Validated output directories, metadata, expected row counts, and neural episode counts in CI.
- [x] Generated and independently verified SHA-256 checksums for all four CSV/JSON outputs.
- [x] Uploaded reproducibility evidence in [workflow run 48035908423](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48035908423).
- [x] Merged PR #95 and integrated its corrected benchmark/theorem/tests/workflow into this release-candidate branch via PR #96.

## Findings that must remain visible

- In both shifted scenarios, the risk-adjusted-single baseline has higher mean utility and full coverage than adaptive FLIS and the neural interaction-net policy.
- Classical adaptive FLIS has mean utility +0.1509 at 37.2% coverage under partial shift and +0.6424 at 80.8% coverage under major shift; risk-adjusted-single reaches +0.3065 and +0.7707 respectively at 100% coverage.
- Neural RID interaction-net reaches +0.1622 at 40.2% coverage under partial shift and +0.6170 at 75.8% coverage under major shift; risk-adjusted-single reaches +0.3052 and +0.7728 at 100% coverage.
- Adaptive/conservative variants abstain on all seeds in five of seven stationary/no-shift scenarios. Zero observed risk at zero coverage is not evidence of useful learning.
- Risk-adjusted-single has nonzero retention-budget violation rates under shifts. No tested policy is a uniformly safe winner.
- The neural scorer uses privileged simulator-derived training targets on disjoint training episodes. An observable-only training arm remains required.
- These are synthetic simulator findings only. They do not establish real-world few-shot transfer, calibrated neural uncertainty, general safety, FLIS optimality, or superiority over other architectures.

See [the complete tables and hashes](RID_V2_1_500_SEED_RESULTS.md), [the conditional admission guarantee](v2.1-synthetic-admission-guarantee.md), and the historical [neural audit](RID_V2_NEURAL_RESULTS_AUDIT.md).

## Release gates still open

- [ ] Run the full Python test/benchmark workflow on the release-candidate branch after integration.
- [ ] Run package build, wheel/sdist validation, clean exact-wheel installation, and optional GNN/OGB extra checks on the release-candidate branch.
- [ ] Run Rust workspace tests and TypeScript shared-fixture tests on the release-candidate branch; these are kernel-level conformance checks, not full RID parity.
- [ ] Preserve the benchmark artifact beyond the 30-day Actions retention window by attaching it to the research GitHub Release.
- [ ] Create and push the `research-v2.1.0` tag to trigger the dedicated research-release workflow.
- [ ] Run an observable-only neural supervision experiment.
- [ ] Run a preregistered real-data evaluation with a fresh independent test source.
- [ ] Obtain independent mathematical, security, and reliability review before making stronger scientific or production claims.

## Publication boundary

The appropriate public label is **RID Research v2.1.0 — experimental synthetic research release**. It is not a stable major Python package release and must not trigger PyPI publication. The current Rust and TypeScript packages are limited finite-set FLIS prototypes (0.1.0), not complete five-module RID implementations. A separate future software release can be considered after API compatibility, language parity, and package validation gates are met.

Do not claim RID outperforms PyTorch, TensorFlow, GNNs, Transformers, or general AI systems. Do not infer safety from zero observed violations when the policy abstains or from finite synthetic runs.
