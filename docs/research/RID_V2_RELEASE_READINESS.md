# RID research v2.1 release readiness

**Status:** published experimental research release.  
**Release:** [RID Research v2.1.0 (Experimental)](https://github.com/abeezfaulad/Recursive-Intelligence-Development/releases/tag/research-v2.1.0)  
**Release tag:** `research-v2.1.0`  
**Validated source commit:** `e7cd37bb9772c4343d0d426431ac52782f3aa9dc4b35064ac5b22b2404f86aa3`  
**Python distribution:** remains `ridpy==1.0.0`; this research release does not publish a new Python semantic version.

## Completed release gates

- [x] Corrected bounded damage/cost observations, exact no-op values, matching Hoeffding widths, retention-budget audit metrics, abstention reporting, and paired baseline metrics.
- [x] Documented the conditional fixed-action admission guarantee, proof, assumptions, and limitations.
- [x] Completed 500-seed classical runs across seven scenarios (24,500 policy rows; 49 summary rows).
- [x] Completed 500-seed neural experiment with 500 training seeds, 200 validation seeds, and 500 held-out test seeds per scenario (3,500 training episodes, 1,400 validation episodes, 3,500 test episodes; 28,000 policy rows; 56 summary rows).
- [x] Validated output metadata, row counts, episode counts, and SHA-256 checksums; archived raw CSV/JSON evidence.
- [x] Merged PR #95 and integrated the corrected benchmark into the release candidate through PR #96.
- [x] Full release workflow passed: 643 Python tests passed, 1 skipped; Rust workspace tests passed; TypeScript shared-fixture tests passed; npm package dry-run passed; Python source/wheel build, Twine checks, and clean wheel installation passed; benchmark artifact download and checksum verification passed. [Workflow run 48041137608](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48041137608).
- [x] Python compatibility matrix passed on Python 3.10, 3.11, 3.12, and 3.13. [Run 48041146321](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48041146321).
- [x] Package build, wheel metadata, isolated install, and exact-wheel GNN/OGB extras passed. [Run 48041146261](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48041146261).
- [x] Rust and TypeScript workflow passed: Rust core tests, TypeScript shared fixture, and package dry-run. [Run 48041146262](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48041146262).
- [x] OGB MolHIV workflow, optional GCN/GAT lab, and related CPU smoke workflows passed on the release-candidate commit.
- [x] Created the GitHub prerelease and attached `rid-research-v2.1-evidence.zip`; no PyPI publish was triggered.

See [the complete 500-seed results report](RID_V2_1_500_SEED_RESULTS.md), [the conditional admission guarantee](v2.1-synthetic-admission-guarantee.md), and the [published release page](https://github.com/abeezfaulad/Recursive-Intelligence-Development/releases/tag/research-v2.1.0).

## Research findings that must remain visible

- In both shifted scenarios, risk-adjusted-single had higher mean utility and full coverage than adaptive FLIS and the neural interaction-net policy.
- Classical adaptive FLIS achieved +0.1509 mean utility at 37.2% coverage under partial shift and +0.6424 at 80.8% coverage under major shift; risk-adjusted-single achieved +0.3065 and +0.7707 respectively at 100% coverage.
- Neural RID interaction-net achieved +0.1622 at 40.2% coverage under partial shift and +0.6170 at 75.8% coverage under major shift; risk-adjusted-single achieved +0.3052 and +0.7728 at 100% coverage.
- Adaptive/conservative variants abstained on all seeds in five of seven stationary/no-shift scenarios. Zero observed risk at zero coverage is not evidence of useful learning.
- Risk-adjusted-single itself had nonzero retention-budget violation rates under shifts. No tested policy is a uniformly safe winner.
- Neural training used privileged simulator-derived targets on disjoint training episodes. Observable-only neural supervision remains untested.
- These are synthetic findings only; they do not establish real-world transfer, calibrated neural uncertainty, general safety, FLIS optimality, or superiority over established architectures.

## Remaining research and engineering work

- [ ] Implement and evaluate an observable-only neural supervision arm.
- [ ] Run a preregistered real-data evaluation using a fresh independent test source.
- [ ] Obtain independent mathematical review of the transfer and admission results.
- [ ] Complete external security, reliability, and production-readiness review.
- [ ] Expand Rust and TypeScript beyond the finite-set FLIS kernel toward the shared public contract and five-module architecture.
- [ ] Calibrate neural uncertainty and predeclare minimum useful coverage thresholds before further risk/coverage comparisons.

## Versioning and publication boundary

`research-v2.1.0` is an experimental research release tag. It is not the Python package version. The published Python distribution remains `ridpy==1.0.0`. Rust `rid-core` and TypeScript `@rid-ai/core` remain 0.1.0 finite-set FLIS prototypes; the conformance workflow proves fixture-level kernel agreement only, not complete multi-language RID parity.

Do not claim RID outperforms PyTorch, TensorFlow, GNNs, Transformers, or general AI systems. Do not infer safety from zero observed violations when a policy abstains or from finite synthetic runs.
