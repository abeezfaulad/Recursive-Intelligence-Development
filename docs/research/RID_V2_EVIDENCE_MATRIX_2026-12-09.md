# RID v2 evidence and completion matrix

**As of:** 2026-12-09
**Overall status:** research framework in active development; no general RID superiority claim has passed.

This document distinguishes implementation/CI completion from scientific evidence. A passing package build or synthetic test does not establish improved learning or transfer.

## Executive status

| Area | Evidence state | Current conclusion |
|---|---|---|
| S1 ToxCast few-shot transfer | Preflight and development smoke pass; official crosswalk and independent family review open | Not passed; confirmatory query labels untouched |
| S2 knowledge retention | Mixed/negative experiments; conditional theorem | Not passed |
| S3 FLIS interaction | Synthetic attribution evidence; derivative bounds conditional; real-data intervention study not executed | Not passed |
| S4 efficiency/scaling | Benchmark and local certificate evidence; no complete matched end-to-end scaling case | Not passed |
| S5 reliability/admission | Reliability tests exist; calibration/coverage-risk evidence insufficient and some outputs degenerate | Not passed |
| S6 cross-domain transfer | Exploratory/protocol work only | Not passed |
| RIDPy v2 | Build/test improvements; API/module/research release gates open | No stable v2.0.0 release |
| Rust/TypeScript | Finite-set FLIS prototypes | Experimental; no complete module parity |

## S1 — ToxCast few-shot transfer

### Engineering completed
- Exact source CSV SHA-256 pinned; preflight reports 8,597 raw compounds, 8,579 valid SMILES, 18 label-blind invalid-SMILES exclusions, and 617 assay tasks.
- Provisional name-normalized allocation: 378 groups; 332/137/148 task identities in meta-train/development/confirmatory partitions.
- Runner handles insufficient clusters without fabricating intervals.
- Runner now reports task-weighted and equal-family-weighted estimates separately; cluster bootstrap resamples family means and targets the equal-family-weighted estimand.
- Regression tests cover empty/single-cluster cases, unequal cluster sizes, deterministic bootstrap, missing mappings, and invalid replicate counts.
- Validation commit `b3ab235ae9facf4e54de92227b7aba7d949558c51b28f232a33454e1881c0177` passed seven workflow families, including Python 3.10–3.13, package, benchmark/tests, PyTorch, optional GCN/GAT, ToxCast preflight/smoke, OGB, and GOOD-PCBA.
- 10-task, 5-provisional-family development smoke completed; primary parameter count 68,284 per arm; confirmatory query labels not accessed. Equal-family-weighted primary difference -0.0004865, descriptive interval [-0.0015435, +0.0005775], including zero. This is not efficacy evidence.
- A larger 60-task development variance pilot (3 seeds, 3 epochs, 512 training graphs) completed across 39 provisional groups. Primary equal-family-weighted difference -0.00006969; family SD 0.00394202; descriptive 95% interval [-0.00123060, +0.00119438], including zero. No confirmatory query labels accessed. This provides a preliminary variance input, not a formal power analysis or efficacy claim.

### Scientific blockers
- Official source-version crosswalk not complete. EPA v4.3 annotation workbook metadata is located, as are historical v1/v2 archives and the v3.5 annotation archive. Workbook bytes have not been verified locally.
- The provisional 95 confirmatory groups are name-normalized groups, not validated independent biological families. 54 are single-task groups; 41 contain multiple tasks.
- Formal power requires independent-unit review, development-only family-level variance, and a justified practical-effect margin.
- Protocol candidate is not frozen or preregistered.
- Confirmatory query labels remain untouched. Do not execute the confirmatory run until every gate passes.

Detailed documents:
- [EPA crosswalk provenance](S1_EPA_CROSSWALK_PROVENANCE.md)
- [Independent-unit and power audit](S1_INDEPENDENT_UNITS_AND_POWER_AUDIT.md)
- [Confirmatory protocol candidate](S1_CONFIRMATORY_PROTOCOL_CANDIDATE.md)

## S2 — Knowledge retention

- Existing Digits and UCI HAR retention/acquisition experiments were mixed or negative; they do not establish a general retention advantage.
- The current theorem is a conditional smoothness/descent result, not a novel generalization guarantee.
- Required next work: define retention/acquisition/forgetting estimands, use leakage-safe sequential task order, compare matched replay/regularization baselines, report task-level and aggregate uncertainty, and test fresh held-out streams.
- Status: not passed. See PRs #101 and #105.

## S3 — FLIS structural interaction

- Synthetic planted-interaction recovery: exact FLIS recovered the planted interaction in 50/50 cases; shuffled controls did so in 8/50.
- Hessian-based interval coverage: 750/750 in the synthetic tests.
- Derivative-based local certificates depend on caller-supplied third-derivative bounds; they are conditional, not unconditional.
- Real-data intervention/attribution evaluation has not been executed. Synthetic recovery does not establish meaningful attribution on real tasks.
- Required next work: freeze intervention semantics and target, use real-data development/held-out splits, compare attribution baselines, run negative controls, and report calibration/stability/uncertainty.
- Status: not passed. See PRs #103 and #110.

## S4 — Efficiency and scaling

- Synthetic and local benchmarks exist, but there is no complete end-to-end matched-cost demonstration that RID provides a useful advantage after preprocessing, indexing, memory, and amortized costs.
- The GINE stability certificate was weaker than the pairwise bound in 256/256 tests.
- Required next work: matched hardware/budget scaling, peak memory and throughput, preprocessing/amortized cost, exact-vs-approximation error, and confidence intervals across sizes.
- Status: not passed. See PR #107 and benchmark records.

## S5 — Reliability, uncertainty, and admission control

- SQLite/reliability unit tests exist.
- Existing adaptive FLIS experiments exposed degenerate zero-coverage outputs in some scenarios; false-admission and uncertainty calibration are not established.
- Required next work: calibrate risk/coverage, minimum useful coverage, false-admission, abstention, utility, and shift robustness against greedy and simple risk-aware baselines.
- Status: not passed.

## S6 — Cross-domain transfer

- Current work is exploratory/protocol-level; no completed independent held-out-domain confirmation.
- The prior GOOD-PCBA confirmatory evaluation did not demonstrate RID advantage: RID minus GINE class-balanced query loss was +0.00269 (worse), with 95% interval [-0.00347, +0.01172]; RID was better on 12/30 tasks and GINE on 18/30.
- Those confirmatory identities are consumed and must not be reused.
- Required next work: independent held-out domains, frozen source/target boundaries, matched strong baselines, domain-level uncertainty, and new untouched confirmatory identities.
- Status: not passed. See PRs #99, #100, and #104.

## RIDPy v2 and multi-language

- v1.0.0 is published; `research-v2.1.0` is a prerelease, not final v2.0.0.
- Latest CI passing is a necessary packaging signal, not a research validation.
- Five-module API inventory, stable/experimental public API boundary, migration guide, supported-platform clean installs, security/SBOM/provenance, and final release review remain open.
- Rust and TypeScript finite-set FLIS prototypes are experimental; no complete five-module port or shared conformance pass is established.

Detailed release and language contracts:
- [RIDPy v2 release gates](../release/RIDPY_V2_RELEASE_GATES.md)
- [Multi-language conformance](../architecture/MULTILANGUAGE_CONFORMANCE.md)

## Completion rule

Do not mark an area complete unless its stated acceptance criteria pass with reproducible artifacts. Do not mark the overall RID architecture as scientifically validated unless the relevant independent confirmatory evidence supports that exact claim. A negative or inconclusive result is a valid research outcome and must remain visible.
