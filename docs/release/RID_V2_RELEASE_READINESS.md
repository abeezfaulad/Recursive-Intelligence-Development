# RID V2 release-readiness audit

## Current release status — 2026-12-13

This section supersedes earlier dated status snapshots in this document. The historical audit record below is retained for provenance; statements about earlier branches, package versions, PR states, and release decisions describe their original dates and are not current-state instructions.

- **Package identity:** `pyproject.toml`, `src/rid/__init__.py`, and `CITATION.cff` are aligned at `2.0.0`.
- **Software scope:** RIDPy 2.0.0 is an experimental software release candidate, not a validated research release or production system. The public README has been updated to describe the shipped scope and limitations.
- **Scientific status:** S1–S6 are archived as **NOT PROVEN / NOT PASSED**. They are not prerequisites for the experimental software release and cannot support superiority, general transfer, general retention, calibrated-safety, or cross-domain replication claims. General FLIS F-13 remains open outside the proved affine-logit binary-logistic subcase.
- **Retention boundary:** one-shot per-task retention evaluation remains supported in its relevant path. Durable sequential SQLite per-task retention is excluded from V2 and rejects such configurations before validation or reservation; there is no aggregate-only fallback.
- **Repository protection:** the active `main` ruleset was inspected. It requires pull requests, zero required approvals under the documented solo-maintainer policy, no latest-push approval, conversation resolution, strict required checks (four Python-version checks plus benchmark-and-test, optional-gnn-smoke, and package), deletion/non-fast-forward protection, and zero bypass actors. The active `refs/tags/v*` ruleset blocks tag updates and deletion and has zero bypass actors.
- **Software verification:** the S1–S6 archive and public README changes each passed all eight CI checks on their exact heads before merge. The ruleset-aware release workflow correction must also pass all required checks on its final head; verify the merged mainline workflow and its checks again before tag creation.
- **Publication state:** no stable `v2.0.0` tag or GitHub Release has been created. PyPI still serves `ridpy==1.0.0`; the V2 package has not been uploaded.
- **Owner-only publication prerequisites:** verify the `RID_PROTECTION_AUDIT_TOKEN` repository secret has read-only Administration access; set `RIDPY_V2_RELEASE_SHA` to the final audited 64-character commit SHA only after the release commit is fixed; configure the `pypi` environment for human approval and the intended deployment branch; and configure PyPI Trusted Publishing for this exact repository, `pypi-publish.yml` workflow, and `pypi` environment. These settings cannot be verified from repository source alone.
- **Release authorization:** after the ruleset-aware workflow correction is merged and the owner-only prerequisites are verified, run exact-tag validation and review its build artifacts. Creating the immutable `v2.0.0` tag and publishing to GitHub/PyPI remain separate owner-authorized actions; this audit does not authorize publication.


> **Scientific programme disposition (2026-12-13):** S1–S6 are archived as **NOT PROVEN / NOT PASSED**. They are not prerequisites for an experimental RIDPy 2.0.0 software release. This document contains historical audit snapshots; use [the S1–S6 archive](../research/archive/S1_S6_ARCHIVE.md) for the current scientific disposition. No validated-research, superiority, general retention, calibrated-safety, or cross-domain replication claim is supported.



**Snapshot:** 2026-12-09  
**Target:** RID research V2 package and release  
**Decision:** NOT READY for a validated or superiority-claiming V2 release. A clearly labelled experimental software/research release may be prepared only after the software, reproducibility, documentation, and provenance gates below are satisfied.

This document reconciles the repository's current implementation and evidence with the limitations identified in the external review. It is a release-control document, not evidence that any gate has passed.

## 1. Release identity and claims

RID is an experimental research framework exploring structural interventions for future-task learning. The public PyPI distribution remains RIDPy 1.0.0. The default `main` branch carries unpublished `2.0.0a1` metadata. PR #144 on `release/ridpy-v2.0.0-preparation` aligns package, import, and citation metadata at `2.0.0` and adds a guarded manual publisher, but the PR is not merged and no `v2.0.0` tag, GitHub Release, or PyPI upload exists. Neither the alpha nor the research-generation tag implies that the five modules have complete implementations in every language.

V2 must use one of these explicit labels:

- **Experimental software release:** software interfaces and reproducibility are packaged; scientific superiority remains unproven.
- **Validated research release:** requires the relevant confirmatory evidence and independent reviews. This label is not currently justified.
- **Production system:** out of scope for V2 unless separate security, operational, deployment, and support gates are completed.

Prohibited claims until supported by new evidence: general intelligence improvement, universal transfer benefit, universal safety, superiority to PyTorch/TensorFlow, production readiness, and novelty of FLIS or RID as a whole.

## 2. External review: disposition of each criticism

| Review criticism | Current disposition | V2 action |
|---|---|---|
| Not a production autonomous system | Accurate scope boundary | Keep explicit; do not market as autonomous production AI |
| No proven superiority | Accurate | Preserve negative and inconclusive results; gate all superiority claims on S1–S6 |
| Not a PyTorch/TensorFlow replacement | Accurate | Position PyTorch as an optional backend; do not build a framework-replacement claim |
| No demonstrated RID-specific neural advantage | Accurate | Integrate structural proposals with neural adaptation only behind matched controls and independent validation |
| Minimal MLP engine | Accurate | Document NumPy/PyTorch MLP scope; add no unsupported claims about convolution, attention, distributed or mixed-precision support |
| API cannot verify evidence truth or split independence | Accurate | Strengthen typed provenance and fail-closed validation; state that caller-owned data provenance still needs external verification |
| Model state is parameter transfer, not general interchange | Accurate | Version the current format and document its exact scope; defer optimizer/graph interchange |
| Few-shot transfer not demonstrated | Accurate | S1 remains incomplete; design a fresh confirmatory study |
| Conservative policy did not beat no-change | Preserve as negative evidence | Report coverage and utility together; do not present zero admissions as safety success |
| GNN results depend on task generator | Preserve | Report per-family heterogeneity and task-generator sensitivity |
| Smoke tests are not benchmarks | Accurate | Label every smoke, pilot, and confirmatory result distinctly |
| Mathematics is conditional | Accurate | Publish assumptions, counterexamples, proof scope, and independent review status |
| Single-maintainer / limited external engagement | Accurate risk | Add contribution guide, issue templates, reproducible reviewer packet, and invite independent review; do not imply community validation |

## 3. S1–S6 scientific gates

The six milestones are sequential for official superiority evidence. Only the earliest incomplete milestone may be active. Exploratory engineering on later topics may be retained, but it must not be reported as a passed milestone.

### S1 — Future-task few-shot adaptation

**Status: NOT PASSED / incomplete.**

- The original GOOD-PCBA development attempt did not demonstrate an advantage.
- The v1 confirmatory execution failed during result assembly after loading the official OOD confirmatory payload and evaluating the 31 preassigned task identities. Those identities are consumed and must not be reused for a confirmatory claim.
- This is an execution failure, not a positive or negative confirmatory result.
- PR #107's later GINE stability audit is a topology stress test, not the missing five-arm few-shot transfer experiment. Its global certificate was below the observed drift for 256/256 cases but beat the pairwise triangle bound in 0/256 cases; the certificate is therefore empirically vacuous at the tested scale.

**Required next work:** repair and regression-test the runner without accessing any confirmatory data; design a chemically valid intervention or label-preserving internal-state intervention; parameter-match controls; freeze estimand, margins, power, splits, seeds, code and analysis; reserve a fresh independent test source/task set; execute once and report every arm and failure. Do not reuse the consumed 31 identities.

### S2 — Knowledge retention

**Status: NOT PASSED / blocked as an official milestone.**

Exploratory evidence is mixed, including cases where RID did not improve forgetting and cases where the retention/acquisition trade-off remains unresolved. A conditional smoothness-based bound is not empirical retention evidence.

**Required next work after S1 passes:** predeclare old-task panel and damage estimand; compare RID with matched controls on a sequential task stream; show reduced old-task degradation while new-task performance remains within a non-inferiority margin; report cumulative retention and uncertainty.

### S3 — Relational structure and FLIS attribution

**Status: NOT PASSED / blocked as an official milestone.**

Synthetic recovery and Hessian-interval tests are useful mechanism checks, not real-data attribution. A real-data intervention study remains to be run.

**Required next work after S2 passes:** execute a preregistered factorial study separating relation features, FLIS selection, and their interaction; match parameters, compute, and information; include shuffled and negative controls; validate exact and approximate FLIS; report the interaction contrast and uncertainty.

### S4 — Matched-budget efficiency

**Status: NOT PASSED / blocked as an official milestone.**

The synthetic fixed-quality pilot suggests fewer training rows and lower query error in that microbenchmark, but timing intervals crossed zero and traced allocation increased by about 90.6 KB. No general runtime or memory advantage is established.

**Required next work after S3 passes:** measure quality/resource Pareto curves on declared hardware with interleaved method order, warmups, repeated seeds, peak memory, throughput, and energy where measurable. Pass only a preregistered practical resource margin at matched quality.

### S5 — Uncertainty, harmful-update control, useful coverage

**Status: NOT PASSED / blocked as an official milestone.**

SQLite multi-process integrity tests support the tested local storage configuration only. They do not establish calibrated uncertainty, low harmful-admission risk, or useful coverage.

**Required next work after S4 passes:** validate calibration on independent outcomes; predeclare minimum useful coverage and maximum harmful-admission risk; bound both with appropriate one-sided intervals; account for repeated adaptive decisions; test the actual commit path.

### S6 — Cross-domain generalization and independent replication

**Status: NOT PASSED / blocked as an official milestone.**

Dataset-source planning is not cross-domain validation. No independent multi-domain replication is complete.

**Required next work after S5 passes:** test at least three independently sourced task families across at least two materially distinct domains; freeze shared mechanisms and per-domain harm margins; report heterogeneity and failures; obtain an independent end-to-end reproduction.

## 4. Mathematical foundation and FLIS

The mathematical package must distinguish:

1. Exact finite-set interaction identities (Möbius inversion) from claims about usefulness.
2. Taylor/Hessian approximations from exact FLIS, with the expansion point, smoothness domain, derivative bound, truncation order, and remainder stated.
3. Smoothed Hessian estimates for nonsmooth ReLU networks from raw pointwise Hessians; these are not interchangeable.
4. Conditional few-step adaptation stability from query generalization or actual neural-network superiority.
5. A theorem's mathematical validity from the implementation satisfying its assumptions.

PR #107 reports successful focused tests and a GOOD-PCBA GINE stability audit, but its global certificate was vacuous at the tested scale. Tightening the certificate is a research task, not a release-note wording fix. The mathematical claims also require independent human review and a literature/originality audit before novelty claims.

## 5. Software and package completion gates

### Python package

- [ ] Clean install from source and exact wheel in isolated environments.
- [ ] Test supported Python versions and declared optional extras (NumPy, PyTorch, GNN/OGB where supported).
- [ ] API compatibility and deprecation policy documented.
- [ ] Determinism, persistence, corrupt-state rejection, and model-state round-trip tested.
- [ ] Security/dependency/license audit and SBOM or equivalent dependency inventory.
- [ ] Reproducible build metadata and release checksums.
- [ ] Examples run from a clean environment and clearly mark illustrative data.

### Cross-language package

- [ ] Rust and TypeScript finite-set FLIS kernels pass shared fixtures.
- [ ] Explicitly label Rust/TypeScript as FLIS kernel prototypes, not complete ports of all five modules.
- [ ] Publish language-specific API docs, versioning, compatibility matrix, and package artifacts only after independent clean-install checks.
- [ ] Do not promise identical floating-point results where numeric semantics differ; define tolerances and canonical fixtures.

### Five-module integration

- [ ] ASSE: typed, bounded proposals cannot bypass the guarded commit path.
- [ ] SDPE: hypotheses carry provenance, uncertainty, falsification criteria, and researcher review state.
- [ ] SFS: simulation uncertainty and calibration limits are explicit.
- [ ] LKR: atomic versioning, checksums, rollback, backup/restore, concurrency and crash/fault recovery are tested.
- [ ] CKEE: observed and simulated outcomes remain distinct; assumptions and leakage controls are explicit.
- [ ] Integration: common versioned state/proposal/evidence schema; provenance preserved end-to-end; every mutation passes through one guarded commit boundary.

### Evidence and reproducibility

- [ ] Every result is tagged as unit test, smoke, exploratory pilot, development, confirmatory, or independent replication.
- [ ] Protocol, source revision, data hashes, seeds, estimand, practical margin, sample-size plan, exclusions and analysis are frozen before confirmatory outcomes.
- [ ] No consumed holdout is reused.
- [ ] Raw per-task or per-seed results, uncertainty, coverage, abstentions, resource metrics, and negative results are retained.
- [ ] Reproduction instructions work from a clean checkout.
- [ ] Independent reviewers can reproduce the key result without privileged access to author-only context.

## 6. Release decision rule

A V2 **experimental software release** can be considered when all software, cross-language scope, documentation, provenance, and reproducibility items applicable to the actual shipped artifacts pass. It must prominently state that S1–S6 are not passed and that RID-specific superiority is unproven.

A V2 **validated research release** additionally requires sequential passage of S1–S6, independent mathematical review, independent reproduction, and completion of the relevant five-module validation criteria.

A V2 **production release** is a separate future project requiring external security review, operational monitoring, supported deployment and recovery procedures, maintainer/support commitments, and application-specific validation.

No milestone may be marked passed solely because code, CI, synthetic tests, or a smoke workflow exists.

## 7. Current work queue

1. Reconcile and merge only non-conflicting research documentation after review; keep consumed holdout records immutable.
2. Complete S1 runner schema repair and regression tests in isolation; do not run the consumed confirmatory workflow.
3. Design a valid intervention and a fresh S1 test population; have the protocol independently reviewed before access.
4. Complete independent proof and originality review of the V2 mathematics; tighten or explicitly retire the vacuous GINE certificate.
5. Finish five-module integration, API/versioning, cross-language fixture and clean-install checks.
6. Run a release-candidate audit and publish only the scope actually supported by evidence.



## 8. Verified engineering progress snapshot (2026-12-09)

This section records repository evidence checked against the open pull requests and workflow results. It does not change any scientific milestone to PASSED.

| Objective | Work verified in repository | Remaining blocker / honest status |
|---|---|---|
| 1. S1 few-shot transfer | PR #104 contains fail-closed validation of the frozen nested `model.primary_contrast` schema and regression tests. Its latest isolated focused workflow reports 6 tests passed. | Runner repair is engineering progress only. The prior 31-task holdout is consumed; a fresh independent task population, a valid intervention, a frozen protocol and a valid confirmatory run are still required. **S1 NOT PASSED.** |
| 2. Mathematical foundation | PR #107 contains conditional few-shot transfer, FLIS selection-regret, interaction-improvement and higher-order remainder material, plus focused numerical checks. | The GINE stability certificate is uninformative at the tested scale (0/256 better than the pairwise bound). Neural implementation assumptions and originality remain independently unreviewed. **Mathematics draft, not independently certified.** |
| 3. S2 retention | Conditional smoothness retention bound and exploratory work are documented in PR #101/#105. | No confirmatory sequential-task evidence; prior exploratory results are mixed. **NOT PASSED; blocked behind S1.** |
| 4. S3 FLIS attribution | Synthetic mechanism tests and a real-data intervention preregistration exist in PR #102/#103. | Real-data factorial intervention and independent confirmation have not been completed. **NOT PASSED; blocked behind S1 and S2.** |
| 5. S4 efficiency | Fixed-quality synthetic pilot and resource measurements are documented in PR #106. | No preregistered, practically meaningful matched-budget advantage; runtime evidence is inconclusive and memory allocation increased in the reported pilot. **NOT PASSED.** |
| 6. S5 uncertainty and harmful-update control | Local SQLite concurrency/integrity tests and admission-policy experiments exist. | Storage correctness is not calibration. Useful-coverage and harmful-admission confidence gates have not been demonstrated. **NOT PASSED.** |
| 7. S6 generalization and replication | Cross-domain protocol requirements are documented. | No completed independent multi-domain validation or external end-to-end replication. **NOT PASSED.** |
| 8. V2 package and release | PR #93 candidate includes Python 3.10–3.13, Rust, TypeScript, package, PyTorch, GNN/OGB smoke and benchmark CI jobs; recorded candidate checks succeeded. Rust/TypeScript shared finite-set FLIS fixture tests and package dry-run are included. | PR #93 remains a draft. Rust/TypeScript are kernel prototypes, not five-module ports. The 500-seed report is exploratory synthetic validation and includes low/zero coverage in stationary scenarios; preserve this limitation. Final clean artifact audit, security/license/SBOM review, docs/API compatibility and release approval remain. **Experimental candidate only; no validated V2 release.** |

### Verified results that must remain visible

The v2.1 500-seed synthetic report records 500 held-out test seeds per scenario, but the result is not a real-world transfer experiment. On five stationary/no-shift scenarios, adaptive FLIS and the RID interaction-net abstained on all cases (0% coverage). On partial and major shift, the risk-adjusted-single baseline had higher mean utility and coverage than adaptive FLIS and the interaction net in the reported table. These are important negative or limiting observations, not evidence to hide or average away.

The S1 runner schema repair is isolated and has a focused six-test pass recorded. Do not run the old confirmatory command against the consumed task identities. A fresh confirmatory study must be a separate, newly frozen protocol and independent test population.

### Immediate next actions, ordered by dependency

1. Review and merge PR #104's isolated runner guard only after checking its base/branch relationship; do not merge the consumed-data workflow or execute it.
2. Use a fresh, independently sourced assay/task population for S1. If that cannot be secured, stop and report the feasibility limitation rather than substitute a synthetic or recycled holdout.
3. Obtain independent mathematical review of PR #107, with special attention to uniformity of constants, the nonconvex contraction assumption, the FLIS approximation remainder, and the vacuous GINE certificate.
4. Keep S2–S6 exploratory only until the sequential gate opens; complete their protocols and harnesses without claiming milestone passage.
5. Finish the experimental package audit for the actual artifacts in PR #93, then decide whether to publish a clearly labelled **experimental** V2 software release. Do not label it validated research or production.

**Completion statement:** as of this snapshot, engineering documentation and parts of the test infrastructure have advanced, but none of the six scientific milestones is established as passed. The eight objectives are therefore not all complete. A scientifically validated RID V2 cannot honestly be declared finished on this evidence.


## 9. V2 branch CI verification (2026-12-09)

The documentation-only release-readiness branch `release/rid-v2-readiness-audit`, commit `8e74dba460f61c47b0dd560042d5acd164f2df757f6643afd7fa12ec6fd2d394`, triggered the following pull-request workflows:

| Workflow | Run ID | Observed status | Interpretation |
|---|---:|---|---|
| RID Python compatibility | 48229026090 | completed / success | Python compatibility matrix passed on this commit. |
| RID OGB MolHIV Real-Data Experiment | 48229025970 | completed / success | The configured OGB workflow completed; this is a pipeline check, not an S1–S6 confirmatory result. |
| RID Package Build | 48229026163 | completed / success | Package build workflow passed. |
| RID Optional GCN-GAT Lab | 48229025994 | completed / success | Optional GNN workflow passed its configured checks. |
| RID Benchmark and Tests | 48229026038 | completed / success | Benchmark/test workflow passed. |
| RID GOOD-PCBA Adapter Tests | 48229026068 | completed / success | Dependency installation and GOOD-PCBA adapter tests completed successfully. This is adapter test evidence, not a dataset-scale or confirmatory experiment. |

These checks validate the workflows as configured on the documentation branch. They do not validate the scientific claims, do not consume or authorize reuse of the reserved S1 test population, and do not replace independent clean-room reproduction. The GOOD-PCBA workflow must be polled to completion before its status is updated.

**Engineering result:** all six listed workflows subsequently completed successfully, including the GOOD-PCBA adapter test job. **Scientific result:** S1–S6 remain NOT PASSED.


## 10. Artifact-level review of the successful workflows (2026-12-09)

The workflow artifacts were downloaded and inspected, rather than treating a green status as a scientific result.

### Package and compatibility

- The package workflow completed its full test suite, version-alignment check, wheel and source-distribution build, optional-extra/CLI metadata check, distribution metadata check, isolated exact-wheel installation, and clean CPU installation with both GNN and OGB extras. It uploaded `ridpy-1.0.0-py3-none-any.whl` and `ridpy-1.0.0.tar.gz`.
- The Python compatibility workflow passed the core test suite on Python 3.10, 3.11, 3.12, and 3.13.
- These verify the current 1.0.0 package artifacts and CI configuration. They do not establish that a V2 release artifact has been versioned, built, security-audited, or published.

### Real-data pipeline smoke: OGB MolHIV

Workflow 48229025970 produced a one-seed, one-epoch CPU run on the official scaffold split (32,901 train / 4,113 validation / 4,113 test graphs). The model runner reports the official test split was never indexed, predicted on, or evaluated. Both GCN and GAT selected the unchanged structure (edge keep probability 1.0; RID commit false), so RID and baseline validation ROC-AUC were identical: GCN 0.6286697 and GAT 0.5266326. Internal discovery/validation subsets were random stratified subsets of official training, not scaffold-disjoint. This is a successful execution smoke and a zero-intervention result, not evidence of RID improvement or confirmatory validation.

### Synthetic GNN smoke

Workflow 48229025994 completed a two-seed, three-epoch CPU synthetic graph-classification smoke. GCN and GAT both retained the baseline structure in every recorded run; paired query-accuracy differences were exactly zero. The artifact explicitly labels this synthetic smoke evidence, not real-world validation. It verifies the harness and guarded no-commit behavior only.

### Synthetic relational-transfer mechanism experiment

Workflow 48229026038 produced a 20-seed synthetic mechanism-isolation experiment. On its constructed task generator, exact FLIS selected the planted pair in all 20 seeds and achieved mean validation MSE 0.08303; no-change was 1.40400, greedy-pair 0.62329, all-edges 0.27635, and singleton-only 1.68728. The oracle matched exact FLIS. This supports recovery of a planted interaction under this generator; it does not demonstrate real-world task transfer, robustness to unknown generators, or neural-model superiority. The result is retained as synthetic S3/S1 mechanism evidence only.

### Exact-versus-approximate FLIS scaling audit

The same workflow measured exact coalition evaluations doubling from 2 at one intervention to 1,024 at ten interventions. In the constructed objective, maximum observed approximation error was approximately 0.002 for 3–10 interventions, while the certified bound grew to 4.00354 at ten interventions. The bound was verified but becomes extremely loose relative to observed error; it is not yet a useful practical certificate at this scale. The derivative bound is explicitly valid only for the constructed objective, not arbitrary learned models. This is a concrete tightening target for the FLIS approximation workstream.

### Synthetic policy benchmark

The workflow also completed the configured 20-seed synthetic policy benchmark. Its artifact labels the result synthetic simulation and warns that it is not evidence of real-world AI superiority. Preserve the existing 500-seed report and this smaller CI benchmark as separate evidence records; do not pool their results or describe either as confirmatory.

**Updated engineering status:** all six listed workflows completed successfully. **Updated scientific status:** S1–S6 remain NOT PASSED; the reviewed OGB and synthetic GNN runs made no RID structural commits, and the synthetic FLIS results remain mechanism-specific.


## 11. Follow-on objective work (2026-12-09)

### Objective 2 — face-local FLIS certificates

Draft PR [#110](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/110) implements face-local third-partial certificates for singleton, pair, and third-order interactions, retains the global Taylor bound for missing/local-inapplicable cases and orders four or higher, and records which certificate was used per interaction. When both are valid, it selects the tighter bound.

The derivations used are:
- singleton: (M_{iii}/6);
- pair: ((M_{iij}+M_{ijj})/2);
- triple: (M_{ijk}).

These require the corresponding absolute third partial to be bounded uniformly over the entire relevant coordinate face. The function does not estimate or certify those suprema.

The PR's benchmark-and-test workflow passed **566 tests, 39 skipped**. Its uploaded constructed-cubic scaling artifact verifies both local and global certificates for dimensions 1–10. At 10 interventions, exact FLIS uses 1,024 coalition evaluations; maximum observed error is 0.002, the face-local bound is 0.002, and the global bound is 4.003544 (about 2,002 times larger). This is a synthetic construction with analytically known derivatives only. It does not establish a useful certificate for learned neural models. PR #110 remains draft pending independent mathematical review. All six CI workflows on its current head have now passed: Python 3.10–3.13, package build/isolated installs, benchmark/tests (566 passed, 39 skipped), PyTorch backend, optional GCN/GAT, OGB MolHIV smoke, and GOOD-PCBA adapter tests. These are engineering checks, not scientific milestone passes.

### Objective 1 — fresh S1 task-source candidate

The consumed 31 GOOD-PCBA task identities remain permanently excluded from confirmatory reuse. A candidate fresh assay population has been identified in MoleculeNet ToxCast (617 binary tasks and approximately 8.6k compounds). Published dataset documentation warns of missing labels and imbalance; one study reports retaining 416 assays after requiring at least 50 positive and 50 negative labels. Sources:
- [scikit-fingerprints ToxCast loader](https://scikit-fingerprints.readthedocs.io/latest/modules/datasets/generated/skfp.datasets.moleculenet.load_toxcast.html)
- [DeepChem MoleculeNet ToxCast documentation](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html)
- [ToxCast assay filtering study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9172131/)

ToxCast is **only a candidate**, not an approved S1 population. Before use, crosswalk assay identifiers against the consumed GOOD-PCBA task identities, freeze the exact data release and license, preserve missing-label masks, perform predeclared feasibility filtering, and establish scaffold-group separation before any model comparison. No confirmatory outcomes have been accessed for this candidate.

**Status remains unchanged:** S1–S6 are NOT PASSED. The work above advances the mathematical implementation and the next S1 data-source feasibility plan; it does not alter the scientific release decision.


## 12. Updated S1 source audit and CI evidence (2026-12-09)

### ToxCast: source provenance and AID-level feasibility

The official EPA October 2015 `invitrodb_v2` archive was downloaded and its ZIP integrity checked. Its `Assay_Summary_151020.csv` contains 1,192 rows and 86 columns. A strict historical crosswalk matched all **617/617** MoleculeNet ToxCast task names to unique EPA v2 AEIDs and all 617 official hit-call matrix columns; no suffix-stripping or fuzzy matching was used.

An AID-level split allocated 219 assay IDs as 109 meta-training, 55 development, and 55 confirmatory AIDs, corresponding to 308 / 154 / 155 tasks. All 155 confirmatory tasks met the predeclared minimum support feasibility check (five positive and five negative support examples from ten distinct training scaffold groups). The confirmatory query labels were not read in this preflight.

The full-budget development pilot (five seeds, five epochs, 6,509-compound training partition; 133 development tasks across 44 AID clusters) found RID-minus-matched-adapter query loss **+0.00083143** (positive means RID was worse), with a 95% AID-cluster bootstrap interval **[-0.00241921, +0.00391158]**. This is inconclusive and does not support a benefit claim. A 55-AID confirmatory population has estimated 80%-power minimum detectable absolute effect of about **0.00429** query-loss units; power for an effect of 0.002 is approximately 0.26. The protocol is not frozen or preregistered, so no confirmatory execution is authorized. **S1 remains NOT PASSED.**

### FS-Mol: pinned metadata-only hierarchy audit

The archived Microsoft FS-Mol repository metadata was pinned to commit `92aa95daba3f43863227e65be85a07b4a2ee754f`. CI fetched only `fsmol-0.1.json` and `target_info.csv`; no datapoint archives, molecular labels, support/query examples, or model outputs were loaded.

The audited task-list folds contain 4,938 train + 40 validation + 157 test = **5,135** tasks. These fold counts agree with the per-fold counts in the 2021 paper, while the paper's headline total says 5,120; the source discrepancy must be resolved. The current metadata reports one train/test target-ID overlap (10608), which conflicts with the paper's stated target-disjoint intention and must be reconciled against the original ChEMBL27 target records before calling it leakage. Protein-family categories overlap 28/29 between train and test, and 1,898/4,938 training tasks lack a family annotation. FS-Mol is therefore not an off-the-shelf family-held-out benchmark; this does not contradict its stated target-disjoint split objective.

The pinned metadata files have SHA-256:
- task list: `f8d0e4d6031d47c82c7aef34c33b554c13648e5cb5c3fb7050070f4e79b23cf8`
- target metadata: `089ef4a21977525d9fc50b9fa7bc28acc33e783f35d2ca82e16f3d78474c8b34`

The reproducible audit artifact from S1 CI run [48264397938](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48264397938) is `fsmol_metadata_audit.json` inside artifact `fsmol-metadata-audit` (artifact SHA-256 `86c60231feecd8041fc68122bfaf2a569b927f166728c911987a5e48fd5fb287`). Run 22 completed successfully, including all regression tests, the pinned metadata fetch, and artifact upload. These are provenance and engineering checks, not model-performance evidence.

### Current S1 decision

The ToxCast AID-level pilot is inconclusive and underpowered for small effects; FS-Mol requires source-level reconciliation and molecular-overlap checks before admission. Neither dataset currently supports a confirmatory superiority claim. Keep confirmatory query labels sealed until the protocol, independent units, power, exclusions, estimand, code revision, and analysis are frozen and independently reviewed.


## 13. RIDPy V2 remediation branch update (2026-12-10)

Draft remediation PR [#135](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/135) was merged into the principal integration branch `audit/rid-five-module-integration-2026-12-09` at `cd5ddf495f505923800775af66b63545553546ce67dbc9c2fb905c77671a7a61`; this did not merge parent PR #125 into `main`.

### Engineering remediations

- The research-release workflow is manual, read-only, and non-publishing. The TestPyPI workflow is build-only. The stale OGB-extra job was removed from PyPI clean-install validation.
- The release safety regression test now scans all repository workflows for release publishers, forced tag updates, mutable action references, and write-scoped contents/packages permissions.
- GOOD-PCBA and OGB runtime adapters, data-loading/preflight modules, dataset-specific tests, and the OGB workflow have been removed from the V2 source/test/workflow trees. Historical source remains recoverable from Git history; no dataset use is approved.
- README/architecture documentation now accurately describes the five modules as evaluator-driven, registry, local persistence, and descriptive-comparison components rather than implying autonomous task simulation, causal discovery, or full lifelong learning.
- An unpublished `ridpy==2.0.0a1` candidate is aligned across `pyproject.toml`, `rid.__version__`, and `CITATION.cff`. It is not a stable 2.0.0 release and has not been published.
- Python, Rust, and TypeScript now implement finite-set FLIS v2 JCS result and error envelopes with shared stable error codes. Byte-for-byte pair fixture checks were added across all three languages. This is kernel-level conformance only, not full five-module language parity.
- All 14 workflow files were scanned and every external action reference is a full 40-character commit SHA. A test now enforces that policy.
- A read-only CycloneDX SBOM and vulnerability-audit workflow was added for Python, npm, and Rust. Earlier attempts failed during SHA-256 checkout setup before the audits started; a correction configured Git SHA-256 before checkout. Do not treat those checkout failures as vulnerability findings. The current workflow execution must finish and the generated artifacts/findings must be reviewed.

### Exact CI evidence

The multi-language conformance workflow passed at commit `34af12232e5777fff2a91b0647316b440e34d4f3a934d6e3060da6e51fa6c900` (run [48384463692](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48384463692)). It passed Python, Rust, TypeScript, and the cross-language timing job. The remediation conformance workflow also passed at commit `05d74c23ae75abe21835720e066bf393a6d3b5d36bfea4bd13bbccad1ec850e7` (run [48384561005](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48384561005)), including the added immutable-action-reference test. Later updates to the supply-chain workflow, the JCS dependency pin, and documentation need their own exact-head completion evidence.

### Remaining blockers

- **F-13 is PARTIALLY CLOSED for affine-logit binary logistic loss only.** A proved global third-derivative operator-norm bound is now computed from the intervention design matrix and outward-rounded. General F-13 remains OPEN for nonlinear logits, arbitrary neural/GNN models, multiclass/other losses, and baseline gradient/Hessian numerical error bounds. Independent mathematical review remains required.
- **S1–S6 remain NOT PASSED.** No fresh, rights-cleared, preregistered confirmatory experiment and independent replication are available. Historical synthetic and one-epoch pipeline results remain exploratory, including recorded negative outcomes.
- **Full five-module cross-language parity remains OPEN.** Rust and TypeScript are FLIS finite-set kernels only.
- **Supply-chain vulnerability scan PASSED for the recorded Python `[dev,gnn]`, npm, and Rust dependency snapshots:** all three tools exited 0 and reports contained zero known vulnerabilities. Full Python lockfile reproducibility and independent supply-chain review remain open.
- **Main branch protection is a CONFIRMED BLOCKER.** GitHub branch metadata reports `main.protected=false`, `protection.enabled=false`, and status-check enforcement off; the repository rulesets API returns an empty list. A repository administrator must configure required checks/reviews, force-push restrictions, and bypass policy.
- **Independent security review remains OPEN.** The workflow audit and package scanner are not a penetration test, threat model review, or full secret scan.

**Current release decision:** the engineering remediation is materially advanced, but RIDPy V2 stable release and any validated-research/superiority claim remain NOT READY. No merge, stable tag, GitHub Release, TestPyPI publication, or PyPI publication has been performed.


## 14. RIDPy V2 remediation update — source quarantine and F-13 subcase (2026-12-10)

Remediation PR [#135](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/135) has been merged into the parent integration branch, not into `main`. Parent integration PR #125 remains open and draft.

- **Dataset quarantine is now source removal.** The recursive V2 source tree has no GOOD-PCBA/OGB runtime adapters under `src/rid`; the dataset-specific GOOD-PCBA tests and OGB workflow have also been removed. This prevents accidental dataset use through V2 imports, but does not settle the third-party licenses or grant redistribution rights.
- **Logistic derivative certificate.** For mean binary logistic loss with affine intervention logits (z_r(x)=b_r+a_r^\top x), the global bound (M_3(A)=\frac1{10m}\sum_r\|a_r\|_1^3) follows from (\sup_{p\in[0,1]}|p(1-p)(1-2p)|=1/(6\sqrt3)<0.1) and the trilinear Cauchy–Schwarz bound. The public helper computes this from the design matrix with outward rounding. Regression tests additionally exercise third-tensor contractions across multiple cube points and directions and reject large-integer float overflow. This closes only the third-derivative-bound subproblem for that objective family; baseline gradient/Hessian inputs and their numerical error bounds remain caller obligations. It does not close general F-13.
- **Branch protection:** verified through the branch metadata endpoint: `main` has `protected=false`, `protection.enabled=false`, and required-status-check enforcement off. The repository rulesets API returned an empty list. This administrative blocker cannot be fixed with the available repository write capability.
- **Supply chain:** completed run [48387906943](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/48387906943) was inspected: Python pip-audit, npm audit and Rust cargo audit all exited 0; CycloneDX reports contained zero known vulnerability records. Python dev/GNN environment lock reproduction remains partial because no complete committed Python lockfile exists.
- **Main release workflow:** PR [#128](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/128) is still draft/unmerged. The legacy tag-triggered publisher remains active on `main` until that safety PR or an equivalent authorized change is merged.

The source-tree-quarantine remediation was merged into the parent integration branch. Exact-head checks must always be read from the latest parent-branch commit; earlier green runs are not substitutes for checks on a newer head. Parent PR #125 remains open/draft and unmerged into `main`. The release decision remains **NOT READY** while the scientific, mathematical, administrative-protection, and independent-review blockers remain open.


## 15. Current V2 publication status reconciliation (2026-12-10)

This section supersedes stale branch/PR status snapshots in sections 13–14 where they conflict with the current default branch. Historical experimental and scientific evidence records remain unchanged.

### Repository and package state

- Parent integration PR #125 is now merged into `main`; remediation PR #135 was merged into that integration branch before the parent merge.
- The Scientific Validation Bridge PR #139 is merged into `main`. It defines the few-shot transfer estimand and S1–S6 evidence boundaries; it does not pass any scientific gate.
- PR #128 was closed without merging. The current `.github/workflows/release.yml` is a manual, read-only stable-tag validation workflow and does not publish artifacts. Repository-wide release-safety tests reject automatic package publication and mutable release-tag operations.
- Public PyPI currently lists `ridpy==1.0.0`; current `main` source metadata is `2.0.0a1` in `pyproject.toml` and `rid.__version__`. The V2 alpha candidate is not published. Do not describe it as stable `2.0.0`.
- PR #140's latest exact-head CI completed successfully after a transient stale-commit documentation assertion failure. PR #143 consolidated the retired-dataset documentation corrections with a deterministic structural-to-ridge learner integration; it has since been merged. PR #143 was still under CI/review at this snapshot; it has since been merged. See section 16 for the current release-preparation state.

### Engineering integration scope

The structural graph executor remains backend-agnostic. The new deterministic ridge adapter in PR #143 materializes graph edits into fixed-width graph-conditioned sample features, fits a fresh learner on support-only data, and evaluates query data after selection. It is a software integration fixture, not a GNN implementation, real-world experiment, or evidence of transfer benefit. It uses no GOOD-PCBA, OGB, PyTorch, or external dataset.

The five modules remain evaluator-driven research components. Rust and TypeScript remain finite-set FLIS kernel prototypes; neither language is a complete five-module port. Do not imply full cross-language parity.

### Remaining publication blockers

1. **PR #143 integration is complete.** It was merged to `main`; its exact-head CI and post-merge workflows passed. The remaining open software PR is #144.
2. **Repository administration:** `main` is not protected and the repository rulesets endpoint has no active ruleset. The stable validation workflow intentionally fails closed unless required PR review, strict checks, administrator enforcement, force-push/deletion restrictions, and the read-only `RID_PROTECTION_AUDIT_TOKEN` secret are configured. The connected GitHub capability can read repository metadata and modify code but does not expose branch-protection/ruleset administration writes. A repository administrator must complete this step.
3. **Publication workflow:** the current stable validation workflow is non-publishing. Before a V2 package upload, add or authorize a narrowly scoped, protected, tag-bound Trusted Publishing workflow, and verify its PyPI Trusted Publisher configuration. Do not reintroduce an unguarded legacy tag publisher.
4. **Release candidate:** align `pyproject.toml`, `src/rid/__init__.py`, `CITATION.cff`, changelog, and release notes at stable `2.0.0` only after the release candidate is frozen. Build and test the exact wheel and sdist in clean environments.
5. **Supply-chain reproducibility:** retain the recorded zero-known-vulnerability scan results, but finish a reproducible Python dependency lock/SBOM review and obtain independent supply-chain/security review.
6. **Release documentation:** update stale V1/V2 status and install instructions in the package README and release checklist to distinguish public `1.0.0` from the unpublished V2 candidate.
7. **Scientific status:** S1–S6 remain NOT PASSED; general F-13 remains open; no superiority, safety, or validated-research claim is permitted. These are blockers to a validated research release, not a reason to misrepresent an experimental software release.

### Release decision

**RIDPy V2 is not yet publishable as stable `2.0.0`.** The next software-release path is an experimental software release, with explicit limitations, after PR #144 passes exact-head CI and review, repository protections and PyPI Trusted Publishing are configured, the exact-tag clean-install validation passes, and the owner explicitly authorizes publication. Scientific validation remains a separate, unfinished program.


## 16. V2 release-preparation branch (2026-12-10)

PR #143 has been merged into `main` at commit `99cc9ecd8170d0357e6e27ac72202f2d51c87fe846b9ab67df3c1092364dea28`. Its exact-head PR checks passed for Python 3.10–3.13 compatibility, package build and wheel installation, benchmark/tests, PyTorch backend, and optional GCN/GAT smoke. The post-merge workflows completed successfully on merge commit `99cc9ecd8170d0357e6e27ac72202f2d51c87fe846b9ab67df3c1092364dea28`: package build, Python 3.10–3.13 compatibility, benchmark/tests, PyTorch backend, optional GCN/GAT smoke, and SBOM plus Python/npm/Rust vulnerability audits all passed.

Release-preparation PR #144 on branch `release/ridpy-v2.0.0-preparation` prepares the stable package version and publication controls:

- `pyproject.toml`, `rid.__version__`, and `CITATION.cff` are aligned at `2.0.0` on the PR #144 release branch; `main` remains at unpublished `2.0.0a1` until PR #144 is merged.
- Release notes, a V1-to-V2 migration guide, and a protected publication runbook are added.
- A single manual-only `pypi-publish.yml` workflow is prepared. It requires protected `main`, a tag ruleset blocking updates/deletion, an annotated `v2.0.0` tag reachable from `main`, the read-only `RID_PROTECTION_AUDIT_TOKEN` secret, and human approval through the `pypi` environment. Its third-party actions are pinned to full commit SHAs; the PyPA publisher action is pinned to its verified v1.14.3 commit.
- The publication workflow is separate from the manual non-publishing validation workflow. No tag has been created and no upload has been triggered.

**Remaining external actions:** configure main branch protection and the release-tag ruleset; add the read-only Actions secret; configure the protected `pypi` environment and PyPI Trusted Publisher identity; review and merge the release-preparation PR; validate the exact tag; then obtain explicit owner approval before publishing. The connected GitHub code-management interface cannot write branch-protection/ruleset settings or create external PyPI Trusted Publisher configuration.

**Research boundary unchanged:** S1–S6 remain NOT PASSED; general FLIS F-13 remains open; no scientific superiority or production-readiness claim is justified.


### Snapshot precedence

Sections 13–15 above are historical audit snapshots and must not be used as the current PR/merge status. Section 16 is the current engineering and release-preparation state. In particular, PR #143 is merged; PR #144 is open; the public PyPI version remains 1.0.0; no V2 tag or package publication has occurred.


## 2026-12-11 finalisation reconciliation — authoritative current state

This section supersedes historical PR and branch snapshots above for current software integration status. Scientific and legal evidence boundaries remain unchanged.

### Current mainline

- Main commit at the time of this snapshot: `d8227203082eb256c06f675efdf02a4306d721ff31922cea26ba265a79ee5526`. This is a historical snapshot and is superseded by the current execution update below.
- At that time PR #175 was still open. It has since merged. PR #180 has also since merged after five exact-head workflows passed. PR #181 is the active P1 correctness remediation.
- Package metadata is aligned at `2.0.0` in `pyproject.toml`, `src/rid/__init__.py`, and `CITATION.cff`.
- No stable `v2.0.0` tag, GitHub Release, or PyPI publication exists; public PyPI remains at `1.0.0`.

### Release decision

**Software integration is not yet release-ready.** PR #181 must pass exact-head CI and adversarial review; administrator branch/tag protections, the read-only `RID_PROTECTION_AUDIT_TOKEN` secret, protected `pypi` environment, PyPI Trusted Publisher configuration, exact-tag build/clean-install validation, and explicit owner authorization remain outstanding.

S1–S6 remain NOT PASSED, general F-13 remains open, and independent mathematical/security review remains outstanding. These do not necessarily prevent an accurately labelled experimental software release, but they prohibit validated-research, superiority, safety, or production-readiness claims.

### Owner/admin actions

Follow [the protected publication runbook](V2_PUBLISH_RUNBOOK.md) to configure GitHub branch protection and the immutable no-bypass `refs/tags/v*` ruleset, create the read-only Actions secret, require a human reviewer for the `pypi` environment, and configure the PyPI Trusted Publisher for `abeezfaulad/Recursive-Intelligence-Development`, workflow `pypi-publish.yml`, environment `pypi`.

Do not create the tag or publish until those settings are verified and the owner explicitly authorizes publication.


## 2026-12-11 post-merge update — PR #175

Main is now `954ab6ead812944628c38554f79245990394754512e5613b9dc96cab1fc4662c`. PR #173 and PR #175 are merged after all four exact-head workflows passed. Task-wise retention is supported in the one-shot evaluator and store gate; sequential SQLite task-wise retention remains fail-closed pending issue #176. No V2 tag or PyPI publication exists. S1–S6 remain NOT PASSED and general FLIS F-13 remains open.


## 2026-12-11 PR rebasing update

- The older PR #172 (release documentation) and PR #161 (Rust dependency update) were closed unmerged because their base commits were stale.
- Their work was ported to current main: PR #180's `serde_json_canonicalizer 0.4.1` update is merged; PR #179's docs patch is superseded because its current-status snapshots were contradictory. PR #181 carries the P1 correctness fixes. PR #159 remains a draft research-branch proof register, not a release approval.


## Current execution update — 2026-12-11

- Main at the start of this refresh: `a888ad64b787abe5870dd98987d6c2c816feae0c5e2b482e4f6aa8b6211b7471` (historical pre-PR #183 snapshot).
- PR #180 is merged; its exact-head Python compatibility, benchmark/tests, optional GCN/GAT, package-build, and multi-language workflows passed.
- PR #183 merged conservative FLIS subnormal handling, task-wise gates during fresh validation, and stable extreme-alpha quantiles after exact-head CI passed. PR #186 merged exact approved-release-SHA binding to the PyPI publisher.
- Sequential SQLite task-wise retention remains explicitly unsupported and fail-closed (issue #176).
- S1–S6 remain NOT PASSED. The release, if eventually authorised, must be described as experimental software and must not claim scientific superiority.
- No `v2.0.0` tag or package publication is authorised.


## Post-PR #183 update

- Current main: `ef4b6cf8f4639f6768683343a0a9388d67bed36cd4d0e85cdf47d1785c0515cf`.
- PR #183 is merged; the FLIS, validated task-wise retention, and extreme-alpha defects are addressed in main.
- PR #186 merged exact SHA binding in the PyPI publisher. Administrator setup of `RIDPY_V2_RELEASE_SHA` remains pending until the release commit is selected and audited.
- Sequential SQLite task-wise retention remains fail-closed (issue #176). S1–S6 remain NOT PASSED. No stable tag or publication is authorised.


## Post-PR #186 update

- Current main: `069486daa2788c076aacfb005cf5754dbd00b4b013215e8eeb26ad8e73fa76b8`.
- PR #186 merged the publisher's exact SHA binding. Owner configuration of `RIDPY_V2_RELEASE_SHA`, protected environment and rulesets, and a non-publishing exact-tag test remain outstanding.
- No release tag or package publication is authorised.


## Final execution update — 2026-12-11

- Last code-bearing main commit before PR #199's documentation-only status refresh: `ab5e8e0f86f679928da5d90121dd34d2f92e7aff32cc253b2560f2ab83624eef`.
- PR #190 merged the synthetic query-custodian client boundary and S1 sign-convention correction; production custodian service and pinned-key deployment remain open.
- PR #192 and #196 hardened extreme-alpha inference, sequential bounds, power planning, and paired-cluster analysis.
- PR #194 exported custodian protocols. PR #198 added candidate-count, measurement/query-call, wall-clock and in-process CPU budgets; partial usage snapshots; and a hash-bound budget in the custodian selection artifact.
- GPU/memory/child-process/energy accounting and a frozen study run manifest remain open. Candidate generation before the runner is not included in the meter.
- Sequential SQLite task-wise retention remains fail-closed under issue #176. S1–S6 remain NOT PASSED; no confirmatory experiment was run.
- No `v2.0.0` tag or stable package publication is authorised. Administrator protections and PyPI Trusted Publisher configuration remain unverified. No independent human review is recorded.
