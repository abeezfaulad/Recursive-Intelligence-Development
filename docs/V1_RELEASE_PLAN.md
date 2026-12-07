# RID v1.0.0 software release plan

**Status:** RIDPy 1.0.0 software release completed on 2026-12-07. The `v1.0.0` tag-triggered workflow passed and created the GitHub Release with wheel/sdist assets; its PyPI Trusted Publishing job also succeeded. A separate clean public-PyPI install check remains to be recorded.  
**Target:** a stable, installable, documented research-software release of `ridpy`, with import namespace `rid`.  
**Important distinction:** a software version `1.0.0` is not, by itself, evidence that RID is a validated scientific theory or that it outperforms other AI systems.

This plan separates two milestones that must not be conflated:

1. **RIDPy v1.0.0 software release:** a stable and supportable implementation with a frozen public API, reproducible packaging, tests, documentation, and transparent research limitations.
2. **Validated RID research framework:** a scientific claim requiring the independent mathematical, empirical, statistical, and module-level evidence in [validation and release gates](research/VALIDATION_AND_RELEASE_GATES.md). This milestone may remain open after the software release.

A v1.0.0 software release may be described as an *experimental research framework* if the software gates below pass and the release notes clearly state that scientific validation remains incomplete. It must not be advertised as a validated or superior AI architecture unless the separate scientific gates pass.

## 1. Release principles

- Do not change the package version to `1.0.0` until the v1.0.0 API and release scope are frozen.
- Do not treat merged code, green CI, a synthetic benchmark, or a smoke run as evidence of real-world learning improvement.
- Do not silently weaken a test or remove a negative result to make a release pass.
- Every public capability must be labelled as implemented, experimentally verified under a named protocol, conditionally proved, a hypothesis, or not tested.
- No dataset archive, extracted graph, assay table, graph tensor, private run output, credential, or secret may be included in the package or release assets.
- The Apache-2.0 license covers RID code only; it does not grant rights to redistribute third-party datasets.
- The Rule Book remains intentionally out of scope until its owner supplies its contents.

## 2. Gate A — define and freeze the v1.0.0 software scope

- [x] Publish one canonical package identity: distribution `ridpy`, import namespace `rid`, and one version source checked against `CITATION.cff`.
- [ ] Inventory every public import, class, function, CLI command, configuration key, persistence format, and documented example.
- [x] Mark experimental APIs explicitly; decide which APIs are stable in v1 and which remain under an `experimental` namespace or documented instability warning.
- [x] Add a compatibility policy for Python versions, optional extras, serialized state, and deprecation.
- [ ] Confirm the five module interfaces share a documented state/evidence/proposal contract and route mutations through the same guarded commit boundary. Module names alone do not satisfy this gate.
- [x] Correct the primary README, changelog, release checklist, packaging policy, API compatibility policy, and M1–M6 release-status statements. Historical dated research snapshots remain historical records.
- [x] Freeze the v1.0.0 software/API scope and defer non-critical features rather than expanding scope indefinitely.

**Exit evidence:** reviewed public-API inventory, compatibility policy, architecture contract, and a frozen scope document linked to the exact commit.

## 3. Gate B — software correctness and reliability

- [ ] Run the complete unit, property, integration, and CLI test suite on every supported Python version.
- [ ] Add clean-environment install tests for the base package and each supported extra (`gnn`, `ogb`), using the exact wheel intended for release.
- [ ] Test every documented quick-start and CLI example from a clean checkout or installed wheel.
- [ ] Test persistence migration, backup/restore, concurrent writers, process termination, disk-full or I/O failure handling, and rollback behavior.
- [ ] Test malformed and oversized inputs, invalid candidate payloads, path traversal, corrupted state, and resource-limit enforcement.
- [ ] Run static analysis, formatting, type checks where configured, dependency vulnerability review, license inventory, and package metadata validation.
- [ ] Verify the source distribution can rebuild the wheel without relying on untracked local files.
- [ ] Produce an SBOM or dependency inventory for the release and archive it with the build provenance.
- [ ] Inspect wheel and sdist contents; explicitly deny-list datasets, tensors, credentials, local caches, private experiment outputs, and unrelated files.

**Exit evidence:** green required CI on the exact release commit, clean installation reports, test logs, package-content audit, dependency/license inventory, and reproducible artifact hashes.

## 4. Gate C — mathematical specification and claim audit

- [ ] Keep one canonical mathematical specification for M1–M6 and a separate implementation-status document.
- [ ] For each theorem, record its assumptions, quantifiers, proof, edge cases, counterexamples, and exact relationship to implemented code.
- [ ] Recheck the FLIS Möbius identity, derivative approximation, Taylor remainder, finite-step ridge stability, query-loss bridge, statistical certificates, and sequential/retention claims.
- [ ] Explicitly distinguish exact finite-set identities from approximation formulas and statistical estimates.
- [ ] Do not claim the Hessian approximation has a certified error bound unless the required uniform derivative bound is itself justified or supplied as a clearly labelled assumption.
- [ ] Do not generalize the ridge-readout stability result to arbitrary deep or nonconvex networks.
- [ ] Audit mathematical citations and compare the proposed contributions with prior work before making novelty claims.
- [ ] Obtain independent mathematical review before describing the results as independently checked or publication-ready.

**Exit evidence:** theorem-by-theorem claim ledger, corrected specification, reproducible proof-check notes, literature comparison, and reviewer record. If independent review is unavailable, the release must say so and retain the conditional/unreviewed labels.

## 5. Gate D — empirical validation and honest benchmark reporting

- [ ] Freeze a study-specific protocol, data provenance, licenses, task population, estimand, baselines, compute budgets, seeds, and analysis before confirmatory test access.
- [ ] Use matched no-change, ordinary adaptation, greedy, random, and relevant ablation baselines.
- [ ] Keep support, discovery, validation, retention, and final query roles distinct; verify group/entity/source separation at the data boundary.
- [ ] Include at least two independently sourced graph datasets and more than one shift family before making broad transfer claims.
- [ ] Calibrate interval coverage under the actual cluster sizes, dependence, missingness, and adaptive selection process.
- [ ] Report acceptance/abstention coverage, effect sizes, uncertainty intervals, retention violations, resource cost, failures, and negative/null results.
- [ ] Do not use GOOD-PCBA's official test split for development or as a newly untouched confirmatory test after prior access.
- [ ] Resolve upstream dataset provenance, license, and attribution questions before redistribution. Prefer independent downloads and do not bundle benchmark data.
- [ ] Run the full preregistered study; a one-epoch smoke test is only an execution check.

**Exit evidence:** frozen protocol and run manifests, immutable data/code identifiers, all raw per-episode outcomes, analysis scripts, calibration results, and an independently reproducible report. A negative result is a valid research outcome; it must not be rewritten as success.

## 6. Gate E — security, governance, and operations

- [ ] Update the threat model for untrusted evidence, malicious proposals, data poisoning, corrupted state, dependency compromise, privilege escalation, and rollback bypass.
- [ ] Verify no arbitrary candidate payload execution or unsafe deserialization is reachable through public APIs.
- [ ] Document privacy boundaries, logging behavior, data deletion expectations, and dataset exclusions.
- [ ] Verify human review, abstention, rollback, backup, and shutdown paths.
- [ ] Review GitHub Actions permissions, third-party actions, release credentials, PyPI Trusted Publishing, and tag protections.
- [ ] Run security-sensitive tests and obtain external security/reliability review before production claims.

**Exit evidence:** threat-model update, permissions review, automated security checks, recovery drill, and a residual-risk register. This is not a security certification.

## 7. Gate F — release execution

- [x] Align `pyproject.toml`, `rid.__version__`, `CITATION.cff`, changelog, and release notes at `1.0.0`.
- [x] Build wheel and sdist from the clean, immutable `v1.0.0` release commit.
- [ ] Run `twine check`, inspect metadata and contents, install the exact artifacts in clean environments, and smoke-test all advertised entry points and extras.
- [ ] Archive commit SHA, workflow run URLs, artifact SHA-256 hashes, SBOM, dependency inventory, and release test reports.
- [x] Confirm PyPI Trusted Publishing and GitHub release permissions.
- [x] Obtain explicit owner approval before creating/pushing `v1.0.0`; the tag workflow publishes to GitHub Releases and PyPI.
- [ ] Verify the GitHub Release and PyPI files, then install `ridpy==1.0.0` from public PyPI in fresh environments.
- [x] Publish a limitations statement and cite the exact source commit and artifacts.

**Exit evidence status:** the tag workflow and GitHub Release completed successfully, and the PyPI Trusted Publishing upload job succeeded. The independent public-PyPI installation check and a complete provenance/SBOM archive remain pending.

## 8. Separate scientific v1 validation decision

The software release gate does not waive the scientific criteria in [VALIDATION_AND_RELEASE_GATES.md](research/VALIDATION_AND_RELEASE_GATES.md). The phrase **validated RID research framework v1.0** is reserved for a later decision after independent mathematical review, confirmatory real-data evidence, calibrated uncertainty, retention results, five-module validation, and security/reliability review.

If those scientific criteria are not met, publish RIDPy v1.0.0 only as a stable *experimental research-software release*, and state plainly that the central hypothesis remains unproven. Do not use a package version number to imply scientific validation.

## 9. Current known blockers (snapshot: 2026-12-08)

- The RIDPy 1.0.0 software release is complete. The exact tag is `v1.0.0` at commit `6b3e169dcb3a778f4e1dda1406272ed20704c578d968431bb353467a4b02d283`. Its workflow run [47892466404](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47892466404) completed successfully, including tests, package build, optional-extra checks, GitHub Release creation, and PyPI Trusted Publishing upload.
- The GitHub Release contains `ridpy-1.0.0-py3-none-any.whl` and `ridpy-1.0.0.tar.gz`. A separate clean install from the public PyPI index remains to be recorded.
- The open GOOD-PCBA preregistration (#68) and licensing audit (#67) are research drafts; neither authorizes dataset redistribution or proves an experiment was run.
- The GOOD-PCBA confirmatory RID experiment has not been run; the RID-state-to-GNN forward-pass integration and model-specific intervention semantics remain research work.
- The mathematical specification contains conditional results, not a proof of RID superiority or a complete general theory of learning.
- Independent mathematical, originality, security, licensing, and reliability reviews have not been completed.
- Production database operations and full five-module scientific validation remain open.
- The repository contains an intentionally deferred Rule Book placeholder; do not invent its contents.

Update this section only when a linked artifact, CI run, proof review, experiment, or approval changes the evidence. Keep all negative and incomplete results visible.
