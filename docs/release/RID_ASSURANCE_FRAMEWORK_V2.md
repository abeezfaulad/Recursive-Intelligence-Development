# RID Assurance Framework (RAF) — RIDPy V2

**Status:** Proposed acceptance standard; not approved and no gate passed  
**Scope:** RIDPy V2 software qualification only  
**Introduced:** 2026-12-12  
**Authority boundary:** RAF is independent of the RID Architecture S1–S6 scientific programme

## 1. Purpose and authority

The RID Assurance Framework (RAF) defines evidence required to qualify RIDPy software for a precisely declared release scope. It evaluates whether the shipped software satisfies its mathematical and behavioral contracts, preserves protected state, handles failures safely, and can be reproduced and distributed with trustworthy provenance.

RID has two independent acceptance programmes:

- **RID Architecture scientific programme:** S1–S6 evaluate the research hypotheses and retain their original protocols, sequential dependencies, datasets, results, and status labels.
- **RIDPy software programme:** RAF-1 through RAF-6 evaluate software correctness, engineering behavior, operational controls, compatibility, and release integrity.

Neither programme can approve, replace, or imply passage of the other. RAF does not supersede, rename, reorder, or modify S1–S6. A software test of a retention invariant is not a positive S2 scientific result; synthetic FLIS tests are not S3 scientific validation; software coverage tests are not S5 calibrated harmful-admission evidence.

## 2. Non-negotiable boundaries

1. **No retroactive relabelling.** Failed, mixed, exploratory, not-run, retired, or otherwise limited scientific evidence keeps its recorded status.
2. **No scientific laundering.** RAF passage does not establish scientific superiority, positive transfer, general intelligence, autonomous self-improvement, convergence, or independent replication.
3. **No weakening safeguards.** Existing fail-closed behavior, retention limits, statistical controls, and validation checks must not be bypassed to obtain qualification.
4. **No hidden scope expansion.** Every guarantee is limited to the model class, objective, data, backend, runtime, environment, and operating envelope actually verified.
5. **No release by documentation.** A written policy, test plan, green CI badge, AI review, or unexecuted test is not proof of implementation.
6. **No silent exclusions.** An unsupported feature or platform must be technically unavailable in the release scope and clearly disclosed.
7. **No release authorization by RAF.** RAF evidence does not itself authorize a merge, tag, publication, or package release.

## 3. Outcomes, requirement IDs, and evidence records

Each requirement and gate uses one of these states:

- **PASS:** all mandatory criteria are met by reproducible evidence for the exact declared scope.
- **CONDITIONAL:** a *scope-limited qualification state*, not a waiver. It is permitted only when the excluded feature or environment is technically disabled/inaccessible through supported APIs, omitted from package/runtime configuration where feasible, tested as unavailable, and disclosed in user-facing documentation and release metadata. The remaining supported scope must independently meet every mandatory criterion.
- **PENDING:** evidence is missing, incomplete, unaudited, not independently reviewed, or not rerun on the candidate.
- **FAIL:** a required criterion is violated, a test exposes a defect, or evidence contradicts a claim.

A CONDITIONAL status cannot waive a mandatory safety, retention, transaction-integrity, evidence-integrity, authorization, or artifact-provenance control while the affected capability remains accessible. A critical defect in an available supported capability is FAIL. A feature exclusion cannot convert a known defect into PASS; it can only remove that feature from the supported claim after enforceable exclusion is demonstrated.

The initial machine-readable register is `raf-status.json`. It is a PENDING template only: workflows must never auto-promote a gate, and a human-reviewed evidence record tied to the exact candidate is required for every status change. Scientific S1–S6 statuses are maintained separately.\n\nEvery requirement record must contain:

- Stable requirement ID and gate ID.
- Claim, feature, exact supported scope, and assumptions.
- Source paths and exact candidate commit/tree identity.
- Test ID, exact command/procedure, environment, dependency/runtime versions.
- Raw result and immutable evidence artifact/digest.
- Known limitations, exceptions, and residual risk.
- Reviewer identity, expertise relevant to the claim, review scope, date, and disposition.

Evidence is bound to an immutable source commit and, where applicable, artifact digest. CI is evidence, not an independent correctness or domain review.

## 4. Six assurance gates

### RAF-1 — Mathematical and contract integrity

**Question:** Are all mathematical, statistical, and behavioral guarantees exposed by RIDPy valid within their exact stated assumptions and scope?

Mandatory requirements:

- Maintain the mathematical claim register in `RID_MATHEMATICAL_CLAIM_REGISTER.md`.
- Classify each item as identity, theorem, conditional bound, numerical certificate, statistical guarantee, implementation contract, or empirical observation.
- State definitions, assumptions, domain, quantifiers, proof/derivation, explicit non-claims, and the exact implementation path.
- Distinguish proof validity from numerical implementation correctness. For floating-point computations, assess rounding, overflow/underflow, cancellation, tolerance direction, and outward rounding where a bound is claimed.
- Verify that runtime inputs and model/objective assumptions are checked, or explicitly treat them as caller obligations and narrow the claim accordingly.
- Include boundary tests and known counterexamples. Numerical tests corroborate implementation behavior; they do not replace a proof.
- Require independent human review by a reviewer with relevant mathematical expertise for release-critical formal claims. The reviewer must inspect the proof and implementation correspondence, not merely the summary.
- Remove or narrow any public claim without adequate proof and executable evidence.

**PASS:** Every release-critical public guarantee has a reviewed proof or precise contract, matching implementation evidence, numerical analysis where applicable, and no known counterexample within its declared scope.

**CONDITIONAL:** A model/objective/operating region is excluded only if the exclusion is enforceable and visible; no universal claim may be inferred from a narrow result.

**FAIL:** A guarantee is false within its stated scope, a known counterexample is concealed, or the implementation can emit a certificate outside its assumptions.

### RAF-2 — Algorithmic and implementation correctness

**Question:** Does the shipped implementation satisfy its documented API, algorithm, compatibility, and failure contracts?

Mandatory requirements:

- Run all required tests against the exact release candidate SHA.
- Cover public API contracts, determinism where promised, property-based behavior, malformed/adversarial inputs, numerical boundaries, regression paths, and error handling.
- Test clean installation, import, minimal end-to-end use, and package metadata.
- Maintain the versioned [RIDPy V2 support matrix](RIDPY_V2_SUPPORT_MATRIX.md). The current project metadata declares Python `>=3.10` and classifiers for Python 3.10–3.13; this is a declaration to verify, not proof that every runtime passes. List only operating systems, architectures, dependency combinations, storage backends, and optional features actually tested and supported.
- Test schema migrations and supported historical read formats.
- Preserve the stated scope of Rust/TypeScript finite-set FLIS kernels; do not describe them as full RID or five-module ports.
- Define defect severity and disposition consistently: resolved; non-critical with documented mitigation; feature disabled and excluded; or critical in an available supported capability.

**PASS:** Every declared supported configuration installs and passes its required contract suite on the exact candidate; no critical defect remains in an available supported capability.

**CONDITIONAL:** A platform or optional feature is technically excluded and the exclusion itself is tested and disclosed.

**FAIL:** A required test fails, a declared configuration is broken, or a critical defect affects an available supported capability.

### RAF-3 — Knowledge preservation, transactions, and recovery

**Question:** Can an accepted update preserve each protected task's declared bound and recover correctly from faults?

Mandatory requirements:

- Define protected-task identity, budgets, bounds, update semantics, versioning, reservation, commit, and rollback.
- Bind validation and commit to the same frozen configuration, candidate/evaluator identity, reservation, and raw observations.
- Recompute aggregate and per-task bounds at the commit boundary from the reserved raw observations; never trust caller-provided summaries as proof.
- Reject missing, extra, duplicate, substituted, stale, malformed, replayed, or mismatched task evidence.
- Test transaction atomicity, concurrent reservations and commits, stale-version rejection, process crash/restart, rollback, database integrity, backup/restore, and schema migration.
- Treat checksums as corruption detection, not authentication against a malicious database writer.
- Keep unsupported modes fail-closed and do not advertise their guarantees.

**PASS:** Every advertised persistent backend passes its complete applicable transaction, per-task retention, crash/restart, concurrency, tampering, replay, backup/restore, migration, and rollback matrix.

**CONDITIONAL:** Only named backends/modes that independently pass are supported; other modes are technically disabled or fail closed.

**FAIL:** A candidate can commit despite a protected-task violation, missing evidence, stale state, failed transaction invariant, or a bypassable exclusion.

**Known blocker:** GitHub issue [#176](https://github.com/abeezfaulad/Recursive-Intelligence-Development/issues/176) requires durable per-task reservations, task-bound configuration/digests, correct alpha allocation, exact callback task matching, in-transaction recomputation, v1 read compatibility, and fault/concurrency/replay tests. Sequential SQLite per-task retention remains unsupported and must remain fail-closed until all issue acceptance criteria pass. One-shot per-task support is not a substitute.

### RAF-4 — Adaptation utility and regression characterization

**Question:** Does each advertised feature perform its documented software function, and are its costs and limitations accurately characterized?

Use four non-interchangeable evidence labels:

- **FUNCTIONAL:** documented inputs, outputs, state transitions, errors, and invariants work.
- **ENGINEERING:** runtime, resource use, reliability, compatibility, and operational behavior are measured.
- **SYNTHETIC:** evaluated on generated or controlled data; conclusions are limited to that setup.
- **SCIENTIFIC:** evaluated under the relevant S1–S6 research protocol; only the scientific programme may assign the scientific milestone status.

Mandatory requirements:

- Define each feature's supported workload, input/output contract, reference/no-op behavior, resource envelope, and failure behavior.
- If a performance or utility advantage is advertised, prespecify a relevant baseline, estimand, sample unit, metric, margin, and analysis before observing candidate results.
- Report effect sizes, uncertainty, sample counts, failures, abstentions, negative/neutral outcomes, and resource measurements.
- Retain raw observations and failed-run records subject to data rights and privacy constraints.
- Mark post-hoc analyses exploratory.
- Do not require scientific superiority for basic software correctness; do not imply superiority from functional or synthetic tests.

**PASS:** Documented feature behavior is reproducibly demonstrated, and every advertised performance claim has appropriate prespecified comparative evidence.

**CONDITIONAL:** Evidence supports only a narrow workload or synthetic environment and all claims are restricted to that scope.

**FAIL:** Results are selectively reported, a material regression is concealed, or engineering evidence is represented as scientific validation.

### RAF-5 — Safety, governance, and abuse resistance

**Question:** Does the system enforce its trust boundaries, reject unsafe/unverifiable operations, and preserve an auditable decision record?

Mandatory requirements:

- Maintain the [threat-model and trust-boundary register](RID_THREAT_MODEL.md), identifying assets, trust boundaries, adversary capabilities, authorization, protected operations, resource limits, failure behavior, residual risks, and tests.
- Distinguish:
  1. **Observation integrity:** supplied values are parsed and not silently altered.
  2. **Statistical recomputation:** the decision rule is recomputed from supplied raw observations.
  3. **Source authenticity:** evidence is attributable to the claimed source.
  4. **Sampling independence and holdout freshness:** the sampling design and label boundary justify the claimed statistical assumptions.
  Recomputing observations proves neither source authenticity nor independence nor freshness.
- Caller-declared identifiers, IID assumptions, ranges, and source labels are protocol assertions unless independently verified.
- If independent validation is claimed, require an actually deployed independent custodian/provider, authenticated receipts bound to reservation/task/candidate/configuration/observations, replay rejection, verifiable key identity, and documented key rotation/revocation. A client contract or mock service is not evidence that such a custodian exists.
- If the caller remains the trust authority, disclose that limitation and do not claim independent custody.
- Enforce authorization and resource limits; report accounting gaps. Current partial CPU/wall-clock/callback measurements must not be described as complete GPU, memory, child-process, or energy accounting.
- Make audit records tamper-evident within the declared threat model and test unauthorized modification/replay.
- For features claiming selective or guarded adaptation, prespecify a feature-specific minimum useful-coverage floor and maximum harmful-admission risk, sample-size rationale, independent evaluation unit, and uncertainty procedure before candidate evaluation. Thresholds must be justified before results are seen. Universal abstention (zero useful coverage) fails the useful-operation criterion.
- Require independent human security review for release-critical security claims, with scope and findings recorded.

**PASS:** Required abuse/fault tests pass; trust assumptions are explicit; evidence provenance matches the advertised claim; resource and authorization controls are enforced; applicable prespecified coverage/risk criteria are met; audit records are reconstructable; independent security review is complete.

**CONDITIONAL:** Only a narrowly described threat model/deployment mode is supported and unsupported trust claims are removed. Mandatory controls cannot be waived while the capability remains accessible.

**FAIL:** Unsafe or unauthenticated operations pass a required trust boundary, audit evidence can be silently altered, universal abstention is presented as useful operation, or claims exceed tested controls.

### RAF-6 — Reproducibility, compatibility, and release operations

**Question:** Can an independent operator identify the exact source, reconstruct the declared build, verify the exact distributed artifact, and confirm release authorization?

Mandatory requirements:

- Use the [release evidence manifest](RID_RELEASE_EVIDENCE_MANIFEST.md) and the [executable acceptance matrix](RAF_EXECUTABLE_ACCEPTANCE_MATRIX.md).
- Bind source commit and tree digest, build environment, dependency/lock digest, workflow run IDs, test-result digests, wheel/sdist digests, SBOM, provenance attestation, supported platforms, review records, and release authorization.
- State the reproducibility target honestly: bit-for-bit reproducible output if demonstrated; otherwise reproducible inputs/procedure plus independently verified artifact provenance. Do not conflate these.
- Verify the artifact being published is the exact artifact built and tested from the approved candidate. A source SHA alone does not prove artifact identity.
- Test installation and upgrade/rollback on every declared supported environment.
- Verify branch/tag protections, protected publishing environment, trusted publisher, exact release-SHA binding, and owner authorization. If any required control is inaccessible or unverifiable, publication is blocked.
- Require independent human review of the release evidence bundle and publication plan.

**PASS:** An independent operator can verify the exact source, build inputs, candidate artifact digests, required tests, supported installs, provenance, and authorization; all mandatory operational protections are verified.

**CONDITIONAL:** Only explicitly verified platforms or deployment paths are included, with technical enforcement and user-visible disclosure.

**FAIL:** Artifact/source/test identity is ambiguous, required workflows fail, provenance is missing, or required publication controls are absent or unverifiable.

## 5. Defect severity, exceptions, and release decision

Use one consistent disposition:

- **Resolved:** fix is merged into the candidate and retested.
- **Non-critical residual:** does not violate a mandatory criterion; documented with evidence, owner, mitigation, expiry/review date, and reviewer approval.
- **Excluded capability:** removed/disabled from the supported scope; inaccessibility is tested; public docs and metadata disclose the exclusion.
- **Critical defect in available capability:** FAIL; no exception can waive it.
- **Unknown or unaudited:** PENDING, not PASS.

A stable RIDPy release may be considered only when:

- All mandatory requirements in RAF-1 through RAF-6 are PASS for the declared release scope.
- Any CONDITIONAL scope exclusion is technically enforced and independently checked; it cannot waive a mandatory control for an available capability.
- No mandatory PENDING or FAIL remains.
- The exact candidate and artifact pass the required workflows and manifest checks.
- Independent human reviews are complete, conflict disclosures recorded, and release authorization/protection controls verified separately.

This framework does not require scientific superiority. It does require the package to do what it advertises and to disclose what remains unproven.

## 6. Independent human review and approval authority

AI-generated reviews and CI are supplementary evidence only.

For release-critical requirements:

- The implementer cannot be the sole approver of their own gate.
- Mathematical claims require an independent reviewer with relevant mathematical expertise.
- Security and trust-boundary claims require an independent security reviewer.
- Persistence/transaction claims require a reviewer competent in database/transaction semantics.
- Review records identify the reviewer, relevant expertise, conflicts of interest, exact scope and artifacts inspected, findings, dispositions, and date.
- Reviewers must inspect the evidence artifacts and relevant implementation, not only summaries.
- One reviewer may cover multiple areas only when their competence is documented and no conflict exists; the review record must make the coverage explicit.
- The repository owner/release authority gives final publication authorization only after independent gate reviews and operational controls pass. Owner authorization does not substitute for technical review.

## 7. Change control

- RAF is versioned. Mandatory-criterion changes require rationale, impact analysis, migration note, and review.
- Freeze criteria before evaluating a release candidate. Do not relax thresholds after observing failures.
- Every exception has an owner, expiry/review date, scope, user-visible disclosure, mitigation, residual risk, and independent approval.
- A test can be omitted only when the associated feature is excluded and technically unavailable; it cannot be recorded as passed.
- Do not automatically mark a gate passed from workflow status or machine-readable metadata.
- This proposal does not approve itself, authorize a merge, or authorize a release.

## 8. Separate scientific programme and migration

S1–S6 remain the sequential RID Architecture scientific acceptance programme. Their original protocols, evidence, dataset restrictions, findings, failures, mixed outcomes, and unresolved dependencies remain authoritative. RAF adds a separate RIDPy software qualification programme.

Use the [S1–S6 to RAF crosswalk](RID_S1_S6_TO_RAF_CROSSWALK.md), [mathematical claim register](RID_MATHEMATICAL_CLAIM_REGISTER.md), [threat model](RID_THREAT_MODEL.md), and [support matrix](RIDPY_V2_SUPPORT_MATRIX.md) to make evidence boundaries and scope explicit. Each evidence item is classified as software-only, scientific-only, shared infrastructure, or prohibited for reuse. No retired, consumed, unlicensed, exposed, or otherwise disqualified evaluation data may be reused to manufacture a software or scientific pass.

## 9. Initial status

RAF is proposed and has not been adopted. No RAF gate is passed by this document. All gate and requirement statuses begin PENDING until verified against one exact candidate. Issue #176 remains a known RAF-3 blocker for sequential SQLite per-task retention. General FLIS F-13 remains open; narrow certificates must not be generalized. S1–S6 statuses remain unchanged.
