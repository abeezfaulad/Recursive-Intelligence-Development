# RID Assurance Framework (RAF) — RIDPy V2

**Status:** Proposed acceptance standard; not yet approved or passed  
**Scope:** RIDPy V2 software qualification  
**Introduced:** 2026-12-12  
**Supersedes:** S1–S6 only as the *RIDPy V2 software-release checklist*  
**Does not supersede:** scientific research protocols, results, limitations, or claims

## 1. Purpose

The RID Assurance Framework (RAF) defines evidence that must exist before RIDPy V2 can be described as a stable, dependable software release. It separates software engineering qualification from the scientific question of whether RID's structural and recursive methods improve learning on future tasks while preserving prior knowledge.

RAF is deliberately evidence-based. It does not promise that every gate will pass, lower a threshold to obtain a pass, or turn missing evidence into a success. A gate can remain pending or fail. A stable release is blocked while any mandatory software gate is not passed.

## 2. Non-negotiable boundaries

1. **No retroactive relabelling.** Existing S1–S6 outcomes remain exactly as recorded. A failed, mixed, exploratory, or unexecuted experiment stays that way.
2. **No scientific laundering.** RAF passage is not evidence of scientific superiority, positive transfer, general intelligence, autonomous self-improvement, or convergence.
3. **No weakening of safeguards.** Existing fail-closed behavior, retention limits, statistical controls, and validation checks must not be bypassed to obtain a pass.
4. **No hidden scope expansion.** A guarantee applies only to the implementations, assumptions, data, environments, and operating envelope actually verified.
5. **No release by documentation alone.** A written policy is not proof that its requirements are implemented or tested.
6. **No silent release.** Stable publication remains subject to the repository's separate release authorization and operational protections.

## 3. Gate outcomes and evidence records

Every gate receives one of four outcomes:

- **PASS** — all mandatory criteria are met by reproducible evidence for the stated scope.
- **CONDITIONAL** — criteria are met only under explicit, enforceable assumptions or a restricted supported scope. The restriction must be visible to users and in release metadata.
- **PENDING** — evidence is missing, incomplete, unaudited, or not yet rerun.
- **FAIL** — a required criterion is violated, a test exposes a defect, or evidence contradicts the claim.

A gate record must include: requirement ID; claim and scope; assumptions; implementation paths and commit; test/evidence artifact; exact command or procedure; environment and dependency versions; result; known limitations; reviewer; and date. Evidence must be tied to an immutable commit or artifact digest.

A gate is not PASS merely because CI is green. CI is one evidence source, not a substitute for correctness review, scientific review, or operational verification.

## 4. The six RAF gates

### RAF-1 — Mathematical and contract integrity

**Question:** Are the mathematical and behavioral guarantees RIDPy actually exposes valid within their stated scope?

Mandatory criteria:

- Maintain a claim register for every public mathematical guarantee, bound, invariant, safety promise, and protocol-level guarantee.
- For each formal result, state definitions, assumptions, domain, quantifiers, proof or derivation, and explicit non-claims.
- Link each implementation guarantee to the exact code path and tests that exercise it.
- Test boundary cases and counterexamples that distinguish a local/conditional certificate from a global guarantee.
- If an assumption cannot be checked at runtime, label the result conditional and document the caller's responsibility.
- Remove or narrow any public claim that has no adequate proof or executable evidence.

**PASS:** Every guarantee in the V2 public surface has a reviewed proof/contract and matching implementation evidence, or is explicitly narrowed to a supported conditional scope. No known counterexample contradicts a claim within that scope.

**CONDITIONAL:** Unsupported model classes or operating regions are explicitly excluded, and the exclusion is enforceable or clearly surfaced.

**FAIL:** A published guarantee is false within its stated scope, or a known counterexample is concealed.

### RAF-2 — Algorithmic and implementation correctness

**Question:** Does the shipped implementation behave according to its documented contracts?

Mandatory criteria:

- The complete required test suite passes on the release candidate.
- Public APIs have deterministic contract tests where determinism is promised.
- Property-based, adversarial, malformed-input, numerical-boundary, and regression tests cover security- and correctness-critical paths.
- Optional dependencies and supported Python/runtime versions are tested in the declared support matrix.
- Packaging, installation, import, and minimal end-to-end usage work from a clean environment.
- No known critical or high-severity correctness defect remains open without an explicit, approved mitigation and scope restriction.

**PASS:** All required tests and clean-install checks pass; failures are zero or have been classified as non-blocking with documented evidence and approval.

**CONDITIONAL:** A platform or optional feature is explicitly unsupported and excluded from the release claim.

**FAIL:** A required test fails, installation is broken in a declared supported environment, or a critical correctness defect is present.

### RAF-3 — Knowledge preservation, transactions, and recovery

**Question:** Can an accepted update preserve protected prior knowledge and recover safely from interruption?

Mandatory criteria:

- Define protected-task identity, retention budgets, update semantics, versioning, and rollback behavior.
- Candidate evaluation and commit use the same frozen configuration and evidence.
- Recompute safety/retention bounds at the commit boundary from the raw reserved observations; do not trust caller-supplied summaries.
- Reject missing, extra, duplicate, substituted, stale, or malformed task evidence.
- Demonstrate atomicity, serialization/concurrency behavior, crash/restart recovery, replay resistance, stale-version rejection, and rollback.
- If any storage backend cannot enforce the required per-task guarantees, it must fail closed and must not advertise those guarantees.

**PASS:** Every advertised persistent backend passes the complete transaction, per-task retention, crash/restart, concurrency, tampering, and rollback test matrix.

**CONDITIONAL:** Only explicitly listed backends/modes pass; unsupported persistence modes are disabled or fail closed.

**FAIL:** A candidate can commit despite a protected-task violation, missing evidence, stale state, or failed transaction invariant.

**Known blocker at framework introduction:** Issue #176 records that sequential SQLite validation does not yet support durable per-task retention and must remain fail-closed for that configuration until the specified implementation and tests pass. RAF-3 is therefore not presumed passed.

### RAF-4 — Adaptation utility and regression characterization

**Question:** Is the software useful for its declared purpose, and are performance trade-offs and regressions honestly characterized?

Mandatory criteria:

- Define supported tasks, inputs, outputs, baseline behavior, and resource envelope.
- Compare relevant features against a simple baseline or documented no-op/reference behavior using paired, reproducible measurements where appropriate.
- Report effect sizes, uncertainty, sample counts, failures, resource use, and negative or neutral outcomes.
- Separate engineering utility (e.g., correct execution, measurable runtime, API usability) from scientific claims about improved learning.
- A feature need not demonstrate superiority to pass software qualification. If it does not outperform a baseline, the result must be reported plainly and the feature must not be marketed as superior.
- No metric may be selected after observing results without marking the analysis exploratory.

**PASS:** The declared software behavior is demonstrated and its costs, limitations, and baseline comparisons are reproducible. Superiority is not a prerequisite for a software feature's correctness.

**CONDITIONAL:** Utility is demonstrated only for a narrow synthetic or explicitly scoped workload; claims are restricted to that workload.

**FAIL:** Results are selectively reported, the feature causes an undisclosed material regression, or software qualification is used to imply unproven scientific benefit.

### RAF-5 — Safety, governance, and abuse resistance

**Question:** Does the system reject unsafe or unverifiable updates and leave an auditable record?

Mandatory criteria:

- Fail closed on missing, malformed, stale, unauthenticated, or contradictory evidence at trust boundaries.
- Enforce documented resource limits, policy constraints, and authorization boundaries.
- Test harmful updates, retention violations, invalid certificates, replay, tampering, malformed payloads, and budget exhaustion.
- Record enough immutable evidence to reconstruct why a candidate was accepted, rejected, or abstained.
- Measure abstention together with coverage and utility; abstaining on every candidate is not considered a successful safety implementation.
- Document threat model, trust assumptions, residual risks, and unsupported deployment modes.

**PASS:** Required abuse and fail-closed tests pass, audit records are reconstructable, and safety/coverage trade-offs are reported.

**CONDITIONAL:** Deployment is restricted to a clearly documented threat model and operating envelope.

**FAIL:** Unsafe candidates can pass a required gate, audit evidence can be silently altered, or safety claims exceed tested controls.

### RAF-6 — Reproducibility, compatibility, and release operations

**Question:** Can another operator reproduce the release evidence and install the exact artifact safely?

Mandatory criteria:

- Pin and record source commit, build inputs, dependency resolution, runtime matrix, and benchmark/test configuration.
- Build the package from a clean checkout and verify artifact identity and metadata.
- Re-run required CI and release qualification on the exact candidate commit.
- Preserve machine-readable test results, benchmark outputs, and artifact digests.
- Verify supported-platform installation and documented upgrade/rollback procedures.
- Verify release authorization, protected publishing environment, trusted publishing configuration, and tag protections before publication. If an operational control cannot be verified, do not publish.

**PASS:** The exact candidate artifact is reproducibly built and verified, all required workflows pass, and release controls are independently checked.

**CONDITIONAL:** The release is explicitly limited to the verified platforms and deployment path.

**FAIL:** Artifact provenance is ambiguous, required workflows fail, or a required release control is absent or unverifiable.

## 5. Release decision rule

A stable RIDPy V2 release may be considered only when:

- RAF-1 through RAF-6 are PASS, or a documented CONDITIONAL outcome has an explicitly approved and enforceable scope restriction;
- no FAIL or PENDING mandatory criterion remains;
- all open critical/high issues are resolved or formally excluded from the supported scope with a documented mitigation;
- the exact release commit and artifact pass the release workflow;
- release authorization and publishing protections are verified separately.

A conditional pass is not a blanket pass. If the limitation cannot be enforced or made clear to users, treat it as PENDING or FAIL.

This rule does not require scientific superiority. It does require that the package do what it claims, preserve its declared safety properties, and disclose what remains unproven.

## 6. Separate scientific evidence track

The scientific question remains:

> Does RID's structural or recursive adaptation improve learning on future, previously unseen tasks while preserving existing knowledge, under reproducible and independently credible evaluation?

That question requires its own preregistered protocols, lawful independent datasets, leakage controls, valid statistical design, genuine learner integration, independent custody where claimed, and independent review. RAF cannot substitute for any of those requirements.

Scientific findings should retain their original status labels (for example, passed, failed, mixed, exploratory, not run). They must not be converted into RAF gate outcomes or vice versa.

## 7. Governance and change control

- RAF is versioned. Changes to mandatory criteria require a rationale, migration note, and review.
- Criteria must be fixed before evaluating a release candidate; do not relax a criterion after seeing a failure.
- Every exception must identify its scope, owner, expiry/review date, user-visible limitation, and residual risk.
- A test may be waived only when the corresponding feature is removed from the supported release scope; a waiver cannot be used to claim the feature passed.
- AI-generated reviews and CI results are useful evidence but are not independent human approval.
- This document proposes a framework. It does not itself approve RAF, pass any gate, authorize a merge to main, or authorize a release.

## 8. Migration from S1–S6

For RIDPy V2:

- Use RAF-1 through RAF-6 as the proposed software acceptance structure.
- Preserve all S1–S6 protocols, datasets, reports, outcomes, and unresolved questions as historical scientific records.
- Map only genuinely relevant engineering evidence into RAF; do not copy scientific conclusions into software gate results.
- Do not reuse retired, consumed, unlicensed, or otherwise disqualified evaluation data to manufacture a pass.
- Keep the RID Architecture scientific research program distinct from the RIDPy software release program.

## 9. Initial status

At introduction, RAF has **not been evaluated and no RAF gate is passed by this document**. Existing repository evidence must be mapped and independently checked gate by gate. In particular, the known sequential SQLite per-task retention limitation remains an explicit RAF-3 blocker for that mode, and existing S1–S6 scientific results remain unchanged.
