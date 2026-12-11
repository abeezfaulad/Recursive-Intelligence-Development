# RID proof obligations and formal guarantees

**Date:** 2026-12-11  
**Status:** consolidated proof register; conditional results are not independent certification.  
**Scope:** mathematical and systems claims made by RID's current research design and implementation.  
**Policy:** no implementation test is described as a theorem; no empirical hypothesis is described as proved; no result is called novel without a separate prior-art review.

## 1. Purpose and claim vocabulary

This register answers four different questions for every RID claim:

1. Is the claim a mathematical statement that can be proved?
2. If so, what assumptions are necessary, and where is its proof?
3. Does the current implementation enforce or certify those assumptions?
4. If it is empirical, operational, or historical, what evidence—not an algebraic proof—is required?

Use these dispositions:

- **PROVED (conditional):** a derivation is supplied and follows from stated assumptions.
- **EXACT IDENTITY:** an algebraic identity for the declared finite object.
- **IMPLEMENTED / TESTED:** code and tests exist; this is not a mathematical guarantee.
- **NOT CERTIFIED BY IMPLEMENTATION:** a theorem exists, but the software does not establish its premises.
- **EMPIRICAL — OPEN:** only a preregistered experiment can answer the claim.
- **NOT A PROVABLE UNIVERSAL CLAIM:** the statement is too broad or false without restrictions; replace it with a conditional claim.
- **INDEPENDENT REVIEW PENDING:** an internal proof is not independent verification.

## 2. Theorem inventory: retain existing proofs

The following results already have formal statements and derivations in the linked mathematics/research documents. They should be maintained, audited, and cited—not duplicated or silently strengthened.

| ID | Result | Current disposition | Main assumptions / boundary |
|---|---|---|---|
| P-01 | Boolean-lattice Möbius inversion reconstructs the finite coalition table | EXACT IDENTITY | All coalition values in the declared finite set are supplied. |
| P-02 | Equal allocation of each Möbius dividend gives the Shapley allocation of the declared game | EXACT IDENTITY | Applies to that cooperative game; not causal attribution. |
| P-03 | Fully enumerated permutation variance exactly measures order sensitivity of the declared finite outcomes | EXACT IDENTITY | All permutations, same start state, same intervention set and evaluation protocol. |
| P-04 | Second-order FLIS Taylor remainder | PROVED (conditional) | A corner-consistent C3 relaxation and a valid uniform third-derivative bound over the entire intervention cube. |
| P-05 | Finite-sample coalition/FLIS concentration | PROVED (conditional) | Independent bounded task units, declared ranges, fixed finite coalition family and the stated multiplicity allocation. |
| P-06 | Sequential fresh-validation alpha spending | PROVED (conditional) | Candidate frozen before the round; fresh conditionally independent bounded units within each round; valid deterministic ranges and per-round allocation. |
| P-07 | Distribution-drift adjustment | PROVED (conditional) | A valid total-variation bound between validation and target distributions; the supplied drift bound is not itself certified. |
| P-08 | Fixed-weight graph-operator stability | PROVED (conditional) | Shared fixed weights, shared features/node correspondence and the specified operator/activation bounds. |
| P-09 | Graph-to-ridge few-shot stability composition | PROVED (conditional) | Fixed encoder, Lipschitz readout, bounded support design and the ridge assumptions. |
| P-10 | Finite-horizon nonconvex adaptation stability | PROVED (conditional) | Uniform gradient smoothness and cross-structure gradient discrepancy on the complete trajectory region; no contraction is claimed. |
| P-11 | Learned-encoder graph-to-gradient discrepancy | PROVED (conditional) | Uniform encoder-output and parameter-Jacobian stability plus loss gradient/Hessian bounds. These constants are not currently certified for the active learned models. |
| P-12 | Implicit-function third-derivative bound for a ridge solution map | PROVED (conditional) | C3 stationarity map, unique interior solution, uniformly positive-definite parameter Hessian and uniform derivative bounds. |
| P-13 | Smoothness/descent retention upper bound for a fixed update | PROVED (conditional) | Valid smoothness and gradient-error certificates over the complete update segment; not a measured S2 result. |
| P-14 | Bounded-potential evolution result | PROVED (conditional) | A genuine bounded potential and valid positive increments / risk bounds; current engine does not certify a universal potential. |
| P-15 | Finite-class interaction approximation/separation result | PROVED (conditional) | Precisely specified hypothesis classes, distributions and approximation/separation assumptions; no unrestricted-model superiority. |
| P-16 | Conditional soundness of a decision gate | PROVED (conditional) | The confidence bounds actually cover the declared gain and damage estimands simultaneously. |

**Canonical derivations**

- [M1–M6 formal specification](M1_M6_FORMAL_SPECIFICATION.md)
- [Finite-sample and sequential guarantees](FINITE_SAMPLE_AND_SEQUENTIAL_GUARANTEES.md)
- [Theory audit and replacement programme](RID_THEORY_AUDIT_AND_REPLACEMENT_2026-12-10.md)
- [Six-priority theory closure](RID_THEORY_PRIORITY_CLOSURE_2026-12-10.md)
- [FLIS face-local remainder](FLIS_FACE_LOCAL_REMAINDER.md)
- [S2 local retention bound](S2_LOCAL_RETENTION_BOUND_V2.md)
- [Independent mathematical review packet](INDEPENDENT_REVIEW_PACKET.md)

The proofs above remain conditional and pending independent mathematical review. In particular, a theorem that assumes a certified constant does not certify that constant for a trained neural model.

## 3. New formal result: time-uniform validity of the two-claim alpha-spending schedule

### 3.1 Setup

Let \(\mathcal F_{t-1}\) denote all information available before validation round \(t\). The candidate, evaluator/configuration, declared ranges, sample sizes, and analysis rule for round \(t\) must be \(\mathcal F_{t-1}\)-measurable; in particular, they are frozen before any round-\(t\) validation outcomes are observed.

For claim \(j\in\{1,2\}\), let \(X_{t,j,1},\ldots,X_{t,j,n_{t,j}}\) be its validation observations. Conditional on \(\mathcal F_{t-1}\), assume these observations are independent and satisfy
\[
a_{t,j}\le X_{t,j,i}\le b_{t,j}\quad\text{almost surely}.
\]
Let \(\mu_{t,j}=\mathbb E[X_{t,j,i}\mid\mathcal F_{t-1}]\), where the conditional mean is common within the round. The two claims may use different ranges and sample counts. No independence between claim 1 and claim 2 is required for the union-bound result.

Fix a target familywise error budget \(\delta\in(0,1)\). Allocate to each claim in round \(t\)
\[
\alpha_t=\frac{3\delta}{\pi^2t^2}.
\]
For the sample mean \(\bar X_{t,j}\), define the one-sided Hoeffding radius
\[
r_{t,j}=(b_{t,j}-a_{t,j})
\sqrt{\frac{\log(1/\alpha_t)}{2n_{t,j}}}.
\]
Use \(L_{t,1}=\bar X_{t,1}-r_{t,1}\) for a lower bound on future gain and \(U_{t,2}=\bar X_{t,2}+r_{t,2}\) for an upper bound on old-task damage.

### 3.2 Theorem

**Theorem 3.1 — Time-uniform familywise coverage for two sequential claims.** Under the conditional sampling and pre-round freezing assumptions above,
\[
\Pr\left(
\exists t\ge1:\,
L_{t,1}>\mu_{t,1}
\text{ or }
U_{t,2}<\mu_{t,2}
\right)\le\delta.
\]
Equivalently, with probability at least \(1-\delta\), every round's lower gain bound and upper damage bound simultaneously cover their respective conditional means.

**Proof.** Conditional Hoeffding's inequality gives, for every fixed \(t\) and \(j\),
\[
\Pr(L_{t,1}>\mu_{t,1}\mid\mathcal F_{t-1})\le\alpha_t,
\qquad
\Pr(U_{t,2}<\mu_{t,2}\mid\mathcal F_{t-1})\le\alpha_t.
\]
Taking expectations preserves each unconditional bound. By the union bound over both claims and all rounds,
\[
\begin{aligned}
\Pr(\text{at least one failure})
&\le 2\sum_{t=1}^{\infty}\alpha_t\\
&=\frac{6\delta}{\pi^2}
\sum_{t=1}^{\infty}\frac1{t^2}
=\frac{6\delta}{\pi^2}\cdot\frac{\pi^2}{6}
=\delta.
\end{aligned}
\]
No independence across rounds, or between the two claims, is needed for this union bound. The conditional within-round sampling premise and the fact that the candidate/analysis are frozen before current outcomes are essential. \(\square\)

### 3.3 Consequence for adaptive decisions

The candidate in round \(t\) may depend on all earlier rounds. It may not be selected or modified using the same round's validation outcomes and then treated as if it had been fixed in advance. Under the theorem's premises, a gate that accepts only when
\[
L_{t,1}>0,\qquad U_{t,2}\le b,\qquad
L_{t,1}-\rho U_{t,2}-c>0
\]
has simultaneous statistical support for those inequalities for all rounds, provided \(b,\rho,c\) and the estimands are declared before the relevant outcomes and the bounds are valid for those estimands.

### 3.4 What this theorem does not prove

It does not prove that IDs correspond to independent or representative units; that caller-declared ranges are true; that data are fresh or legally obtained; that the evaluator is honest; that a candidate's effect generalizes beyond the declared distribution; or that the software actually enforces the assumptions. Source authenticity, sample-unit independence, distribution shift, and evaluator correctness remain separate obligations.

## 4. New formal result: sequential-ledger safety as a state-machine invariant

This is a systems theorem, not a claim about probability or model quality. It states exactly what must be shown about an implementation.

### 4.1 Abstract ledger state

Represent a ledger/store state as
\[
S=(q,\delta,h_{\rm cfg},h_{\rm eval},R,U,Q,A,C,V,v),
\]
where:

- \(q\) is the next reservable round index;
- \(\delta\) is the immutable familywise error budget once frozen;
- \(h_{\rm cfg}\) and \(h_{\rm eval}\) are frozen configuration/evaluator identities;
- \(R\) maps each round ID to its frozen candidate/manifest and one-way status (reserved, committed, or abstained);
- \(U\) is the set of consumed validation-unit IDs;
- \(Q\) is the set of consumed validation-source IDs;
- \(A\) maps allocated rounds to their persisted per-claim alpha values;
- \(C\) is the set of committed round IDs;
- \(V\) is the set of all version IDs ever appended;
- \(v\in V\) is the current-version pointer (which may move backward under an explicit rollback).

The abstract protocol has six state-changing operations.

**Reserve(t, candidate, manifest, hashes).** In one atomic transaction, require \(t=q\), require the evaluator/configuration identities to match their frozen values (or freeze them on first use), require every manifest unit ID to be well-formed and absent from \(U\), require every source ID to be well-formed and absent from \(Q\), insert the reservation and all consumed IDs, then set \(q\leftarrow q+1\).

**AllocateAlpha(t, delta).** In one atomic transaction, require that round \(t\) is reserved and has no allocation. Require \(0<delta<1\), and require it to equal the ledger's already-frozen familywise alpha if one exists. If none exists, freeze it. Persist
\[
\delta_t=\frac{6\delta}{\pi^2t^2},\qquad
\alpha_t=\frac{3\delta}{\pi^2t^2}
\]
for that round. A validation callback may be opened only after this transaction succeeds.

**SequentialCommit(t, raw, evaluation, parent).** In one atomic transaction, require that round \(t\) is reserved, has an allocated alpha, and is not finalized; verify that returned raw unit/source IDs and counts exactly match the reserved manifest; recompute the statistical decision from stored raw observations and the frozen per-claim allocation; require the evaluator result to agree with recomputation; require \(parent=v\) and that \(parent\) equals the version recorded at reservation; allocate the fresh version ID \(w=1+\max V\); insert the version with parent \(v\), transition the round to committed, set \(V\leftarrow V\cup\{w\}\), and set \(v\leftarrow w\). If any check fails, the transaction aborts without partially inserting a commit or advancing the current-version pointer.

**Abandon(t).** In one atomic transaction, transition a still-reserved round to abstained without releasing its consumed source or unit IDs. An abstained round cannot be reopened or committed.

**OtherAppend(parent).** An ordinary non-sequential store update appends a new version \(w=1+\max V\) with parent equal to the current pointer \(v\), then sets \(V\leftarrow V\cup\{w\}\) and \(v\leftarrow w\). It does not modify the sequential ledger. Any pending sequential round whose reserved parent is no longer current must fail its stale-version check.

**Rollback(w).** Require \(w\in V\), then set the current pointer \(v\leftarrow w\) without deleting version history, changing the sequential ledger, or reusing a version ID.

### 4.2 Invariant theorem

**Theorem 4.1 — Sequential-ledger and version-history invariants.** Suppose (i) the database provides atomic transactions with serialized conflicting writes and crash-atomic commit semantics for the configured local storage model; (ii) every sequential-ledger mutation passes exclusively through Reserve, AllocateAlpha, SequentialCommit, and Abandon; (iii) every version append and rollback passes through SequentialCommit, OtherAppend, or Rollback; (iv) uniqueness constraints or equivalent transactional checks enforce unique round IDs, source IDs, unit IDs, and version IDs; and (v) SequentialCommit recomputes the decision from the frozen observations, ranges, alpha allocation, and evaluator/configuration identities. Then every reachable state satisfies:

1. **Immutable policy:** the familywise alpha, configuration identity, and evaluator identity never change after their first successful freeze.
2. **Alpha allocation integrity:** each allocated round has exactly one persisted per-claim allocation equal to \(3\delta/(\pi^2t^2)\), derived from the immutable familywise alpha and round index before validation opens.
3. **No unit/source reuse:** no validation-unit or validation-source ID is reserved in two distinct rounds.
4. **At-most-once finalization:** each round makes at most one transition out of reserved; a committed or abstained round cannot be finalized again.
5. **Version identity integrity:** every appended version ID is unique and strictly greater than all previously appended version IDs.
6. **Parent/current integrity:** every appended version records the current version pointer as its parent at append time; a sequential commit additionally requires that this parent equals the version frozen at reservation.
7. **Manifest integrity:** a committed round's observed IDs and counts equal its reservation manifest.
8. **Decision integrity:** the committed decision equals the decision recomputed from the stored raw observations and frozen rule.
9. **Abort atomicity:** a failed reservation, alpha allocation, or commit leaves no partial writes from that transaction; a pre-existing reservation and its consumed IDs remain durable after a failed commit.
10. **Rollback integrity:** rollback changes only the current-version pointer to an existing version; it does not delete history, reuse IDs, or unconsume validation units/sources.

**Proof.** Initially, the version set is \(V=\{0\}\), the current pointer is \(v=0\), and the reservation, unit, source, alpha-allocation, and commit sets are empty. The familywise alpha and evaluator/configuration identities are unset until their first successful freeze. Thus all invariants hold.

For Reserve, the transaction requires the next round index and unchanged (or not-yet-frozen) evaluator/configuration identities. It checks every new unit ID is absent from \(U\) and every source ID is absent from \(Q\) before inserting the reservation and IDs. Atomicity means either all reservation/consumption writes and the round-counter advance occur or none do. Hence no reuse and identity immutability are preserved.

For AllocateAlpha, the transaction requires a reserved round without an allocation. It either freezes the familywise alpha for the first time or checks equality with the already frozen value. It writes the per-claim allocation exactly once as a deterministic function of that alpha and the round index. Atomicity prevents a partial allocation; therefore alpha immutability and allocation integrity are preserved.

For SequentialCommit, the transaction requires a reserved, alpha-allocated, not-yet-finalized round, exact manifest equality, agreement with recomputation, and a parent equal to both the current pointer and the reserved expected version. The unique version ID \(1+\max V\) cannot have appeared previously. The atomic transaction either inserts the version, changes the round to committed, and advances the current pointer together, or rolls all of those writes back. Thus at-most-once finalization, version uniqueness, parent/current integrity, manifest integrity, decision integrity, and abort atomicity are preserved.

For Abandon, only a reserved round can transition to abstained. The operation does not delete the reservation or release any source/unit ID, so no-reuse is preserved and the round cannot later satisfy the precondition for alpha allocation or commit.

For OtherAppend, the new ID \(1+\max V\) is unique and its parent is the current pointer at append time. Any sequential round reserved against an older pointer fails the sequential commit's current/expected-version equality check unless an explicit rollback has restored that exact parent. No sequential reservation, alpha allocation, or consumed ID is altered.

For Rollback, the precondition \(w\in V\) ensures the target exists. Only the current pointer changes; \(V\), all parent links, and all sequential-ledger records remain unchanged. Future appends still use \(1+\max V\), so rollback cannot cause version-ID reuse. By induction over the finite sequence of successful state transitions, all listed invariants hold. \(\square\)

### 4.3 Implementation boundary for PR #150

PR #150 adds a durable sequential-validation reservation/commit path, immutable alpha/configuration/evaluator identities, manifest checks, commit-boundary recomputation, and regression tests. This theorem is the formal contract against which that implementation must be audited.

### 4.4 Code-to-model refinement map for PR #150

The following source mapping is a static inspection of the PR branch. It is not an independent review and does not replace execution of the fault matrix.

| Abstract transition / invariant | Implementation location | Observed enforcement |
|---|---|---|
| Reserve | \`src/rid/lkr/sqlite_store.py::reserve_sequential_round\` | \`BEGIN IMMEDIATE\`; checks expected current version; freezes evaluator/configuration digests; rejects reused source IDs; inserts round and complete unit manifest in the same transaction. |
| Unique units | \`_validated_unit_rows\`, \`_insert_sequential_units\` | Rejects malformed/duplicate IDs and roles; database primary key on \`sequential_units.unit_id\` plus transactional precheck prevents reuse. |
| AllocateAlpha | \`record_sequential_alpha\` | Separate \`BEGIN IMMEDIATE\` transaction; freezes one familywise alpha in metadata; writes per-claim alpha only once for a still-reserved round; checks the round row count. |
| Abandon | \`abstain_sequential_round\` | Requires status \`reserved\`; optionally checks returned units against the manifest; changes status to \`abstained\` without deleting consumed IDs. |
| SequentialCommit | \`apply_sequential_transaction\` | Requires a \`CandidateEvaluation\`; checks candidate/evaluator/configuration identities, stored alpha, manifest, observation counts, recomputes Hoeffding decision from raw observations, compares full evaluation, checks current/expected version, then appends version and marks round committed in one transaction. |
| OtherAppend | \`apply_transaction\` / \`apply\` | Uses \`BEGIN IMMEDIATE\`, expected-version guard, appends a fresh version ID and updates the current pointer in one transaction. |
| Rollback | \`rollback\` | Uses \`BEGIN IMMEDIATE\`; verifies the target version/checksum and changes the current pointer without deleting version history. |
| Reopen integrity | \`verify_integrity\` | Checks version checksums/parent order, sequential alpha schedule, frozen family alpha/evaluator identity, and committed-round to version-parent linkage. |
| Decision-parameter binding | `src/rid/lkr/sqlite_store.py::_sequential_decision_config_digest`, `reserve_sequential_round`, `apply_sequential_transaction` | PR #160 adds a per-round digest for exact gate parameters, persists it atomically with reservation metadata, and checks a recomputed digest before commit. Verification remains pending. |
| Engine ordering | \`src/rid/engine.py::evaluate_and_apply_sequential\` | Discovery precedes reservation; reservation and alpha persistence precede validation callback; returned unit IDs are checked; commit delegates raw observations and frozen identities to the SQLite transaction. |

**Refinement conclusion.** The inspected code has a direct implementation point for each abstract transition, and the SQL schema supplies primary/unique keys for round, source, unit, and version identities. The alpha allocation is intentionally a separate durable transaction after reservation; the abstract model therefore includes \`AllocateAlpha\` as its own transition. Ordinary commits and rollback are also represented because they can change the current-version pointer while a sequential round is pending.

**Remaining code-level qualifications.**

- The database connection is a local SQLite connection. The argument assumes all writes occur through the store API and does not cover a hostile process directly editing the database file or private connection.
- The caller-supplied unit/source IDs are identifiers, not proof of independent clusters, freshness, representative sampling, or provenance.
- The engine checks observed values against declared ranges; it cannot establish that the ranges cover the target population.
- Callback closures, mutable globals, imported/native code, remote services, and external side effects are not fully authenticated by the configuration digest.
- The low-level `apply_sequential_transaction` method checks the supplied engine-configuration digest against frozen metadata, but receives decision parameters (including outcome ranges and retention settings) as separate arguments; it does not independently reconstruct the full engine digest from those arguments. The normal `RIDFramework` path computes/freezes the digest and checks configuration stability, but the store-level guarantee assumes callers do not bypass that framework contract. A stronger store-level refinement would bind the exact gate parameters to the reserved digest or make the low-level commit method inaccessible as a supported public entry point.
- \`patch_factory\`/commit transforms must be side-effect-free; SQLite cannot roll back external effects.
- A local transaction proof does not establish multi-host or distributed correctness.

The theorem does **not** itself certify that every code path satisfies its premises. The implementation audit must verify transaction boundaries, schema uniqueness, transaction isolation, exception/crash behavior, all write paths, and reopen/recovery behavior. CI and fault-injection tests are supporting evidence, not substitutes for this code-to-model refinement proof. SQLite on one local database is not a distributed transaction service, and filesystem/controller corruption is outside the abstract crash model unless separately tested.

## 5. Remaining proof obligations: what is still genuinely open

| ID | Obligation | Why a proof is needed | Closure criterion |
|---|---|---|---|
| O-01 | Active-model graph-to-gradient certificate | S1 stability requires a valid \(\epsilon_t\) bound for the actual learned encoder and optimizer. | Derive architecture-specific constants over the full trajectory region, or explicitly leave the theorem uninstantiated. |
| O-02 | FLIS third-derivative certificate | A Taylor remainder is only useful if its uniform \(M_3\) is valid. | Certified bound for the exact smooth objective, or use exact finite-set FLIS. |
| O-03 | High-order omitted-interaction tail | Truncating FLIS without a valid tail bound can reverse a decision. | Prove a deterministic tail bound under explicit structure, or abstain from certified truncated decisions. |
| O-04 | Numerical and derivative estimation error | Exact-arithmetic proofs do not include autodiff, finite precision, or estimated Hessian error. | Separate and compose validated numerical/statistical error bounds. |
| O-05 | Sampling-unit validity | Unit IDs do not prove independence, freshness, or representative sampling. | A source/cluster sampling design with externally auditable provenance and dependence analysis. |
| O-06 | Commit implementation refinement | The abstract ledger theorem is conditional on every mutation path meeting its state-machine contract. | Line-by-line code mapping, adversarial concurrency/replay tests, process-crash tests, and independent systems review. |
| O-07 | Recursive improvement potential | A convergence claim requires a real bounded potential that increases on every accepted update. | Define a potential over reachable states and prove the update rule increases it under certified estimates; otherwise make no convergence claim. |
| O-08 | Causal meaning of FLIS | A coalition decomposition is not automatically a causal effect. | Define interventions and an identification design; otherwise describe measured interactions only. |
| O-09 | S1 future-task transfer benefit | Whether RID improves unseen-task adaptation is a population-level empirical question. | Preregistered, powered, leakage-free, lawful confirmatory evaluation with matched controls and independent replication. |
| O-10 | S2 retention, S3 attribution, S4 efficiency, S5 operational risk, S6 cross-domain | These are claims about performance in real environments, not consequences of the definitions. | Complete each milestone's separate protocol and acceptance criteria; no theorem can replace the experiments. |
| O-11 | Novelty/originality | Novelty is a comparison against prior art, not an algebraic property. | Systematic literature/patent/code review and precise differentiation; independent review. |
| O-12 | Safety, security, and governance effectiveness | Design principles and rollback mechanisms do not imply absolute safety. | Threat models, formal properties for bounded components, independent security review, and deployment-specific assurance. |
| O-13 | Store-level decision-parameter binding | Implementation proposed in [PR #160](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/160): the store hashes and persists exact gate parameters at reservation, then recomputes the digest at commit. | Pending executable CI, migration/reopen tests, adversarial review, and independent systems review; not yet certified. |

## 6. Claims RID must not make

The following statements are not established by the current mathematics and, in their unrestricted form, cannot be inferred from the definitions or tests:

- “RID universally improves future-task learning.”
- “Similar graph representations always adapt similarly.”
- “FLIS measures causal synergy” without an identification design.
- “RID autonomously improves itself” or “RID converges to an optimum.”
- “A passing CI run proves statistical validity, reliability, safety, or scientific superiority.”
- “A fingerprint proves evaluator honesty, code provenance, or the validity of external dependencies.”
- “A ledger's unique IDs prove statistical independence or data freshness.”
- “A finite synthetic separation proves superiority over unrestricted modern neural models.”
- “The five module interfaces prove five effective or autonomous learning capabilities.”
- “A theorem with assumed constants certifies those constants for a deployed model.”

Use bounded, conditional statements instead.

## 7. Verification and review plan

1. **Proof audit:** independently check every derivation in the canonical documents, including constants, norm choices, quantifiers, and edge cases.
2. **Model-to-code refinement:** map each invariant and theorem premise to exact code locations; mark caller-attested assumptions explicitly.
3. **Adversarial tests:** test counterexamples, boundary values, empty/singleton cases, adaptive selection, replay, stale versions, concurrent writers, crash points, and numerical instability.
4. **Numerical certification:** where constants are computed, use validated bounds rather than sampled gradients or empirical maxima.
5. **Empirical gates:** execute only lawful, preregistered, adequately powered protocols with untouched test units and matched controls.
6. **Independent review:** obtain reviewers who did not author the theorem or implementation; retain their signed dispositions and unresolved objections.

A result moves to “independently reviewed” only after that review exists. No current result is upgraded by this register alone.

## 8. Final status

RID has a substantial body of conditional mathematics. The principal remaining mathematical work is not to invent a universal theorem of intelligence; it is to certify the assumptions of the existing results for actual models, prove high-order approximation limits where used, and formally map the sequential ledger implementation to its state-machine contract. The central scientific claim—improved few-shot transfer to unseen future tasks—remains empirical and NOT ESTABLISHED. S1–S6 must retain their recorded NOT PASSED status until their own acceptance evidence exists.
