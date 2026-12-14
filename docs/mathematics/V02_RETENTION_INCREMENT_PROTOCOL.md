# V-02 — Retention Increment Protocol and Joint Uncertainty

**Date:** 14 December 2026  
**Implementation baseline:** `main` at `a74984f3a1b16809673859466a2969855b3eda36fcabbf6e59bf3617c0d079a8`  
**Status:** deterministic telescoping identity verified; statistical cumulative guarantee remains open.

## 1. Deterministic statement

Fix one retention estimand (J_O(S)), defined by an unchanged old-task reference distribution, episode/sampling design, adaptation procedure, and loss. For consecutive committed states (S_{t-1},S_t), define the true increment

$$
r_t=J_O(S_t)-J_O(S_{t-1}).
$$

Then for every finite (T),

$$
J_O(S_T)-J_O(S_0)=\sum_{t=1}^{T}r_t.
$$

If each supplied (b_t) is in fact an upper bound on that exact increment, (r_t\le b_t), then

$$
J_O(S_T)-J_O(S_0)\le\sum_{t=1}^{T}b_t.
$$

This is an exact finite telescoping identity. It does not require statistical independence. Statistical uncertainty enters when the (b_t) are estimated from samples.

## 2. Code path reviewed

- `src/rid/core/retention.py`: documents the fixed-reference/consecutive-increment contract; validates reference ID, budget, candidate uniqueness, versions, and cumulative arithmetic; stores the caller-supplied `damage_upper_bound`.
- `src/rid/engine.py`: passes `evaluation.old_task_damage_ucb` into `append_retention_record` during commit.
- `src/rid/core/evaluation.py`: computes old-task damage means and upper bounds from supplied samples; supports normal-approximation and bounded Hoeffding paths; allocates within-call alpha across aggregate/per-task damage claims.
- `tests/test_retention_ledger.py`: verifies cumulative arithmetic, fixed reference-ID/budget enforcement, commit rejection on cumulative budget overrun, SQLite persistence, and rollback behavior.
- `tests/test_per_task_retention.py`: verifies task-wise budgets and store rejection when a protected task exceeds its budget.

## 3. Important distinctions

### 3.1 The reference ID is not evidence of a fixed estimand

The ledger stores a string `reference_id`. It cannot prove that the identifier denotes the same task population, data version, sampling frame, episode generation, adaptation procedure, metric, and preprocessing across commits. Nor can it prove that a newly supplied batch estimates the consecutive contrast (J_O(S_t)-J_O(S_{t-1})), rather than the cumulative contrast (J_O(S_t)-J_O(S_0)).

### 3.2 Per-round upper bounds need joint coverage

Suppose each round supplies a random upper confidence bound (B_t). A cumulative probabilistic claim requires control of the event

$$
\bigcap_{t=1}^{T}{r_t\le B_t}.
$$

If

$$
P(r_t>B_t\mid\mathcal F_{t-1})\le\alpha_t,
$$

then the union bound gives

$$
P\left(\forall t\le T:r_t\le B_tight)
\ge 1-\sum_{t=1}^{T}\alpha_t.
$$

A fixed per-round confidence level reused indefinitely does not, by itself, provide a fixed familywise error guarantee over an unbounded sequence. A valid implementation needs a predeclared finite-horizon allocation or a time-uniform confidence sequence, with sampling assumptions that remain valid under adaptive commits.

### 3.3 Within-round task-wise correction is not across-round correction

The current evaluator's within-call alpha allocation can account for multiple damage claims in one evaluation. It does not automatically allocate error probability across repeated calls to the non-sequential evaluation path. The sequential commit path has a separate alpha-spending protocol; its use and assumptions must not be inferred merely from the presence of the retention ledger.

### 3.4 Paired measurements must correspond to adjacent states

For each old-task episode unit, candidate and no-change outcomes should be paired under the same task, support set, query unit, and evaluation protocol. The no-change result must correspond to (S_{t-1}), and the candidate result to (S_t). Reusing an original baseline for every generation produces cumulative differences, not consecutive increments; summing those differences is not telescoping.

## 4. Required evidence contract for each committed increment

A confirmatory retention record should bind, before evaluation:

1. Previous and candidate state/version digests (S_{t-1}), (S_t).
2. Fixed retention estimand ID, including data/reference version, task population, metric, preprocessing, adaptation protocol, and episode design.
3. Paired old-task episode IDs and support/query partition identities for both states.
4. Evidence that the measured contrast is candidate minus immediate predecessor, not candidate minus original baseline.
5. Sampling-unit definition, including cluster identity where observations are dependent.
6. Per-round confidence method, declared outcome bounds/assumptions, and allocated (alpha_t).
7. A joint coverage ledger or time-uniform confidence sequence covering all committed rounds.
8. The measured increment, its upper bound, evaluator/config digest, and commit version.

Hashes and IDs help bind artifacts but do not independently prove that the source data were fresh, representative, independent, or untouched.

## 5. Remediation decision

Do not treat the current scalar ledger as a statistical certificate. Keep its current scope as **arithmetic accounting for caller-supplied consecutive-increment upper bounds**.

Before claiming cumulative retention confidence:
- route all repeated commits through a valid sequential alpha-spending or confidence-sequence method;
- bind each retention evaluation to the immediate predecessor version and fixed reference protocol;
- preserve paired episode/sample identities and cluster definitions;
- reject commits when the evidence lacks the required provenance or joint-coverage allocation.

A future schema change may add these fields, but it must be versioned and migrated deliberately. No schema or runtime behavior is changed by this audit note.

## 6. Disposition

**V-02 remains open.** The deterministic telescoping identity and the ledger's arithmetic behavior are supported. The current ledger cannot verify that its scalar inputs are valid consecutive-increment upper bounds, and the ordinary repeated-evaluation path does not establish a joint confidence guarantee across commits. No cumulative statistical retention guarantee is claimed from the ledger alone.


## Paired-loss enforcement addendum

The sequential cumulative-retention callback now requires:
- `retention_predecessor_losses`: loss for the immediately preceding committed state on each reserved old-task unit;
- `retention_candidate_losses`: loss for the proposed candidate on those same units;
- `retention_pair_unit_ids`: IDs exactly matching the reserved `old_task_unit_ids`, in the same order;
- `retention_predecessor_version` and the frozen `retention_estimand_digest`.

The engine computes each observed increment as
`candidate_loss - predecessor_loss`; it no longer relies on a caller-supplied increment vector. If a legacy `old_task_damages` vector is also supplied, it must exactly match the computed differences. Missing pairs, misaligned IDs, or conflicting values cause abstention before commit.

This closes the implementation ambiguity between candidate-minus-immediate-predecessor and candidate-minus-original-baseline at the API boundary. It still cannot prove that the callback actually evaluated both declared states, used the same underlying episode/support/query data, or supplied fresh independent units. Those remain evaluator/provenance obligations and require independent data-pipeline audit.


### V-02 ledger arithmetic hardening

Retention ledger schema v3 now recomputes cumulative increments with exact float-to-Decimal inputs and upward-directed Decimal addition, then converts the total to a float that is never below the Decimal sum. The remaining-budget field is converted downward so it cannot overstate the available budget. Validation requires the recorded cumulative upper bound to equal the deterministic recomputation. This prevents ordinary floating-point summation from rounding the cumulative upper bound downward.
