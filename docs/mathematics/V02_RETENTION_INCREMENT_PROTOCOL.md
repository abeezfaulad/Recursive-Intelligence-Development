# V-02 — Retention Increment Protocol and Joint Uncertainty

**Date:** 14 December 2026  
**Implementation branch:** `research/foundations-validation-2026-12-14`  
**Status:** conditional sequential assurance path implemented; external sampling/provenance assumptions remain caller obligations.

## 1. Deterministic retention identity

Fix one retention estimand (J_O), including the old-task population, data/reference version, episode design, preprocessing, adaptation procedure, and loss. For consecutive committed states (S_{t-1},S_t), define

$$
r_t=J_O(S_t)-J_O(S_{t-1}).
$$

For every finite (T),

$$
J_O(S_T)-J_O(S_0)=\sum_{t=1}^{T}r_t.
$$

If each (b_t) is a valid upper bound on that same consecutive increment, then

$$
J_O(S_T)-J_O(S_0)\le\sum_{t=1}^{T}b_t.
$$

The identity is deterministic. A probabilistic cumulative guarantee additionally requires simultaneous coverage of every random per-round upper bound.

## 2. Implemented sequential assurance path

Cumulative retention commits are rejected by the one-shot commit API. They must use `evaluate_and_apply_sequential` with a durable SQLite store.

For cumulative retention, the validation callback must return:
- candidate and immediate-predecessor losses on the same reserved old-task units;
- pair-unit IDs exactly matching the reserved old-task manifest, in order;
- the immediately preceding committed version;
- the frozen retention-estimand digest.

The engine computes candidate-minus-predecessor loss differences. It does not accept an unpaired scalar damage vector as the authoritative increment. The engine converts each represented binary64 loss to an exact rational, subtracts the pair exactly, then converts the rational difference to a binary64 upper bound (advancing one ULP only when nearest conversion rounded downward). This does **not** bound numerical error inside the model, prediction, or loss calculations.

The ledger uses schema v3 and records:
- fixed reference and estimand digests;
- predecessor and committed versions;
- predecessor and committed operational-state digests;
- sample-manifest digest;
- per-round damage upper bound and cumulative arithmetic.

Cumulative addition is performed with upward-directed Decimal arithmetic. The stored cumulative bound is converted to a float that is not below the Decimal total; remaining budget is converted downward. The ledger is arithmetic accounting, not an independent statistical certificate.

## 3. Sequential Hoeffding allocation and numerical direction

For positive integer round (t), protocol v2 allocates

$$
\alpha_t=\frac{\alpha}{t(t+1)}.
$$

Since

$$
\sum_{t=1}^{\infty}\frac{1}{t(t+1)}=1,
$$

the total allocation across rounds is exactly (alpha). Each round splits (alpha_t) equally between the future-gain lower-bound claim and the retention-damage upper-bound claim. Therefore the sum of the two one-sided claim error budgets over all rounds is at most (alpha).

The implementation:
1. represents the supplied binary64 familywise alpha as an exact rational;
2. computes the per-claim allocation as an exact rational and converts it downward for persistence and logarithm input;
3. computes sample means as exact rational means of the represented binary64 observations;
4. obtains an upper bound on the Hoeffding radius using Decimal upward rounding, a lower enclosure of (ln(\delta)), and an upper square-root enclosure;
5. converts the future-gain LCB downward and retention-damage UCB upward to binary64.

The durable SQLite protocol version is incremented to v2. Historical protocol-v0/v1 records remain verifiable under their original allocation rule. A database containing legacy sequential rounds cannot mix them with protocol-v2 rounds; a new validation ledger is required. This prevents silently combining two spending schedules in one familywise guarantee.

The empirical-Bernstein helper remains exploratory and is not used to authorize sequential commits. The engine requires the outward-rounded Hoeffding route.

## 4. Assumptions the software cannot prove

The simultaneous coverage statement is conditional on:
- the candidate and evaluator being frozen before fresh validation;
- sampling units being independent conditional on pre-round history;
- cluster-dependent observations being pre-aggregated into valid independent cluster-level units;
- declared outcome ranges being valid for the target population;
- the retention estimand remaining unchanged;
- the callback actually evaluating the stated predecessor and candidate on the same paired units;
- validation data being fresh and not previously exposed through tuning or holdout reuse.

IDs, hashes, callback declarations, and durable reservations bind protocol metadata. They cannot prove independence, representativeness, holdout freshness, or evaluator honesty. A data-pipeline audit or trusted evaluation service is required for those facts.

## 5. Disposition

**V-02 implementation blocker:** addressed for the supported aggregate sequential path. The paired-increment contract, exact alpha-spending schedule, outward-rounded Hoeffding bounds, durable protocol versioning, and conservative ledger arithmetic are implemented.

**Scientific assurance:** conditional, not unconditional. The theorem applies only when the assumptions above hold. Per-task sequential retention remains explicitly unsupported and fails closed. The ordinary ledger alone must not be presented as a confidence certificate.

**Independent review:** pending. The code and mathematical correspondence still require review by a genuinely independent reviewer before V-02 can be labelled independently certified.


## Storage API trust boundary

`SQLiteKnowledgeStore.apply_sequential_transaction` verifies the durable round
reservation, consumes the declared unit IDs, validates the frozen decision
configuration, and recomputes the statistical gate from the arrays it receives.
For a frozen cumulative-retention policy, the transaction also reconstructs
candidate-minus-predecessor differences from the raw paired-loss arrays, checks
that their IDs match the reserved old-task unit set, and verifies that the
appended ledger binds the candidate, predecessor/committed versions, state
digests, and sample-manifest digest.

This closes the caller-supplied-derived-damage mismatch at the storage boundary.
It does **not** authenticate the origin of the raw arrays or prove that the
declared observations were actually measured on those units. Hashes and IDs
bind declarations; they do not prove independence, freshness,
representativeness, or evaluator honesty. Those assumptions still require an
externally controlled evaluation/data-pipeline boundary and auditable source
evidence. This limitation must remain visible in API and release documentation.
