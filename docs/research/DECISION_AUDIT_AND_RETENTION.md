# RID decision audit and cumulative retention ledger

## Decision explanations

The public function **rid.explain_candidate_evaluation(evaluation, retention_weight=..., retention_budget=...)** reconstructs the per-candidate decision arithmetic and returns measured means, confidence bounds, conservative net gain, individual gate outcomes, and abstention reasons.

The helper rejects a report if its recorded net score, reasons, or accepted flag do not agree with the supplied policy. It is an internal-consistency audit: the evaluator does not retain raw observations, so the helper cannot recompute sample means or standard errors. It cannot certify normal-approximation coverage, sample independence, absence of leakage, or correctness of the external evaluation protocol.

## FLIS approximation audit

The public function **rid.audit_flis_approximation(approximation)** checks interaction keys, coordinate ranges, finite estimates, and non-negative error bounds. It recomputes the deterministic second-order Taylor remainder formula for every requested interaction.

A successful audit does **not** certify the caller-supplied uniform third-derivative bound. A mathematically certified FLIS interval still requires a valid proof that the stated bound holds over the entire intervention cube, and separate treatment of derivative-estimation and numerical errors.

## Optional cumulative retention ledger

```python
from rid import Candidate, RIDFramework

rid = RIDFramework(
    {"knowledge": "initial"},
    retention_budget=0.10,
    cumulative_retention_budget=0.05,
    retention_reference_id="old-tasks-v1",
)
```

When enabled, each committed update appends its old-task-damage upper bound to the reserved cumulative retention ledger in the versioned knowledge state. A candidate is not committed if the cumulative sum would exceed the configured budget. The ledger is preserved by the in-memory and SQLite version stores, and rollback restores the ledger snapshot belonging to the selected version.

### Required assumptions — important measurement semantics

The `retention_reference_id` identifies one fixed old-task evaluation distribution/dataset **and metric protocol**, not a fixed model snapshot.

For commit t, the supplied observations must estimate the consecutive risk increment

`r_t = J_old(S_t) - J_old(S_{t-1})`

by evaluating the proposed state S_t and its active parent S_{t-1} on comparable old-task episodes from that same fixed evaluation reference (ideally paired on identical episodes/seeds). If each candidate is instead compared only with the original model S_0, the resulting values are cumulative differences, not consecutive increments; **summing them is not a telescoping bound**. In that alternative design, store and gate the latest direct bound on J_old(S_t)-J_old(S_0), rather than adding those direct differences.

Each supplied upper bound must validly cover its consecutive increment, and the bounds across updates must hold simultaneously for the intended sequence. The current normal-approximation evaluator does not provide a time-uniform or distribution-free guarantee. The ledger enforces arithmetic accounting only: its reference ID is metadata and the API cannot verify the evaluator's baseline, episode pairing, data identity, or statistical coverage.

The ledger is opt-in to preserve compatibility with existing workflows. Changing the reference identifier or budget after the first commit is rejected. Concurrent commits from multiple framework instances must be externally serialized; this feature is not a distributed transaction coordinator.

## Reproducibility manifests

The rid-record-run command records:
- full source Git revision;
- integer random seed and user-supplied command string;
- configuration file SHA-256 and size;
- dataset file SHA-256 and size;
- Python, platform, and installed versions of principal optional packages.

Capture a manifest before running an experiment:

```bash
rid-record-run capture \\
  --output run-manifest.json \\
  --config study-config.json \\
  --data train.pt validation.pt \\
  --code-revision FULL_GIT_COMMIT_SHA \\
  --seed 2026 \\
  --command "python -m rid.benchmarks.synthetic --seeds 2026"
```

Verify the recorded inputs later:

```bash
rid-record-run verify \\
  --manifest run-manifest.json \\
  --config study-config.json \\
  --data train.pt validation.pt \\
  --expected-revision FULL_GIT_COMMIT_SHA
```

Manifests are write-once. They record hashes and environment metadata, not dataset contents or private credentials. They are provenance records, not experiment runners; nondeterministic hardware and kernels may prevent bitwise reproduction.
