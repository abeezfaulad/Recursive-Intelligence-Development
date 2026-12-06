# Preregistration freeze and verification

RID includes a write-once manifest helper to bind a completed experiment protocol
to a specific source revision and SHA-256 digest.

## Freeze

After completing the preregistration template, verifying dataset terms, choosing
the independent cluster unit, and finalizing the analysis plan, freeze it with:

```bash
rid-freeze-protocol freeze \
  --protocol docs/research/my-experiment-preregistration.md \
  --manifest experiments/preregistration/frozen-manifest.json \
  --code-revision FULL_40_OR_64_CHARACTER_GIT_SHA \
  --confirm-final-test-unopened
```

The freeze helper requires all eight sections in the preregistration template and rejects unfilled placeholders. The manifest is created exclusively: an existing manifest is not overwritten.
It records the protocol digest, code revision, UTC timestamp, and an explicit
author attestation that final-test results remain unopened.

## Verify

```bash
rid-freeze-protocol verify \
  --protocol docs/research/my-experiment-preregistration.md \
  --manifest experiments/preregistration/frozen-manifest.json \
  --expected-revision FULL_40_OR_64_CHARACTER_GIT_SHA
```

Verification detects protocol edits and revision mismatches. It does not prove
that final-test labels were never accessed, that the dataset is independent,
or that the preregistration was publicly timestamped before access. The
unopened-test field is an author attestation, not a technical guarantee.

This tool is research-process infrastructure, not a completed preregistration.
The current RID template still needs study-specific choices and independent
review before any confirmatory experiment is authorized.
