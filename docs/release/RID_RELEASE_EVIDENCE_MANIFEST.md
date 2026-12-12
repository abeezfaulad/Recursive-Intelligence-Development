# RIDPy release evidence manifest — specification and template

**Gate:** RAF-6  
**Status:** Required format proposed; no release candidate or artifact is approved by this document.

## 1. Purpose

The manifest binds the exact source, build inputs, CI evidence, output artifacts, supported scope, independent reviews, and release authorization. A source commit alone does not prove that a distributed wheel/sdist was built from it. A successful workflow alone does not prove the published artifact is the tested artifact.

## 2. Required manifest fields

A release candidate manifest must contain the following fields (use explicit `null` only where the field is genuinely not applicable, with a reason):

```yaml
manifest_version: 1
project: ridpy
release_version: "2.0.0"
candidate:
  source_commit_sha: "<full immutable commit SHA>"
  source_tree_digest: "<algorithm>:<digest>"
  dirty_tree: false
build:
  builder_identity: "<workflow or operator identity>"
  workflow_run_ids: []
  build_environment_digest: "<digest or immutable environment reference>"
  python_version: "<exact version>"
  operating_system: "<name and version>"
  architecture: "<architecture>"
  dependency_lock_digest: "<algorithm>:<digest>"
  build_command: "<exact command>"
artifacts:
  wheel:
    filename: "<exact filename>"
    digest: "sha256:<digest>"
  sdist:
    filename: "<exact filename>"
    digest: "sha256:<digest>"
  sbom:
    filename: "<exact filename>"
    digest: "sha256:<digest>"
  provenance_attestation:
    reference: "<immutable attestation reference>"
    digest: "sha256:<digest>"
verification:
  required_workflows:
    - name: "<workflow>"
      run_id: "<run ID>"
      head_sha: "<full SHA>"
      conclusion: "<success>"
      evidence_digest: "sha256:<digest>"
  clean_install_results:
    - environment: "<declared supported environment>"
      artifact_digest: "sha256:<wheel digest>"
      command: "<exact install/test command>"
      result_digest: "sha256:<digest>"
scope:
  supported_python: ["<only verified versions>"]
  supported_platforms: ["<only verified OS/architecture combinations>"]
  enabled_features: ["<verified features>"]
  excluded_features: ["<technically disabled and disclosed features>"]
reviews:
  - requirement_or_gate: "<RAF requirement ID>"
    reviewer: "<human identity>"
    expertise: "<relevant domain>"
    conflict_disclosure: "<none or explanation>"
    evidence_reviewed: ["<immutable artifact references>"]
    disposition: "<approved / changes-required>"
    date: "<ISO-8601>"
authorization:
  release_authority: "<authorized human identity>"
  approved_candidate_sha: "<same full SHA as candidate.source_commit_sha>"
  approved_artifact_digests: ["<exact artifact digests>"]
  protected_environment_verified: false
  trusted_publisher_verified: false
  tag_protection_verified: false
  explicit_publication_authorization: false
```

## 3. Verification rules

- All SHA values and digests must be full and validated, not abbreviated display strings.
- The source tree must be clean and match the recorded commit.
- The build workflow's head SHA must equal the approved candidate SHA.
- Artifact digests must be computed from the exact files distributed.
- Clean-install tests must install the exact artifact digest, not rebuild from source silently.
- SBOM and provenance references must resolve to immutable evidence.
- The supported scope must match the compatibility matrix and public documentation.
- Excluded features must be technically disabled and tested as unavailable.
- Independent reviewers must inspect the exact evidence bundle and record conflicts.
- The release authority must approve the same candidate SHA and artifact digests that are published.
- Any mismatch invalidates the manifest and blocks publication.

## 4. Reproducibility claim

Record whether the release is:
- **BIT-FOR-BIT REPRODUCIBLE:** independent rebuilds produce identical artifact digests, demonstrated by evidence; or
- **INPUT/PROCEDURE REPRODUCIBLE WITH PROVENANCE:** build inputs and procedure are pinned and the produced artifact's provenance is independently verified, but byte-identical rebuilds are not established.

Do not claim bit-for-bit reproducibility unless it has actually been demonstrated.

## 5. Non-authorization

This manifest is an evidence specification, not a release authorization. Empty fields, example values, or a completed template do not pass RAF-6. No tag, publication, or version change is authorized by this file.
