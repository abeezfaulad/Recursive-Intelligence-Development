import json

import pytest

from rid.benchmarks.preregistration import (
    freeze_preregistration,
    verify_preregistration,
)


REVISION = "a" * 40
PROTOCOL = """# Frozen experiment protocol

## 1. Research question and hypothesis
RID will reduce mean query loss relative to a matched fixed-structure learner.

## 2. Data provenance and eligibility
Dataset versions, source identifiers, licenses, exclusions, and label handling
are specified here.

## 3. Split and episode design
Group-level split keys, support, discovery, validation, retention, and final
query partitions are specified here.

## 4. Frozen methods and compute budget
All methods use matched model capacity, identical task episodes, and a fixed
training budget. Seeds and stopping rules are recorded.

## 5. Outcomes and estimands
The primary outcome is paired RID-minus-control query loss.

## 6. Statistical analysis plan
Cluster bootstrap, confidence intervals, multiplicity correction, and
retention limits are fixed.

## 7. Stopping, exclusions, and reporting
All planned runs, exclusions, failures, and abstentions are reported.

## 8. Sign-off
Author: Research owner
Independent reviewer: Pending external review
Date: 2026-12-06
"""


def test_freeze_and_verify_preregistration(tmp_path):
    protocol = tmp_path / "protocol.md"
    manifest = tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL, encoding="utf-8")
    frozen = freeze_preregistration(
        protocol, manifest, code_revision=REVISION, final_test_unopened=True
    )
    checked = verify_preregistration(protocol, manifest, expected_revision=REVISION)
    assert frozen["protocol_sha256"] == checked["protocol_sha256"]
    assert checked["final_test_unopened_author_attestation"] is True


def test_freeze_is_write_once(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL, encoding="utf-8")
    freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)
    with pytest.raises(FileExistsError):
        freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)


def test_freeze_rejects_unfilled_placeholders(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL + "\nTODO: choose test set")
    with pytest.raises(ValueError, match="placeholder"):
        freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)


def test_freeze_requires_explicit_unopened_attestation(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL)
    with pytest.raises(ValueError, match="attest"):
        freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=False)


def test_verify_detects_protocol_tampering(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL)
    freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)
    protocol.write_text(PROTOCOL + "\nChanged after freeze.")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_preregistration(protocol, manifest)


def test_freeze_requires_full_git_revision(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text(PROTOCOL)
    with pytest.raises(ValueError, match="Git SHA"):
        freeze_preregistration(protocol, manifest, code_revision="main", final_test_unopened=True)


def test_freeze_rejects_missing_required_protocol_sections(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    protocol.write_text("# Short protocol\n\n" + ("Details. " * 50), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required sections"):
        freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)


def test_freeze_rejects_empty_required_section(tmp_path):
    protocol, manifest = tmp_path / "protocol.md", tmp_path / "freeze.json"
    incomplete = PROTOCOL.replace(
        "## 5. Outcomes and estimands\nThe primary outcome is paired RID-minus-control query loss.",
        "## 5. Outcomes and estimands\n",
    )
    protocol.write_text(incomplete, encoding="utf-8")
    with pytest.raises(ValueError, match="empty or too short"):
        freeze_preregistration(protocol, manifest, code_revision=REVISION, final_test_unopened=True)
