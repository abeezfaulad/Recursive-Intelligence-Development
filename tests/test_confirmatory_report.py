from __future__ import annotations

import hashlib
import json

import pytest

from rid.benchmarks.confirmatory_report import build_confirmatory_analysis_report


def _study(tmp_path):
    outcomes = tmp_path / "outcomes.csv"
    outcomes.write_text(
        "cluster_id,comparator_loss,rid_loss,retention_damage\n"
        "c1,0.8,0.2,0.01\n"
        "c2,0.9,0.3,0.02\n",
        encoding="utf-8",
    )
    prereg = tmp_path / "preregistration.json"
    prereg.write_text(json.dumps({"design": {
        "superiority_margin": 0.0,
        "retention_margin": 0.2,
        "familywise_alpha": 0.05,
        "benefit_bounds": [-1.0, 1.0],
        "retention_bounds": [0.0, 1.0],
        "multiplicity_method": "bonferroni_two_primary",
    }}), encoding="utf-8")
    environment_lock = tmp_path / "requirements.lock"
    environment_lock.write_text("ridpy==2.0.0\n", encoding="utf-8")
    outcomes_hash = hashlib.sha256(outcomes.read_bytes()).hexdigest()
    prereg_hash = hashlib.sha256(prereg.read_bytes()).hexdigest()
    environment_hash = hashlib.sha256(environment_lock.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "study_id": "study-001",
        "source": {
            "commit": "a" * 40,
            "package_version": "2.0.0",
            "environment_lock_sha256": environment_hash,
        },
        "dataset": {
            "name": "example-source",
            "version": "v1",
            "licence": "CC-BY-4.0",
            "terms_reference": "terms-record",
            "provenance_attestation": "review-record-001",
            "custodian": "independent-custodian",
            "untouched_identity_attestation": "identity-audit-001",
        },
        "design": {
            "target_population": "predefined future-task population",
            "independent_cluster_definition": "source-family",
            "primary_comparator": "frozen baseline",
            "primary_metric": "normalized query loss",
            "missingness_policy": "all failed runs retained as failures",
            "stopping_rule": "fixed sample; no interim peeking",
            "multiplicity_method": "bonferroni_two_primary",
            "superiority_margin": 0.0,
            "retention_margin": 0.2,
            "familywise_alpha": 0.05,
            "benefit_bounds": [-1.0, 1.0],
            "retention_bounds": [0.0, 1.0],
        },
        "artifacts": {
            "outcomes_csv": {"path": "outcomes.csv", "sha256": outcomes_hash},
            "preregistration": {"path": "preregistration.json", "sha256": prereg_hash},
            "environment_lock": {"path": "requirements.lock", "sha256": environment_hash},
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, manifest, outcomes, prereg


def test_report_verifies_hashes_and_keeps_claim_boundary(tmp_path):
    manifest_path, _, _, _ = _study(tmp_path)
    report = build_confirmatory_analysis_report(manifest_path)
    assert report["evidence_status"] == "statistical_analysis_only"
    assert report["analysis"]["joint_decision"] in {"PASS", "NOT_ESTABLISHED"}
    assert report["caller_attestations"]["verification"] == "not_independently_verified_by_this_program"
    assert len(report["verified_artifact_hashes"]["outcomes_csv"]) == 64


def test_rejects_unfrozen_manifest(tmp_path):
    manifest_path, manifest, _, _ = _study(tmp_path)
    manifest["status"] = "draft"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="status must be exactly"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_unresolved_preregistration_field(tmp_path):
    manifest_path, manifest, _, _ = _study(tmp_path)
    manifest["design"]["primary_comparator"] = "TBD"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="primary_comparator"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_outcome_hash_mismatch(tmp_path):
    manifest_path, _, outcomes, _ = _study(tmp_path)
    outcomes.write_text(outcomes.read_text(encoding="utf-8") + "c3,0.8,0.2,0.01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_artifact_path_escape(tmp_path):
    manifest_path, manifest, _, _ = _study(tmp_path)
    manifest["artifacts"]["outcomes_csv"]["path"] = "../outside.csv"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="remain inside"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_environment_hash_disagreement(tmp_path):
    manifest_path, manifest, _, _ = _study(tmp_path)
    manifest["source"]["environment_lock_sha256"] = "c" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the verified environment_lock"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_extra_fields_in_csv_rows(tmp_path):
    manifest_path, manifest, outcomes, _ = _study(tmp_path)
    outcomes.write_text(
        "cluster_id,comparator_loss,rid_loss,retention_damage\n"
        "c1,0.8,0.2,0.01,unexpected\n"
        "c2,0.9,0.3,0.02\n",
        encoding="utf-8",
    )
    manifest["artifacts"]["outcomes_csv"]["sha256"] = hashlib.sha256(outcomes.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or extra fields"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_duplicate_manifest_json_keys(tmp_path):
    manifest_path, _, _, _ = _study(tmp_path)
    manifest_path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        build_confirmatory_analysis_report(manifest_path)


def test_rejects_duplicate_preregistration_json_keys(tmp_path):
    manifest_path, manifest, _, prereg = _study(tmp_path)
    prereg.write_text('{"design": {}, "design": {}}', encoding="utf-8")
    manifest["artifacts"]["preregistration"]["sha256"] = hashlib.sha256(prereg.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        build_confirmatory_analysis_report(manifest_path)


def test_preregistration_is_authoritative(tmp_path):
    manifest_path, manifest, _, prereg = _study(tmp_path)
    frozen = json.loads(prereg.read_text(encoding="utf-8"))
    frozen["design"]["superiority_margin"] = 0.1
    prereg.write_text(json.dumps(frozen), encoding="utf-8")
    manifest["artifacts"]["preregistration"]["sha256"] = hashlib.sha256(prereg.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match frozen preregistration"):
        build_confirmatory_analysis_report(manifest_path)


@pytest.mark.parametrize("dataset_name", ["PCBA", "GOOD-PCBA", "OGB-MolHIV", "MolHIV"])
def test_rejects_retired_or_unapproved_dataset_names(tmp_path, dataset_name):
    manifest_path, manifest, _, _ = _study(tmp_path)
    manifest["dataset"]["name"] = dataset_name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="retired or unapproved dataset"):
        build_confirmatory_analysis_report(manifest_path)
