"""Build a statistical report from a frozen, hash-linked study manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from rid.benchmarks.paired_cluster_analysis import analyze_csv_bytes

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_PLACEHOLDERS = {"", "tbd", "todo", "pending", "unknown", "n/a", "none"}
_RETIRED_DATASETS = {"pcba", "good-pcba", "goodpcba", "molhiv", "ogb-molhiv"}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _load_json(raw: bytes, field: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field} must be valid UTF-8 JSON without duplicate keys") from exc


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or value.strip().lower() in _PLACEHOLDERS:
        raise ValueError(f"manifest field {field!r} must be a resolved non-empty string")
    return value.strip()


def _mapping(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"manifest section {field!r} must be an object")
    return value


def _artifact_path(root: Path, record: Any, field: str) -> tuple[Path, str]:
    item = _mapping(record, field)
    relative = Path(_required_text(item.get("path"), f"{field}.path"))
    if relative.is_absolute():
        raise ValueError(f"{field}.path must be relative to the manifest directory")
    root_resolved = root.resolve()
    path = (root_resolved / relative).resolve()
    if not path.is_relative_to(root_resolved):
        raise ValueError(f"{field}.path must remain inside the manifest directory")
    expected = _required_text(item.get("sha256"), f"{field}.sha256").lower()
    if not _SHA256.fullmatch(expected):
        raise ValueError(f"{field}.sha256 must be a 64-character SHA-256 hex digest")
    if not path.is_file():
        raise ValueError(f"{field} artifact does not exist: {relative}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{field} SHA-256 mismatch: expected {expected}, got {actual}")
    return path, actual


def validate_frozen_manifest(manifest: Any) -> dict:
    data = _mapping(manifest, "root")
    if data.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    if data.get("status") is not True and data.get("status") != "frozen":
        raise ValueError("manifest status must be exactly 'frozen'")
    _required_text(data.get("study_id"), "study_id")

    source = _mapping(data.get("source"), "source")
    commit = _required_text(source.get("commit"), "source.commit").lower()
    if not _COMMIT.fullmatch(commit):
        raise ValueError("source.commit must be a 40- or 64-character hexadecimal commit")
    _required_text(source.get("package_version"), "source.package_version")
    lock_hash = _required_text(source.get("environment_lock_sha256"), "source.environment_lock_sha256").lower()
    if not _SHA256.fullmatch(lock_hash):
        raise ValueError("source.environment_lock_sha256 must be a SHA-256 digest")

    dataset = _mapping(data.get("dataset"), "dataset")
    dataset_name = _required_text(dataset.get("name"), "dataset.name").casefold().replace("_", "-")
    if dataset_name in _RETIRED_DATASETS:
        raise ValueError("retired or unapproved dataset source is not permitted in this report")
    for key in ("version", "licence", "terms_reference", "provenance_attestation",
                "custodian", "untouched_identity_attestation"):
        _required_text(dataset.get(key), f"dataset.{key}")

    design = _mapping(data.get("design"), "design")
    for key in ("target_population", "independent_cluster_definition",
                "primary_comparator", "primary_metric", "missingness_policy",
                "stopping_rule", "multiplicity_method"):
        _required_text(design.get(key), f"design.{key}")
    if design["multiplicity_method"] != "bonferroni_two_primary":
        raise ValueError("this implementation supports only bonferroni_two_primary")

    try:
        superiority_margin = float(design["superiority_margin"])
        retention_margin = float(design["retention_margin"])
        alpha = float(design["familywise_alpha"])
        benefit_bounds = tuple(float(x) for x in design["benefit_bounds"])
        retention_bounds = tuple(float(x) for x in design["retention_bounds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("design margins, alpha, and two-element bounds must be numeric") from exc
    numbers = (superiority_margin, retention_margin, alpha, *benefit_bounds, *retention_bounds)
    if (len(benefit_bounds) != 2 or len(retention_bounds) != 2
            or not all(math.isfinite(x) for x in numbers)):
        raise ValueError("design numeric values must be finite and bounds must each have two values")
    if not 0 < alpha < 1:
        raise ValueError("design.familywise_alpha must be strictly between 0 and 1")
    if benefit_bounds[0] >= benefit_bounds[1] or retention_bounds[0] >= retention_bounds[1]:
        raise ValueError("each outcome bound must have lower < upper")
    return {
        "superiority_margin": superiority_margin,
        "retention_margin": retention_margin,
        "alpha": alpha,
        "benefit_bounds": benefit_bounds,
        "retention_bounds": retention_bounds,
    }


def build_confirmatory_analysis_report(manifest_path: str | Path) -> dict:
    """Verify frozen artifacts and analyze the exact verified outcome bytes.

    Dataset and custody fields remain caller attestations; this function does
    not authenticate provenance, rights, independent clusters, or holdout custody.
    """
    manifest_file = Path(manifest_path).resolve()
    raw_manifest = manifest_file.read_bytes()
    manifest = _load_json(raw_manifest, "manifest")
    analysis_config = validate_frozen_manifest(manifest)
    root = manifest_file.parent
    artifacts = _mapping(manifest.get("artifacts"), "artifacts")

    outcomes_path, outcomes_hash = _artifact_path(root, artifacts.get("outcomes_csv"), "artifacts.outcomes_csv")
    prereg_path, prereg_hash = _artifact_path(root, artifacts.get("preregistration"), "artifacts.preregistration")
    _, environment_hash = _artifact_path(root, artifacts.get("environment_lock"), "artifacts.environment_lock")
    if environment_hash != manifest["source"]["environment_lock_sha256"].lower():
        raise ValueError("source.environment_lock_sha256 does not match the verified environment_lock artifact")

    prereg = _mapping(_load_json(prereg_path.read_bytes(), "preregistration artifact"), "preregistration root")
    prereg_design = _mapping(prereg.get("design"), "preregistration.design")
    manifest_design = _mapping(manifest.get("design"), "design")
    for key in ("superiority_margin", "retention_margin", "familywise_alpha",
                "benefit_bounds", "retention_bounds", "multiplicity_method"):
        if key not in prereg_design or prereg_design[key] != manifest_design.get(key):
            raise ValueError(f"manifest design.{key} does not match frozen preregistration artifact")

    outcomes_bytes = outcomes_path.read_bytes()
    if hashlib.sha256(outcomes_bytes).hexdigest() != outcomes_hash:
        raise ValueError("outcomes CSV changed after artifact verification")
    result = analyze_csv_bytes(
        outcomes_bytes,
        filename=outcomes_path.name,
        superiority_margin=analysis_config["superiority_margin"],
        retention_margin=analysis_config["retention_margin"],
        alpha=analysis_config["alpha"],
        benefit_bounds=analysis_config["benefit_bounds"],
        retention_bounds=analysis_config["retention_bounds"],
    )
    return {
        "report_schema_version": 1,
        "evidence_status": "statistical_analysis_only",
        "study_id": manifest["study_id"],
        "manifest": {
            "filename": manifest_file.name,
            "sha256": hashlib.sha256(raw_manifest).hexdigest(),
            "declared_status": manifest["status"],
        },
        "verified_artifact_hashes": {
            "outcomes_csv": outcomes_hash,
            "preregistration": prereg_hash,
            "environment_lock": environment_hash,
        },
        "caller_attestations": {
            "dataset_provenance_and_licence": manifest["dataset"]["provenance_attestation"],
            "untouched_identity_set": manifest["dataset"]["untouched_identity_attestation"],
            "custodian": manifest["dataset"]["custodian"],
            "verification": "not_independently_verified_by_this_program",
        },
        "analysis": result,
        "claim_boundary": [
            "A statistical PASS is not proof of dataset legality, independence, or untouched status.",
            "File hashes establish byte identity only; they do not authenticate who produced an artifact.",
            "This program cannot inspect callback closures, enforce a query-label firewall, or certify runner correctness.",
            "A confirmatory claim still requires independent review and custodian verification under the frozen protocol.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="path to the frozen JSON study manifest")
    parser.add_argument("--output", help="write the JSON report to this path")
    args = parser.parse_args()
    report = build_confirmatory_analysis_report(args.manifest)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
