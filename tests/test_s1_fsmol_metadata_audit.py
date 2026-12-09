import csv
import json

import pytest

from scripts.research.audit_fsmol_metadata import audit_fsmol_metadata


def _write_inputs(tmp_path, task_lists, rows):
    task_path = tmp_path / "tasks.json"
    task_path.write_text(json.dumps(task_lists), encoding="utf-8")
    metadata_path = tmp_path / "target_info.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["chembl_id", "target_id", "protein_family", "protein_super_family"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return task_path, metadata_path


def test_audit_reports_target_and_family_overlap_without_reading_labels(tmp_path):
    tasks, metadata = _write_inputs(
        tmp_path,
        {"train": ["A1", "A2"], "valid": ["B1"], "test": ["C1"]},
        [
            {"chembl_id": "A1", "target_id": "T1", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "A2", "target_id": "T2", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "B1", "target_id": "T3", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "C1", "target_id": "T1", "protein_family": "protease", "protein_super_family": "enzyme"},
        ],
    )
    result = audit_fsmol_metadata(tasks, metadata)
    assert result["status"] == "outcome_blind_metadata_only"
    assert result["labels_or_datapoint_files_read"] is False
    assert result["current_task_list_count"] == 4
    assert result["folds"]["train"]["unique_target_ids"] == 2
    assert result["pairwise_overlap"]["train_vs_test"]["shared_target_ids"] == ["T1"]
    assert result["pairwise_overlap"]["train_vs_valid"]["shared_protein_families"] == ["kinase"]


def test_audit_counts_missing_family_annotations(tmp_path):
    tasks, metadata = _write_inputs(
        tmp_path,
        {"train": ["A1"], "valid": ["B1"], "test": ["C1"]},
        [
            {"chembl_id": "A1", "target_id": "T1", "protein_family": "", "protein_super_family": ""},
            {"chembl_id": "B1", "target_id": "T2", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "C1", "target_id": "T3", "protein_family": "protease", "protein_super_family": "enzyme"},
        ],
    )
    result = audit_fsmol_metadata(tasks, metadata)
    assert result["folds"]["train"]["tasks_missing_protein_family"] == 1
    assert result["metadata"]["rows_missing_protein_family"] == 1


def test_audit_rejects_duplicate_task_ids(tmp_path):
    tasks, metadata = _write_inputs(
        tmp_path,
        {"train": ["A1"], "valid": ["A1"], "test": ["C1"]},
        [
            {"chembl_id": "A1", "target_id": "T1", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "C1", "target_id": "T3", "protein_family": "protease", "protein_super_family": "enzyme"},
        ],
    )
    with pytest.raises(ValueError, match="duplicated"):
        audit_fsmol_metadata(tasks, metadata)


def test_audit_rejects_missing_metadata(tmp_path):
    tasks, metadata = _write_inputs(
        tmp_path,
        {"train": ["A1"], "valid": ["B1"], "test": ["C1"]},
        [
            {"chembl_id": "A1", "target_id": "T1", "protein_family": "kinase", "protein_super_family": "enzyme"},
            {"chembl_id": "C1", "target_id": "T3", "protein_family": "protease", "protein_super_family": "enzyme"},
        ],
    )
    with pytest.raises(ValueError, match="no target metadata"):
        audit_fsmol_metadata(tasks, metadata)
