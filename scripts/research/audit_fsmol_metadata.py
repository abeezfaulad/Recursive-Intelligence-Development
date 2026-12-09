#!/usr/bin/env python3
"""Outcome-blind audit of FS-Mol task folds against target metadata.

This utility reads only the versioned task-list JSON and target metadata CSV.
It never opens task datapoint files, molecular labels, support/query examples,
or model predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


FOLDS = ("train", "valid", "test")
PUBLISHED_PAPER_TASK_COUNT = 5120


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_fsmol_metadata(task_list_path: str | Path, target_info_path: str | Path) -> dict[str, Any]:
    task_path = Path(task_list_path)
    metadata_path = Path(target_info_path)
    task_lists = json.loads(task_path.read_text(encoding="utf-8"))
    missing_folds = [fold for fold in FOLDS if fold not in task_lists]
    if missing_folds:
        raise ValueError(f"task list is missing folds: {missing_folds}")

    fold_ids = {fold: [str(value) for value in task_lists[fold]] for fold in FOLDS}
    all_ids = [value for fold in FOLDS for value in fold_ids[fold]]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("task IDs are duplicated across or within folds")

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chembl_id", "target_id", "protein_family", "protein_super_family"}
        missing_columns = sorted(required.difference(reader.fieldnames or []))
        if missing_columns:
            raise ValueError(f"target metadata is missing columns: {missing_columns}")
        metadata_rows = list(reader)

    metadata_by_assay: dict[str, dict[str, str]] = {}
    for row in metadata_rows:
        assay_id = (row.get("chembl_id") or "").strip()
        if not assay_id:
            continue
        if assay_id in metadata_by_assay:
            raise ValueError(f"duplicate chembl_id in target metadata: {assay_id}")
        metadata_by_assay[assay_id] = row

    missing_metadata = sorted(set(all_ids).difference(metadata_by_assay))
    if missing_metadata:
        raise ValueError(
            f"{len(missing_metadata)} task IDs have no target metadata; "
            f"examples: {missing_metadata[:10]}"
        )

    fold_targets: dict[str, set[str]] = {}
    fold_families: dict[str, set[str]] = {}
    fold_summary: dict[str, dict[str, Any]] = {}
    for fold, ids in fold_ids.items():
        targets: set[str] = set()
        families: set[str] = set()
        super_families: set[str] = set()
        missing_family = 0
        for assay_id in ids:
            row = metadata_by_assay[assay_id]
            target_id = (row.get("target_id") or "").strip()
            family = (row.get("protein_family") or "").strip()
            super_family = (row.get("protein_super_family") or "").strip()
            if target_id:
                targets.add(target_id)
            if family:
                families.add(family)
            else:
                missing_family += 1
            if super_family:
                super_families.add(super_family)
        fold_targets[fold] = targets
        fold_families[fold] = families
        fold_summary[fold] = {
            "task_count": len(ids),
            "unique_target_ids": len(targets),
            "unique_protein_families": len(families),
            "unique_protein_super_families": len(super_families),
            "tasks_missing_protein_family": missing_family,
        }

    pairwise: dict[str, dict[str, Any]] = {}
    for left_index, left in enumerate(FOLDS):
        for right in FOLDS[left_index + 1:]:
            key = f"{left}_vs_{right}"
            pairwise[key] = {
                "shared_target_ids": sorted(fold_targets[left] & fold_targets[right]),
                "shared_target_id_count": len(fold_targets[left] & fold_targets[right]),
                "shared_protein_families": sorted(fold_families[left] & fold_families[right]),
                "shared_protein_family_count": len(fold_families[left] & fold_families[right]),
            }

    family_rows = sum(
        1 for row in metadata_rows if (row.get("protein_family") or "").strip()
    )
    super_family_rows = sum(
        1 for row in metadata_rows if (row.get("protein_super_family") or "").strip()
    )
    total_tasks = len(all_ids)
    return {
        "status": "outcome_blind_metadata_only",
        "labels_or_datapoint_files_read": False,
        "published_paper_task_count": PUBLISHED_PAPER_TASK_COUNT,
        "current_task_list_count": total_tasks,
        "task_count_differs_from_paper": total_tasks != PUBLISHED_PAPER_TASK_COUNT,
        "folds": fold_summary,
        "pairwise_overlap": pairwise,
        "metadata": {
            "row_count": len(metadata_rows),
            "unique_assay_ids": len(metadata_by_assay),
            "unique_target_ids": len({
                (row.get("target_id") or "").strip()
                for row in metadata_rows
                if (row.get("target_id") or "").strip()
            }),
            "unique_protein_families": len({
                (row.get("protein_family") or "").strip()
                for row in metadata_rows
                if (row.get("protein_family") or "").strip()
            }),
            "rows_with_protein_family": family_rows,
            "rows_missing_protein_family": len(metadata_rows) - family_rows,
            "rows_with_protein_super_family": super_family_rows,
        },
        "source_files": {
            "task_list": {"path": str(task_path), "sha256": sha256_file(task_path)},
            "target_info": {"path": str(metadata_path), "sha256": sha256_file(metadata_path)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-list", required=True, type=Path)
    parser.add_argument("--target-info", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_fsmol_metadata(args.task_list, args.target_info)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
