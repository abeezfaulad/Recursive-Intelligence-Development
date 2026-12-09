"""Outcome-blind ToxCast S1 preflight for scaffold-disjoint few-shot transfer.

This module freezes task-identity and compound-scaffold allocations before
confirmatory query labels are read. Only training-side labels are parsed for
support feasibility and support-set construction. Query labels are not parsed
or summarized by this preflight.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable


DEFAULT_SMILES_COLUMN = "smiles"
DEFAULT_ID_COLUMN = "compound_id"
DEFAULT_SCAFFOLD_COLUMN = "scaffold_id"
DEFAULT_MIN_CONFIRMATORY_SUPPORT_TASKS = 80


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_key(seed: int, namespace: str, value: str) -> str:
    payload = f"RID-S1-TOXCAST-v1|{seed}|{namespace}|{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_metadata(
    path: Path, metadata_columns: list[str]
) -> tuple[list[str], list[dict[str, str | None]]]:
    """Read only compound metadata columns; never materialize query labels."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise ValueError("input CSV must have a header") from exc
        if not headers or len(set(headers)) != len(headers):
            raise ValueError("input CSV must have unique, non-empty column names")
        selected = {
            name: headers.index(name) for name in metadata_columns if name in headers
        }
        rows: list[dict[str, str | None]] = []
        for row_number, values in enumerate(reader, start=2):
            if len(values) > len(headers):
                raise ValueError(f"CSV row {row_number} has more fields than the header")
            rows.append({
                name: values[index] if index < len(values) else None
                for name, index in selected.items()
            })
        if not rows:
            raise ValueError("input CSV must contain at least one compound")
        return list(headers), rows


def _read_training_labels(
    path: Path, task_names: list[str], training_row_indices: set[int]
) -> dict[int, dict[str, str | None]]:
    """Access label cells only for rows already assigned to the training split."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        headers = next(reader, None)
        if headers is None:
            raise ValueError("input CSV must have a header")
        if any(task not in headers for task in task_names):
            raise ValueError("task columns changed between metadata and label passes")
        task_indices = {task: headers.index(task) for task in task_names}
        result: dict[int, dict[str, str | None]] = {}
        for row_index, values in enumerate(reader):
            if row_index not in training_row_indices:
                continue
            if len(values) > len(headers):
                raise ValueError(f"training CSV row {row_index + 2} has extra fields")
            result[row_index] = {
                task: values[index] if index < len(values) else None
                for task, index in task_indices.items()
            }
        if set(result) != training_row_indices:
            raise ValueError("training label pass did not cover every training compound")
        return result

def _rdkit_scaffolds(
    smiles_values: Iterable[str],
) -> tuple[list[str | None], list[str | None], list[dict[str, str | int]]]:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ImportError(
            'RDKit is required to derive Bemis-Murcko scaffolds. '
            'Install with python -m pip install "ridpy[toxcast]". '
            "Alternatively, provide an audited scaffold column."
        ) from exc

    canonical: list[str | None] = []
    scaffolds: list[str | None] = []
    invalid: list[dict[str, str | int]] = []
    for row_index, smiles in enumerate(smiles_values):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            canonical.append(None)
            scaffolds.append(None)
            invalid.append({
                "row_index": row_index,
                "csv_row_number": row_index + 2,
                "reason": "rdkit_parse_or_sanitization_failed",
            })
            continue
        canonical_smiles = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
        scaffold_molecule = MurckoScaffold.GetScaffoldForMol(molecule)
        scaffold = Chem.MolToSmiles(
            scaffold_molecule, canonical=True, isomericSmiles=True
        )
        # Empty Murcko scaffolds are common for acyclic molecules. Keep each
        # distinct acyclic structure in its own group rather than one giant group.
        if not scaffold:
            scaffold = f"ACYCLIC::{canonical_smiles}"
        canonical.append(canonical_smiles)
        scaffolds.append(scaffold)
    return canonical, scaffolds, invalid

def _allocate_scaffolds(scaffolds: list[str], seed: int) -> dict[str, str]:
    unique = sorted(set(scaffolds))
    if len(unique) < 20:
        raise ValueError("at least 20 distinct scaffold groups are required")
    ranked = sorted(unique, key=lambda value: _stable_key(seed, "scaffold", value))
    n_train = int(math.floor(0.70 * len(ranked)))
    n_discovery = int(math.floor(0.10 * len(ranked)))
    n_validation = int(math.floor(0.10 * len(ranked)))
    if min(n_train, n_discovery, n_validation) < 1:
        raise ValueError("not enough scaffold groups for four-way split")
    return {
        scaffold: (
            "train" if index < n_train else
            "discovery" if index < n_train + n_discovery else
            "validation" if index < n_train + n_discovery + n_validation else
            "confirmatory"
        )
        for index, scaffold in enumerate(ranked)
    }


def _allocate_tasks(
    task_names: list[str],
    seed: int,
    task_group_mapping: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    if len(task_names) < 20:
        raise ValueError("at least 20 assay tasks are required")
    if len(set(task_names)) != len(task_names):
        raise ValueError("assay task names must be unique")
    if task_group_mapping is None:
        task_to_group = {task: task for task in task_names}
    else:
        if set(task_group_mapping) != set(task_names):
            raise ValueError("task-group mapping must cover exactly the declared assay tasks")
        task_to_group = {}
        for task, group in task_group_mapping.items():
            normalized = str(group).strip()
            if not normalized:
                raise ValueError(f"task group for {task!r} must be non-empty")
            task_to_group[task] = normalized

    group_members: dict[str, list[str]] = {}
    for task, group in task_to_group.items():
        group_members.setdefault(group, []).append(task)
    unique_groups = sorted(group_members)
    if len(unique_groups) < 20:
        raise ValueError("at least 20 independent task groups are required")

    # Balance by task count rather than by number of groups. A single assay
    # identity can contain many endpoint columns; group-count allocation can
    # accidentally place a large assay in one split and starve another split.
    target_proportions = {
        "meta_train": 0.50,
        "development": 0.25,
        "confirmatory": 0.25,
    }
    total_tasks = len(task_names)
    target_counts = {
        role: total_tasks * proportion
        for role, proportion in target_proportions.items()
    }
    assigned_counts = {role: 0 for role in target_proportions}
    ranked_groups = sorted(
        unique_groups,
        key=lambda group: (
            -len(group_members[group]),
            _stable_key(seed, "task-group", group),
        ),
    )
    group_roles: dict[str, str] = {}
    for group in ranked_groups:
        # Place each intact group in the split with the largest relative
        # remaining task-count deficit. Hash tie-breaks make the allocation
        # deterministic and independent of all label values.
        def role_key(role: str) -> tuple[float, str]:
            deficit = (target_counts[role] - assigned_counts[role]) / target_counts[role]
            return (-deficit, _stable_key(seed, "task-role", f"{group}|{role}"))

        selected_role = min(target_proportions, key=role_key)
        group_roles[group] = selected_role
        assigned_counts[selected_role] += len(group_members[group])

    task_roles = {
        task: group_roles[task_to_group[task]] for task in task_names
    }
    return task_roles, group_roles, task_to_group


def _parse_training_label(value: str | None, *, row_id: str, task: str) -> int | None:
    if value is None:
        return None
    normalized = value.strip()
    if normalized in {"", "NA", "NaN", "nan", "null", "None", "-1"}:
        return None
    try:
        numeric = float(normalized)
    except ValueError as exc:
        raise ValueError(
            f"non-numeric training label for compound {row_id!r}, task {task!r}"
        ) from exc
    if numeric not in (0.0, 1.0):
        raise ValueError(
            f"observed training label must be 0 or 1 for compound {row_id!r}, "
            f"task {task!r}; got {normalized!r}"
        )
    return int(numeric)


def _select_support(
    training_labels: dict[int, dict[str, str | None]],
    task_names: list[str],
    row_ids: list[str],
    scaffolds: list[str],
    seed: int,
    shots_per_class: int,
) -> tuple[dict[str, list[str]], dict[str, dict]]:
    train_indices = sorted(training_labels)
    support_sets: dict[str, list[str]] = {}
    audit: dict[str, dict] = {}
    for task in task_names:
        by_class: dict[int, dict[str, list[int]]] = {0: {}, 1: {}}
        for index in train_indices:
            label = _parse_training_label(
                training_labels[index][task], row_id=row_ids[index], task=task
            )
            if label is not None:
                by_class[label].setdefault(scaffolds[index], []).append(index)

        positive_candidates = sorted(
            by_class[1],
            key=lambda scaffold: _stable_key(seed, f"support:{task}:1", scaffold),
        )
        selected_positive_scaffolds = positive_candidates[:shots_per_class]
        negative_candidates = sorted(
            set(by_class[0]) - set(selected_positive_scaffolds),
            key=lambda scaffold: _stable_key(seed, f"support:{task}:0", scaffold),
        )
        selected_negative_scaffolds = negative_candidates[:shots_per_class]
        class_counts = {
            "1": len(by_class[1]),
            "0": len(by_class[0]),
        }

        selected: list[str] = []
        for label, chosen_scaffolds in (
            (1, selected_positive_scaffolds),
            (0, selected_negative_scaffolds),
        ):
            for scaffold in chosen_scaffolds:
                indices = sorted(
                    by_class[label][scaffold],
                    key=lambda index: _stable_key(
                        seed, f"support-row:{task}:{label}", row_ids[index]
                    ),
                )
                selected.append(row_ids[indices[0]])

        feasible = (
            len(selected_positive_scaffolds) == shots_per_class
            and len(selected_negative_scaffolds) == shots_per_class
            and not set(selected_positive_scaffolds).intersection(selected_negative_scaffolds)
            and len(selected) == 2 * shots_per_class
            and len(set(selected)) == len(selected)
        )
        audit[task] = {
            "training_positive_scaffold_count": class_counts["1"],
            "training_negative_scaffold_count": class_counts["0"],
            "selected_positive_scaffold_ids": selected_positive_scaffolds,
            "selected_negative_scaffold_ids": selected_negative_scaffolds,
            "support_feasible": bool(feasible),
        }
        if feasible:
            support_sets[task] = selected
    return support_sets, audit


def build_toxcast_preflight(
    csv_path: str | Path,
    *,
    expected_sha256: str,
    seed: int = 20261209,
    smiles_column: str = DEFAULT_SMILES_COLUMN,
    id_column: str = DEFAULT_ID_COLUMN,
    scaffold_column: str = DEFAULT_SCAFFOLD_COLUMN,
    task_columns: list[str] | None = None,
    task_group_mapping: dict[str, str] | None = None,
    shots_per_class: int = 5,
    minimum_confirmatory_support_tasks: int = DEFAULT_MIN_CONFIRMATORY_SUPPORT_TASKS,
    output_path: str | Path | None = None,
) -> dict:
    """Create a frozen S1 task/scaffold manifest without reading query labels.

    Task groups are allocated intact by deterministic task-count balancing,
    with SHA-256 tie-breaks, before any label values are parsed. Compound
    scaffolds are allocated independently of labels.
    Only rows assigned to the training compound partition are label-parsed.
    """
    source = Path(csv_path)
    actual_sha256 = sha256_file(source)
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"dataset SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    if seed < 0 or shots_per_class < 1 or minimum_confirmatory_support_tasks < 1:
        raise ValueError("seed must be non-negative and task/support minima positive")

    metadata_columns = list(dict.fromkeys(
        (smiles_column, id_column, scaffold_column)
    ))
    headers, rows = _read_metadata(source, metadata_columns)
    if smiles_column not in headers:
        raise ValueError(f"missing SMILES column {smiles_column!r}")
    if task_columns is None:
        excluded = {smiles_column, id_column, scaffold_column, "cid", "name"}
        task_columns = [name for name in headers if name not in excluded]
    if not task_columns or any(name not in headers for name in task_columns):
        raise ValueError("task_columns must name at least one existing label column")
    if len(set(task_columns)) != len(task_columns):
        raise ValueError("task_columns must be unique")

    smiles = [str(row[smiles_column] or "").strip() for row in rows]
    if any(not value for value in smiles):
        raise ValueError("SMILES values must be non-empty")

    invalid_smiles_exclusions: list[dict[str, str | int]] = []
    original_row_indices = list(range(len(rows)))
    if scaffold_column in headers and all((row[scaffold_column] or "").strip() for row in rows):
        scaffolds = [(row[scaffold_column] or "").strip() for row in rows]
        canonical = None
    else:
        canonical_all, scaffold_all, invalid_smiles_exclusions = _rdkit_scaffolds(smiles)
        valid_indices = [
            index for index, scaffold in enumerate(scaffold_all) if scaffold is not None
        ]
        for item in invalid_smiles_exclusions:
            row_index = int(item["row_index"])
            item["compound_id"] = (
                str(rows[row_index][id_column]).strip()
                if id_column in headers and rows[row_index][id_column]
                else f"row:{row_index}"
            )
            item["smiles_sha256"] = hashlib.sha256(
                smiles[row_index].encode("utf-8")
            ).hexdigest()
        rows = [rows[index] for index in valid_indices]
        smiles = [smiles[index] for index in valid_indices]
        canonical = [str(canonical_all[index]) for index in valid_indices]
        scaffolds = [str(scaffold_all[index]) for index in valid_indices]
        original_row_indices = valid_indices
        if not rows:
            raise ValueError("no valid SMILES remain after label-blind RDKit filtering")

    if id_column in headers and all((row[id_column] or "").strip() for row in rows):
        row_ids = [(row[id_column] or "").strip() for row in rows]
    elif canonical is not None:
        row_ids = canonical
    else:
        row_ids = [f"row:{original_row_indices[index]}" for index in range(len(rows))]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError(
            "compound identifiers are not unique; deduplicate compounds before splitting"
        )

    scaffold_split = _allocate_scaffolds(scaffolds, seed)
    task_roles, task_group_roles, task_to_group = _allocate_tasks(
        task_columns, seed, task_group_mapping
    )
    training_row_indices = {
        index for index, scaffold in enumerate(scaffolds)
        if scaffold_split[scaffold] == "train"
    }
    training_source_indices = {
        original_row_indices[index] for index in training_row_indices
    }
    source_training_labels = _read_training_labels(
        source, task_columns, training_source_indices
    )
    training_labels = {
        index: source_training_labels[original_row_indices[index]]
        for index in training_row_indices
    }
    support_sets, support_audit = _select_support(
        training_labels, task_columns, row_ids, scaffolds,
        seed, shots_per_class,
    )

    confirmatory_tasks = [
        task for task, role in task_roles.items() if role == "confirmatory"
    ]
    eligible_confirmatory = [
        task for task in confirmatory_tasks if support_audit[task]["support_feasible"]
    ]
    meta_train_tasks = [
        task for task, role in task_roles.items() if role == "meta_train"
    ]
    development_tasks = [
        task for task, role in task_roles.items() if role == "development"
    ]
    group_counts = {
        split: sum(role == split for role in scaffold_split.values())
        for split in ("train", "discovery", "validation", "confirmatory")
    }
    compound_counts = {
        split: sum(scaffold_split[scaffold] == split for scaffold in scaffolds)
        for split in ("train", "discovery", "validation", "confirmatory")
    }
    pipeline_sha = sha256_file(Path(__file__))
    minimum_passed = len(eligible_confirmatory) >= minimum_confirmatory_support_tasks

    manifest = {
        "schema_version": "rid-s1-toxcast-preflight-1",
        "status": (
            (
                "preflight_passed_task_family_grouped_not_preregistered"
                if task_group_mapping is not None else
                "preflight_passed_task_identity_only_not_preregistered"
            )
            if minimum_passed else
            "preflight_failed_insufficient_confirmatory_support_tasks"
        ),
        "dataset": {
            "name": "MoleculeNet ToxCast",
            "source_file": source.name,
            "source_url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/toxcast_data.csv.gz",
            "source_release_policy": "Exact downloaded bytes identified by SHA-256; upstream URL alone is not treated as an immutable version",
            "sha256": actual_sha256,
            "file_size_bytes": source.stat().st_size,
            "row_count": len(original_row_indices) + len(invalid_smiles_exclusions),
            "valid_compound_count": len(rows),
            "invalid_smiles_exclusion_count": len(invalid_smiles_exclusions),
            "invalid_smiles_exclusions": invalid_smiles_exclusions,
            "task_count": len(task_columns),
            "task_names": task_columns,
            "smiles_column": smiles_column,
            "compound_id_policy": (
                f"column:{id_column}" if id_column in headers else
                "canonical_isomeric_smiles" if canonical is not None else
                "row_index_fallback"
            ),
            "scaffold_policy": (
                f"provided_column:{scaffold_column}" if canonical is None else
                "RDKit_Bemis_Murcko; empty_scaffold=ACYCLIC+canonical_isomeric_smiles"
            ),
            "invalid_smiles_policy": "exclude RDKit parse/sanitization failures before label access; record original CSV row and compound ID",
        },
        "allocation": {
            "seed": seed,
            "task_identity_roles": task_roles,
            "task_to_group": task_to_group,
            "task_group_roles": task_group_roles,
            "task_grouping_policy": (
                "provided_task_group_mapping"
                if task_group_mapping is not None else
                "individual_assay_identity_only"
            ),
            "task_group_mapping_sha256": (
                hashlib.sha256(
                    json.dumps(task_to_group, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if task_group_mapping is not None else None
            ),
            "task_allocation_policy": "largest_group_first_task_count_balance_v1",
            "task_target_proportions": {
                "meta_train": 0.50,
                "development": 0.25,
                "confirmatory": 0.25,
            },
            "task_group_role_counts": {
                "meta_train": sum(role == "meta_train" for role in task_group_roles.values()),
                "development": sum(role == "development" for role in task_group_roles.values()),
                "confirmatory": sum(role == "confirmatory" for role in task_group_roles.values()),
            },
            "task_role_counts": {
                "meta_train": len(meta_train_tasks),
                "development": len(development_tasks),
                "confirmatory": len(confirmatory_tasks),
            },
            "compound_scaffold_roles": scaffold_split,
            "compound_scaffold_group_counts": group_counts,
            "compound_row_counts": compound_counts,
            "compound_role_definition": {
                "train": "70% of scaffold groups; supports and encoder training only",
                "discovery": "10% of scaffold groups; development hyperparameter exploration only",
                "validation": "10% of scaffold groups; development model and baseline selection only",
                "confirmatory": "remaining 10% of scaffold groups; confirmatory query evaluation only",
            },
        },
        "few_shot": {
            "positive_shots": shots_per_class,
            "negative_shots": shots_per_class,
            "support_scaffolds_are_distinct_across_classes": True,
            "confirmatory_task_count": len(confirmatory_tasks),
            "confirmatory_support_feasible_task_count": len(eligible_confirmatory),
            "minimum_confirmatory_support_feasible_tasks": minimum_confirmatory_support_tasks,
            "development_support_sets": {
                task: support_sets[task]
                for task in development_tasks
                if task in support_sets and support_audit[task]["support_feasible"]
            },
            "confirmatory_support_sets": {
                task: support_sets[task]
                for task in eligible_confirmatory if task in support_sets
            },
            "support_audit": support_audit,
            "support_feasible_development_tasks": [
                task for task in development_tasks if support_audit[task]["support_feasible"]
            ],
        },
        "leakage_controls": {
            "task_identity_allocation_precedes_label_parsing": True,
            "scaffold_allocation_uses_no_labels": True,
            "only_training_partition_label_values_parsed": True,
            "discovery_query_label_values_parsed": False,
            "validation_query_label_values_parsed": False,
            "confirmatory_query_label_values_parsed": False,
            "missing_labels_preserved_as_missing": True,
            "support_examples_use_distinct_scaffold_groups": True,
            "compound_scaffold_groups_disjoint_across_roles": True,
            "good_pcba_confirmatory_task_ids_reused": False,
        },
        "implementation": {
            "pipeline_sha256": pipeline_sha,
            "seeded_hash_allocation": "SHA-256 namespace-separated",
        },
        "limitations": [
            "This is a data/task feasibility preflight, not a model experiment or a power analysis.",
            "The 80-task threshold is an operational feasibility floor, not a claim of statistical power.",
            "Task-level dependence and compound-level clustering require a predeclared confirmatory inference procedure.",
            "Without a curated task-group map, assay identities are split individually and correlated assay families may cross task roles; this mode is exploratory only.",
            "Query label values are intentionally not inspected by this preflight.",
            "No GOOD-PCBA task identities or outcomes are reused.",
            "The raw dataset source, release, checksum, featurizer, and licensing record must be independently reviewed before preregistration.",
        ],
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="Pinned MoleculeNet ToxCast CSV or CSV.GZ")
    parser.add_argument("--expected-sha256", required=True, help="Independently verified source-file SHA-256")
    parser.add_argument("--output", default="s1-toxcast-preflight/manifest.json")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--smiles-column", default=DEFAULT_SMILES_COLUMN)
    parser.add_argument("--id-column", default=DEFAULT_ID_COLUMN)
    parser.add_argument("--scaffold-column", default=DEFAULT_SCAFFOLD_COLUMN)
    parser.add_argument(
        "--task-group-map",
        help="Optional JSON object mapping every assay task name to a predeclared assay-family/group ID",
    )
    parser.add_argument("--shots-per-class", type=int, default=5)
    parser.add_argument(
        "--minimum-confirmatory-support-tasks",
        type=int,
        default=DEFAULT_MIN_CONFIRMATORY_SUPPORT_TASKS,
    )
    args = parser.parse_args()
    task_group_mapping = None
    if args.task_group_map:
        task_group_mapping = json.loads(
            Path(args.task_group_map).read_text(encoding="utf-8")
        )
        if not isinstance(task_group_mapping, dict):
            raise ValueError("--task-group-map must contain a JSON object")
    manifest = build_toxcast_preflight(
        args.csv,
        expected_sha256=args.expected_sha256,
        seed=args.seed,
        smiles_column=args.smiles_column,
        id_column=args.id_column,
        scaffold_column=args.scaffold_column,
        task_group_mapping=task_group_mapping,
        shots_per_class=args.shots_per_class,
        minimum_confirmatory_support_tasks=args.minimum_confirmatory_support_tasks,
        output_path=args.output,
    )
    print(json.dumps({
        "status": manifest["status"],
        "dataset": manifest["dataset"],
        "task_role_counts": manifest["allocation"]["task_role_counts"],
        "compound_scaffold_group_counts": manifest["allocation"]["compound_scaffold_group_counts"],
        "few_shot": {
            key: value for key, value in manifest["few_shot"].items()
            if key != "confirmatory_support_sets" and key != "support_audit"
        },
        "output": args.output,
    }, indent=2))
    if not manifest["status"].startswith("preflight_passed_"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
