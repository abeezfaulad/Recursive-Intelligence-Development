"""Preflight the pinned GOOD-PCBA scaffold/covariate processed splits.

This tool consumes only the pinned dataset archive. It does not import GOOD's
GPL-3.0 loader code. The archive SHA-256 is verified before any PyTorch
serialization is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

MIRROR_SNAPSHOT = "29cf40c24604cefaf95f9bd8eb055608ad09da86"
ARCHIVE_FILENAME = "GOODPCBA.zip"
ARCHIVE_SIZE_BYTES = 437_884_944
ARCHIVE_SHA256 = "fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234"

SELECTED_MEMBERS = {
    "GOODPCBA/scaffold/processed/covariate_train.pt": (1_307_682_677, "488151ea"),
    "GOODPCBA/scaffold/processed/covariate_val.pt": (195_808_571, "5ca71d42"),
    "GOODPCBA/scaffold/processed/covariate_test.pt": (172_277_819, "ba769739"),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_group_disjointness(
    group_ids_by_split: Mapping[str, Sequence[int]],
) -> dict[str, int]:
    """Require all supplied splits to contain mutually disjoint group IDs."""
    normalized = {
        name: {int(value) for value in values}
        for name, values in group_ids_by_split.items()
    }
    names = list(normalized)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1:]:
            overlap = normalized[left_name] & normalized[right_name]
            if overlap:
                sample = sorted(overlap)[:10]
                raise ValueError(
                    f"group leakage between {left_name} and {right_name}: {sample}"
                )
    return {name: len(values) for name, values in normalized.items()}


def partition_validation_groups(
    group_ids: Sequence[int],
    *,
    seed: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Split validation examples into disjoint discovery/validation groups."""
    groups = np.unique(np.asarray(group_ids, dtype=np.int64))
    if groups.size < 2:
        raise ValueError("at least two distinct OOD validation scaffold groups are required")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(groups)
    cut = max(1, min(groups.size - 1, groups.size // 2))
    discovery_groups = np.sort(shuffled[:cut])
    validation_groups = np.sort(shuffled[cut:])
    discovery_indices = np.flatnonzero(
        np.isin(np.asarray(group_ids, dtype=np.int64), discovery_groups)
    )
    validation_indices = np.flatnonzero(
        np.isin(np.asarray(group_ids, dtype=np.int64), validation_groups)
    )
    if np.intersect1d(discovery_groups, validation_groups).size:
        raise AssertionError("internal error: validation group partition overlaps")
    if np.intersect1d(discovery_indices, validation_indices).size:
        raise AssertionError("internal error: validation example partition overlaps")
    if discovery_indices.size + validation_indices.size != len(group_ids):
        raise AssertionError("internal error: validation examples were lost")
    return (
        discovery_groups.astype(int).tolist(),
        validation_groups.astype(int).tolist(),
        discovery_indices.astype(int).tolist(),
        validation_indices.astype(int).tolist(),
    )


def _extract_selected_files(archive: Path, output_dir: Path) -> dict[str, str]:
    if archive.stat().st_size != ARCHIVE_SIZE_BYTES:
        raise ValueError(
            f"archive size mismatch: expected {ARCHIVE_SIZE_BYTES}, "
            f"got {archive.stat().st_size}"
        )
    actual_sha = sha256_file(archive)
    if actual_sha != ARCHIVE_SHA256:
        raise ValueError(
            f"archive SHA-256 mismatch: expected {ARCHIVE_SHA256}, got {actual_sha}"
        )

    extracted: dict[str, str] = {}
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        for member, (expected_size, expected_crc) in SELECTED_MEMBERS.items():
            if member not in names:
                raise ValueError(f"required archive member is missing: {member}")
            info = bundle.getinfo(member)
            if info.file_size != expected_size:
                raise ValueError(f"uncompressed size mismatch for {member}")
            if f"{info.CRC:08x}" != expected_crc:
                raise ValueError(f"ZIP CRC mismatch for {member}")

            target = processed_dir / Path(member).name
            with bundle.open(info, "r") as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
            if target.stat().st_size != expected_size:
                raise ValueError(f"extracted size mismatch for {member}")
            extracted[member] = str(target)
    return extracted


def _load_pyg_collated(path: str | Path):
    try:
        import torch
        from torch_geometric.data import Data  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            'GOOD-PCBA preflight requires the optional graph stack; '
            'install with python -m pip install "ridpy[gnn]".'
        ) from exc

    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # Compatibility with older supported torch releases.
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise ValueError(f"unexpected PyG collated file format: {path}")
    data, slices = payload
    if not isinstance(slices, dict):
        raise ValueError(f"missing PyG slice metadata: {path}")
    return data, slices


def _graph_vector(data, slices: dict, key: str) -> np.ndarray:
    if key not in slices:
        raise ValueError(f"processed graph data is missing slices for {key!r}")
    value = getattr(data, key, None)
    if value is None:
        raise ValueError(f"processed graph data is missing {key!r}")
    boundaries = slices[key]
    if hasattr(boundaries, "detach"):
        boundaries = boundaries.detach().cpu().numpy()
    boundaries = np.asarray(boundaries, dtype=np.int64).reshape(-1)
    if boundaries.size < 2 or not np.all(np.diff(boundaries) == 1):
        raise ValueError(f"{key!r} must contain exactly one value per graph")
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value).reshape(-1)
    if values.size != boundaries.size - 1:
        raise ValueError(f"{key!r} graph count does not match its slice metadata")
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{key!r} values must be integer identifiers")
    values = values.astype(np.int64, copy=False)
    if np.any(values < 0):
        raise ValueError(f"{key!r} values must be non-negative identifiers")
    return values


def _inspect_split(
    path: str | Path,
    *,
    inspect_label_values: bool = True,
) -> dict:
    """Inspect scaffold metadata; optionally inspect label values for development splits.

    The official OOD-test payload is loaded only because its scaffold IDs are
    stored in the same PyG collated object. When inspect_label_values=False,
    this function reads the label tensor shape only and does not compute label
    counts, class balance, losses, or metrics from the confirmatory split.
    """
    data, slices = _load_pyg_collated(path)
    group_ids = _graph_vector(data, slices, "domain_id")
    labels = getattr(data, "y", None)
    if labels is None:
        raise ValueError(f"processed split has no labels: {path}")
    label_shape = tuple(int(value) for value in labels.shape)
    if len(label_shape) == 1:
        label_task_count = 1
    elif len(label_shape) == 2:
        label_task_count = label_shape[1]
    else:
        raise ValueError(f"label tensor must have one or two dimensions: {path}")
    result = {
        "graph_count": int(group_ids.size),
        "scaffold_group_count": int(np.unique(group_ids).size),
        "label_task_count": label_task_count,
        "group_ids": group_ids,
    }
    if inspect_label_values:
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().numpy()
        labels = np.asarray(labels)
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        result.update(_summarize_labels(labels, group_ids.size, path))
        result["labels"] = labels
    return result


def _summarize_labels(labels: np.ndarray, graph_count: int, path: str | Path) -> dict:
    """Validate sparse multi-task labels; entirely unlabelled graphs are valid."""
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    if labels.ndim != 2 or labels.shape[0] != graph_count:
        raise ValueError(f"label matrix shape is invalid in {path}")
    if np.isinf(labels).any():
        raise ValueError(f"labels contain infinity in {path}")
    observed = np.isfinite(labels)
    if not np.isin(labels[observed], [0.0, 1.0]).all():
        raise ValueError(f"observed PCBA labels must be binary in {path}")
    observed_per_graph = observed.sum(axis=1)
    positives = ((labels == 1.0) & observed).sum(axis=0)
    negatives = ((labels == 0.0) & observed).sum(axis=0)
    evaluable_tasks = int(np.sum((positives > 0) & (negatives > 0)))
    return {
        "label_task_count": int(labels.shape[1]),
        "observed_label_count": int(observed.sum()),
        "missing_label_count": int((~observed).sum()),
        "graphs_with_no_observed_labels": int(np.sum(observed_per_graph == 0)),
        "tasks_with_both_classes": evaluable_tasks,
    }


def _per_task_class_support(labels: np.ndarray, group_ids: Sequence[int]) -> list[dict]:
    """Count observed classes and scaffold groups for every assay column."""
    values = np.asarray(labels, dtype=float)
    groups = np.asarray(group_ids, dtype=np.int64).reshape(-1)
    if values.ndim != 2 or values.shape[0] != groups.size:
        raise ValueError("labels must be a 2D graph-by-task matrix aligned with scaffold IDs")
    if np.isinf(values).any():
        raise ValueError("labels contain infinity")
    observed = np.isfinite(values)
    if not np.isin(values[observed], [0.0, 1.0]).all():
        raise ValueError("observed PCBA labels must be binary")
    rows = []
    for task_id in range(values.shape[1]):
        column = values[:, task_id]
        positive = np.isfinite(column) & (column == 1.0)
        negative = np.isfinite(column) & (column == 0.0)
        positive_groups = set(int(value) for value in np.unique(groups[positive]))
        negative_groups = set(int(value) for value in np.unique(groups[negative]))
        rows.append({
            "task_id": int(task_id),
            "observed_count": int(np.sum(positive | negative)),
            "positive_count": int(np.sum(positive)),
            "negative_count": int(np.sum(negative)),
            "positive_scaffold_groups": len(positive_groups),
            "negative_scaffold_groups": len(negative_groups),
            "distinct_support_scaffold_union": len(positive_groups | negative_groups),
        })
    return rows


def audit_few_shot_task_feasibility(
    train_labels: np.ndarray,
    train_group_ids: Sequence[int],
    discovery_labels: np.ndarray,
    discovery_group_ids: Sequence[int],
    validation_labels: np.ndarray,
    validation_group_ids: Sequence[int],
    *,
    seed: int = 2026,
    support_examples_per_class: int = 5,
    minimum_support_scaffolds_per_class: int = 5,
    minimum_query_scaffolds_per_class: int = 2,
    minimum_eligible_tasks: int = 80,
) -> dict:
    """Screen assay columns as held-out few-shot tasks using development labels only.

    A task is eligible only when the training partition can supply the required
    positive/negative support examples from distinct scaffold groups and both
    discovery and validation contain each class in enough scaffold groups.
    Eligible assay identities are deterministically split 50/25/25 into
    meta-training, development, and confirmatory task identities. The assay
    split is a feasibility allocation; confirmatory outcomes are not read here.
    """
    integer_options = {
        "seed": seed,
        "support_examples_per_class": support_examples_per_class,
        "minimum_support_scaffolds_per_class": minimum_support_scaffolds_per_class,
        "minimum_query_scaffolds_per_class": minimum_query_scaffolds_per_class,
        "minimum_eligible_tasks": minimum_eligible_tasks,
    }
    for name, value in integer_options.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if seed < 0 or support_examples_per_class < 1:
        raise ValueError("seed must be non-negative and support examples positive")
    if minimum_support_scaffolds_per_class < support_examples_per_class:
        raise ValueError("support scaffold minimum must be at least the per-class shot count")
    if minimum_query_scaffolds_per_class < 2 or minimum_eligible_tasks < 1:
        raise ValueError("query scaffold minimum must be at least two and task minimum positive")

    train_rows = _per_task_class_support(train_labels, train_group_ids)
    discovery_rows = _per_task_class_support(discovery_labels, discovery_group_ids)
    validation_rows = _per_task_class_support(validation_labels, validation_group_ids)
    if not (len(train_rows) == len(discovery_rows) == len(validation_rows)):
        raise ValueError("task/assay dimensions must match across development partitions")

    rows = []
    eligible = []
    for train, discovery, validation in zip(train_rows, discovery_rows, validation_rows):
        task_id = train["task_id"]
        support_ok = (
            train["positive_count"] >= support_examples_per_class
            and train["negative_count"] >= support_examples_per_class
            and train["positive_scaffold_groups"] >= minimum_support_scaffolds_per_class
            and train["negative_scaffold_groups"] >= minimum_support_scaffolds_per_class
            and train["distinct_support_scaffold_union"]
                >= 2 * support_examples_per_class
        )
        discovery_ok = (
            discovery["positive_scaffold_groups"] >= minimum_query_scaffolds_per_class
            and discovery["negative_scaffold_groups"] >= minimum_query_scaffolds_per_class
        )
        validation_ok = (
            validation["positive_scaffold_groups"] >= minimum_query_scaffolds_per_class
            and validation["negative_scaffold_groups"] >= minimum_query_scaffolds_per_class
        )
        is_eligible = bool(support_ok and discovery_ok and validation_ok)
        if is_eligible:
            eligible.append(task_id)
        rows.append({
            "task_id": task_id,
            "train": train,
            "discovery": discovery,
            "validation": validation,
            "support_feasible": bool(support_ok),
            "discovery_query_feasible": bool(discovery_ok),
            "validation_query_feasible": bool(validation_ok),
            "eligible": is_eligible,
        })

    rng = np.random.default_rng(int(seed))
    shuffled = [int(value) for value in rng.permutation(np.asarray(eligible, dtype=np.int64))]
    n_train = int(np.floor(0.50 * len(shuffled)))
    n_development = int(np.floor(0.25 * len(shuffled)))
    task_splits = {
        "meta_train_task_ids": shuffled[:n_train],
        "development_task_ids": shuffled[n_train:n_train + n_development],
        "confirmatory_task_ids": shuffled[n_train + n_development:],
    }
    eligible_count = len(eligible)
    enough_tasks = eligible_count >= minimum_eligible_tasks
    return {
        "status": (
            "feasibility_screen_passed_not_preregistered"
            if enough_tasks else
            "insufficient_eligible_tasks_for_predeclared_allocation"
        ),
        "task_definition": "one PCBA assay column is one binary prediction task",
        "support_design": {
            "positive_examples_per_task": int(support_examples_per_class),
            "negative_examples_per_task": int(support_examples_per_class),
            "total_support_examples_per_task": int(2 * support_examples_per_class),
            "minimum_distinct_training_scaffolds_per_class": int(minimum_support_scaffolds_per_class),
            "minimum_distinct_training_scaffolds_across_both_classes": int(
                2 * support_examples_per_class
            ),
        },
        "query_design": {
            "minimum_distinct_scaffolds_per_class_in_discovery": int(minimum_query_scaffolds_per_class),
            "minimum_distinct_scaffolds_per_class_in_validation": int(minimum_query_scaffolds_per_class),
        },
        "minimum_eligible_tasks": int(minimum_eligible_tasks),
        "eligible_task_count": eligible_count,
        "task_split_counts": {name: len(values) for name, values in task_splits.items()},
        "task_splits": task_splits,
        "task_details": rows,
        "limitations": [
            "Task feasibility is screened using training, discovery, and validation labels only.",
            "Confirmatory OOD-test label values and prediction outcomes are not used by this audit.",
            "The 50/25/25 task-identity allocation is a design screen, not a completed power analysis.",
            "Assay tasks may be statistically dependent; the confirmatory inference unit and any crossed task/scaffold dependence must be specified in the frozen protocol.",
            "Passing this screen does not prove few-shot transfer or RID superiority.",
        ],
    }


def run_preflight(
    archive: str | Path,
    *,
    output_dir: str | Path = "goodpcba-preflight-results",
    seed: int = 2026,
) -> dict:
    """Verify the archive and prove the upstream scaffold split is disjoint."""
    archive_path = Path(archive)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    extracted = _extract_selected_files(archive_path, output)

    train_name = "GOODPCBA/scaffold/processed/covariate_train.pt"
    validation_name = "GOODPCBA/scaffold/processed/covariate_val.pt"
    test_name = "GOODPCBA/scaffold/processed/covariate_test.pt"
    inspected = {
        name: _inspect_split(path, inspect_label_values=(name != test_name))
        for name, path in extracted.items()
    }

    group_counts = validate_group_disjointness({
        "train": inspected[train_name]["group_ids"],
        "ood_validation": inspected[validation_name]["group_ids"],
        "ood_test": inspected[test_name]["group_ids"],
    })
    task_counts = {
        inspected[name]["label_task_count"]
        for name in (train_name, validation_name, test_name)
    }
    if len(task_counts) != 1:
        raise ValueError("label task dimensions differ across the official splits")

    (
        discovery_groups,
        validation_groups,
        discovery_indices,
        validation_indices,
    ) = partition_validation_groups(inspected[validation_name]["group_ids"], seed=seed)

    validation_labels = inspected[validation_name]["labels"]
    task_feasibility = audit_few_shot_task_feasibility(
        inspected[train_name]["labels"],
        inspected[train_name]["group_ids"],
        validation_labels[discovery_indices],
        inspected[validation_name]["group_ids"][discovery_indices],
        validation_labels[validation_indices],
        inspected[validation_name]["group_ids"][validation_indices],
        seed=seed,
    )

    split_indices = {
        "seed": int(seed),
        "source_split": "GOODPCBA scaffold covariate OOD validation",
        "discovery_group_ids": discovery_groups,
        "validation_group_ids": validation_groups,
        "discovery_graph_indices": discovery_indices,
        "validation_graph_indices": validation_indices,
    }
    (output / "discovery-validation-groups.json").write_text(
        json.dumps(split_indices, indent=2), encoding="utf-8"
    )

    summary = {
        "status": "metadata_preflight_passed_not_an_experiment",
        "mirror_snapshot": MIRROR_SNAPSHOT,
        "archive_filename": ARCHIVE_FILENAME,
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": ARCHIVE_SHA256,
        "selected_processed_files": {
            name: {
                "path": extracted[name],
                "graph_count": inspected[name]["graph_count"],
                "scaffold_group_count": inspected[name]["scaffold_group_count"],
                "label_task_count": inspected[name]["label_task_count"],
                "label_values_inspected": "observed_label_count" in inspected[name],
                **({
                    "observed_label_count": inspected[name]["observed_label_count"],
                    "missing_label_count": inspected[name]["missing_label_count"],
                    "tasks_with_both_classes": inspected[name]["tasks_with_both_classes"],
                } if "observed_label_count" in inspected[name] else {}),
            }
            for name in extracted
        },
        "group_counts": group_counts,
        "discovery_validation_group_counts": {
            "discovery": len(discovery_groups),
            "validation": len(validation_groups),
        },
        "discovery_validation_graph_counts": {
            "discovery": len(discovery_indices),
            "validation": len(validation_indices),
        },
        "seed": int(seed),
        "few_shot_task_feasibility": task_feasibility,
        "confirmatory_label_policy": {
            "official_ood_test_values_inspected_for_task_feasibility": False,
            "official_ood_test_values_used_for_model_selection": False,
            "official_ood_test_values_used_for_hyperparameter_selection": False,
            "official_ood_test_values_used_for_primary_metrics": False,
            "note": "The collated file is loaded to verify scaffold IDs; the label tensor shape is read, but its values are not summarized or used by the feasibility audit."
        },
        "limitations": [
            "This validates the pinned processed metadata and split integrity only.",
            "No model was trained and no RID performance was measured.",
            "The discovery/validation partition is a deterministic split of GOOD's OOD validation groups; official OOD-test labels and outcomes are not inspected by this task-feasibility audit.",
            "The feasibility screen requires five positive and five negative support examples from distinct training scaffold groups per assay, plus at least two query scaffold groups per class in both discovery and validation.",
            "The official ID validation/test subsets are not claimed to be scaffold-disjoint from the training pool.",
            "GOOD-PCBA is a molecular graph dataset and does not establish cross-domain graph generalization.",
        ],
    }
    (output / "preflight-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="Pinned GOODPCBA.zip archive")
    parser.add_argument("--output-dir", default="goodpcba-preflight-results")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(run_preflight(
        args.archive, output_dir=args.output_dir, seed=args.seed
    ), indent=2))


if __name__ == "__main__":
    main()
