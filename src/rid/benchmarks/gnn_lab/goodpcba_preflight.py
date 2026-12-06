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
    return values.astype(np.int64, copy=False)


def _inspect_split(path: str | Path) -> dict:
    data, slices = _load_pyg_collated(path)
    group_ids = _graph_vector(data, slices, "domain_id")
    graph_indices = _graph_vector(data, slices, "idx")
    labels = getattr(data, "y", None)
    if labels is None:
        raise ValueError(f"processed split has no labels: {path}")
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    if labels.ndim != 2 or labels.shape[0] != group_ids.size:
        raise ValueError(f"label matrix shape is invalid in {path}")
    if np.isinf(labels).any():
        raise ValueError(f"labels contain infinity in {path}")
    observed = np.isfinite(labels)
    if not np.isin(labels[observed], [0.0, 1.0]).all():
        raise ValueError(f"observed PCBA labels must be binary in {path}")
    observed_per_graph = observed.sum(axis=1)
    if np.any(observed_per_graph == 0):
        raise ValueError(f"graphs with no observed labels found in {path}")
    positives = ((labels == 1.0) & observed).sum(axis=0)
    negatives = ((labels == 0.0) & observed).sum(axis=0)
    evaluable_tasks = int(np.sum((positives > 0) & (negatives > 0)))
    return {
        "graph_count": int(group_ids.size),
        "scaffold_group_count": int(np.unique(group_ids).size),
        "label_task_count": int(labels.shape[1]),
        "observed_label_count": int(observed.sum()),
        "missing_label_count": int((~observed).sum()),
        "graphs_with_no_observed_labels": int(np.sum(observed_per_graph == 0)),
        "tasks_with_both_classes": evaluable_tasks,
        "group_ids": group_ids,
        "graph_indices": graph_indices,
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

    inspected = {
        name: _inspect_split(path)
        for name, path in extracted.items()
    }
    train_name = "GOODPCBA/scaffold/processed/covariate_train.pt"
    validation_name = "GOODPCBA/scaffold/processed/covariate_val.pt"
    test_name = "GOODPCBA/scaffold/processed/covariate_test.pt"

    group_counts = validate_group_disjointness({
        "train": inspected[train_name]["group_ids"],
        "ood_validation": inspected[validation_name]["group_ids"],
        "ood_test": inspected[test_name]["group_ids"],
    })
    index_counts = validate_group_disjointness({
        "train": inspected[train_name]["graph_indices"],
        "ood_validation": inspected[validation_name]["graph_indices"],
        "ood_test": inspected[test_name]["graph_indices"],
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
                "observed_label_count": inspected[name]["observed_label_count"],
                "missing_label_count": inspected[name]["missing_label_count"],
                "tasks_with_both_classes": inspected[name]["tasks_with_both_classes"],
            }
            for name in extracted
        },
        "group_counts": group_counts,
        "graph_index_counts": index_counts,
        "discovery_validation_group_counts": {
            "discovery": len(discovery_groups),
            "validation": len(validation_groups),
        },
        "discovery_validation_graph_counts": {
            "discovery": len(discovery_indices),
            "validation": len(validation_indices),
        },
        "seed": int(seed),
        "limitations": [
            "This validates the pinned processed metadata and split integrity only.",
            "No model was trained and no RID performance was measured.",
            "The discovery/validation partition is a deterministic split of GOOD's OOD validation groups; the official OOD test split remains untouched.",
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
