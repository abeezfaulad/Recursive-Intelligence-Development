"""Safe, split-preserving loader for the pinned GOOD-PCBA preflight outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .goodpcba_preflight import ARCHIVE_SHA256, SELECTED_MEMBERS, _graph_vector


def _torch_stack():
    try:
        import torch
        from torch.utils.data import Subset
        from torch_geometric.data import InMemoryDataset
        from torch_geometric.loader import DataLoader
    except ImportError as exc:
        raise ImportError(
            'Install optional dependencies with python -m pip install "ridpy[gnn]".'
        ) from exc
    return torch, InMemoryDataset, DataLoader, Subset


def _load_collated_dataset(path: Path):
    torch, InMemoryDataset, _, _ = _torch_stack()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, tuple) or len(payload) != 2:
        raise ValueError(f"unexpected PyG collated dataset format: {path}")
    data, slices = payload
    if not isinstance(slices, dict):
        raise ValueError(f"invalid PyG slice metadata: {path}")
    class _LoadedDataset(InMemoryDataset):
        def __init__(self, collated_data, collated_slices):
            super().__init__(root=None)
            self.data = collated_data
            self.slices = collated_slices

    return _LoadedDataset(data, slices)


def _sample_indices(indices, limit: int | None, rng: np.random.Generator):
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("each selected split must contain at least one graph")
    if np.any(values < 0):
        raise ValueError("graph indices must be non-negative")
    if limit is not None:
        if limit < 1:
            raise ValueError("graph limits must be positive")
        if values.size > limit:
            values = np.sort(rng.choice(values, size=limit, replace=False))
    return values.astype(int).tolist()



def _training_feature_cardinalities(values, name: str):
    """Infer categorical vocabularies from training features only."""
    if values is None:
        return [1]
    array = values.detach().cpu().numpy()
    if array.ndim != 2 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty two-dimensional feature matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite categorical IDs")
    rounded = np.rint(array)
    if not np.array_equal(array, rounded):
        raise ValueError(
            f"{name} contains non-integer values; categorical GINE cannot "
            "reinterpret continuous features"
        )
    maxima = np.maximum(rounded, 0).max(axis=0).astype(np.int64)
    return (maxima + 2).astype(int).tolist()


def _validate_scaffold_partitions(
    train_group_ids,
    validation_group_ids,
    discovery_indices,
    validation_indices,
    declared_discovery_groups,
    declared_validation_groups,
):
    """Recheck group integrity at the loader boundary before any training."""
    train_groups = set(np.asarray(train_group_ids, dtype=np.int64).reshape(-1).tolist())
    validation_groups = set(
        np.asarray(validation_group_ids, dtype=np.int64).reshape(-1).tolist()
    )
    discovery_indices = [int(index) for index in discovery_indices]
    validation_indices = [int(index) for index in validation_indices]
    all_indices = discovery_indices + validation_indices
    expected_indices = set(range(len(validation_group_ids)))
    if len(all_indices) != len(set(all_indices)):
        raise ValueError("discovery and validation graph indices overlap or repeat")
    if set(all_indices) != expected_indices:
        raise ValueError("discovery/validation indices do not partition the full split")
    if train_groups.intersection(validation_groups):
        raise ValueError("training and OOD-validation scaffold groups overlap")
    actual_discovery_groups = {
        int(validation_group_ids[index]) for index in discovery_indices
    }
    actual_validation_groups = {
        int(validation_group_ids[index]) for index in validation_indices
    }
    if actual_discovery_groups.intersection(actual_validation_groups):
        raise ValueError("discovery and validation scaffold groups overlap")
    if actual_discovery_groups != set(map(int, declared_discovery_groups)):
        raise ValueError("discovery indices do not match declared scaffold groups")
    if actual_validation_groups != set(map(int, declared_validation_groups)):
        raise ValueError("validation indices do not match declared scaffold groups")
    return {
        "train_scaffold_groups": len(train_groups),
        "ood_validation_scaffold_groups": len(validation_groups),
        "discovery_scaffold_groups": len(actual_discovery_groups),
        "validation_scaffold_groups": len(actual_validation_groups),
    }


def build_goodpcba_loaders(
    preflight_dir: str | Path,
    *,
    batch_size: int = 32,
    train_limit: int | None = None,
    discovery_limit: int | None = None,
    validation_limit: int | None = None,
    seed: int = 2026,
):
    """Load train plus group-disjoint discovery/validation subsets.

    The official OOD test file is deliberately never opened by this function.
    Limits are useful for smoke tests; use None for the complete split.
    """
    torch, _, DataLoader, Subset = _torch_stack()
    root = Path(preflight_dir)
    summary_path = root / "preflight-summary.json"
    split_path = root / "discovery-validation-groups.json"
    if not summary_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("preflight summary and split-index JSON are required")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "metadata_preflight_passed_not_an_experiment":
        raise ValueError("unrecognized or incomplete GOOD-PCBA preflight status")
    if summary.get("archive_sha256") != ARCHIVE_SHA256:
        raise ValueError("preflight archive hash does not match the pinned dataset")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("source_split") != "GOODPCBA scaffold covariate OOD validation":
        raise ValueError("discovery/validation indices have an unexpected source")
    discovery = split.get("discovery_graph_indices", [])
    validation = split.get("validation_graph_indices", [])
    if set(discovery).intersection(validation):
        raise ValueError("discovery and validation graph indices overlap")
    declared_discovery_groups = split.get("discovery_group_ids", [])
    declared_validation_groups = split.get("validation_group_ids", [])
    if set(declared_discovery_groups).intersection(declared_validation_groups):
        raise ValueError("declared discovery and validation scaffold groups overlap")

    processed = root / "processed"
    train_key = "GOODPCBA/scaffold/processed/covariate_train.pt"
    val_key = "GOODPCBA/scaffold/processed/covariate_val.pt"
    expected = {
        train_key: processed / "covariate_train.pt",
        val_key: processed / "covariate_val.pt",
    }
    for key, path in expected.items():
        if key not in summary.get("selected_processed_files", {}):
            raise ValueError(f"preflight summary is missing {key}")
        if not path.is_file():
            raise FileNotFoundError(path)
        expected_size = SELECTED_MEMBERS[key][0]
        if path.stat().st_size != expected_size:
            raise ValueError(f"processed file size mismatch: {path}")

    train_dataset = _load_collated_dataset(expected[train_key])
    val_dataset = _load_collated_dataset(expected[val_key])
    if max(discovery + validation, default=-1) >= len(val_dataset):
        raise ValueError("validation indices exceed the processed validation split")
    train_groups = _graph_vector(train_dataset.data, train_dataset.slices, "domain_id")
    val_groups = _graph_vector(val_dataset.data, val_dataset.slices, "domain_id")
    group_audit = _validate_scaffold_partitions(
        train_groups,
        val_groups,
        discovery,
        validation,
        declared_discovery_groups,
        declared_validation_groups,
    )
    rng = np.random.default_rng(seed)
    train_indices = _sample_indices(range(len(train_dataset)), train_limit, rng)
    discovery_indices = _sample_indices(discovery, discovery_limit, rng)
    validation_indices = _sample_indices(validation, validation_limit, rng)

    train_subset = Subset(train_dataset, train_indices)
    discovery_subset = Subset(val_dataset, discovery_indices)
    validation_subset = Subset(val_dataset, validation_indices)
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                            generator=generator),
        "discovery": DataLoader(discovery_subset, batch_size=batch_size, shuffle=False),
        "validation": DataLoader(validation_subset, batch_size=batch_size, shuffle=False),
    }
    sample = train_dataset[train_indices[0]]
    atom_feature_cardinalities = _training_feature_cardinalities(
        getattr(train_dataset.data, "x", None), "training atom features"
    )
    bond_feature_cardinalities = _training_feature_cardinalities(
        getattr(train_dataset.data, "edge_attr", None), "training bond features"
    )
    metadata = {
        "atom_feature_cardinalities": atom_feature_cardinalities,
        "bond_feature_cardinalities": bond_feature_cardinalities,
        "num_tasks": int(sample.y.reshape(1, -1).shape[-1]),
        "selected_graph_counts": {
            "train": len(train_subset),
            "discovery": len(discovery_subset),
            "validation": len(validation_subset),
        },
        "seed": int(seed),
        "scaffold_group_audit": group_audit,
        "official_ood_test_loaded_by_model_loader": False,
        "official_ood_test_used_for_model_training_or_evaluation": False,
        "preflight_inspected_ood_test_metadata": True,
    }
    return loaders, metadata


def load_goodpcba_confirmatory_dataset(preflight_dir: str | Path):
    """Load the official OOD test graphs for a frozen confirmatory run only.

    Unlike build_goodpcba_loaders, this function intentionally opens the
    covariate_test payload. Call it only after the confirmatory protocol and
    analysis code have been frozen and recorded.
    """
    root = Path(preflight_dir)
    summary_path = root / "preflight-summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("GOOD-PCBA preflight summary is required")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "metadata_preflight_passed_not_an_experiment":
        raise ValueError("unrecognized or incomplete GOOD-PCBA preflight status")
    if summary.get("archive_sha256") != ARCHIVE_SHA256:
        raise ValueError("preflight archive hash does not match the pinned dataset")
    test_key = "GOODPCBA/scaffold/processed/covariate_test.pt"
    if test_key not in summary.get("selected_processed_files", {}):
        raise ValueError("preflight summary is missing the official OOD test file")
    test_path = root / "processed" / "covariate_test.pt"
    if not test_path.is_file():
        raise FileNotFoundError(test_path)
    expected_size = SELECTED_MEMBERS[test_key][0]
    if test_path.stat().st_size != expected_size:
        raise ValueError("official OOD test file size mismatch")
    dataset = _load_collated_dataset(test_path)
    groups = _graph_vector(dataset.data, dataset.slices, "domain_id")
    labels = getattr(dataset.data, "y", None)
    if labels is None or len(groups) != len(dataset):
        raise ValueError("official OOD test payload is malformed")
    return dataset
