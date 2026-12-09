"""Leakage-controlled graph loader for the ToxCast S1 development pilot."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rid.benchmarks.s1_toxcast_preflight import (
    _parse_training_label,
    _rdkit_scaffolds,
    _read_metadata,
    _read_training_labels,
)


@dataclass
class ToxCastDevelopmentBundle:
    train_dataset: list[Any]
    discovery_dataset: list[Any]
    validation_dataset: list[Any]
    support: dict[int, list[Any]]
    metadata: dict[str, tuple[int, ...]]
    task_splits: dict[str, list[int]]
    task_names: list[str]
    task_to_group: dict[str, str]
    development_query_audit: dict[str, dict]
    source_sha256: str
    task_group_mapping_sha256: str
    confirmatory_query_labels_accessed: bool = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mol_to_graph_features(smiles: str):
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("valid-SMILES manifest row failed RDKit parsing during graph conversion")

    atom_features = []
    for atom in molecule.GetAtoms():
        atom_features.append([
            int(atom.GetAtomicNum()),
            int(atom.GetChiralTag()),
            min(int(atom.GetDegree()), 10),
            max(0, min(int(atom.GetFormalCharge()) + 5, 10)),
            min(int(atom.GetTotalNumHs()), 8),
            int(atom.GetHybridization()),
            int(atom.GetIsAromatic()),
            int(atom.IsInRing()),
        ])

    bond_types = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }
    edge_pairs = []
    edge_features = []
    for bond in molecule.GetBonds():
        left = int(bond.GetBeginAtomIdx())
        right = int(bond.GetEndAtomIdx())
        features = [
            int(bond_types.get(bond.GetBondType(), 4)),
            int(bond.GetStereo()),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
        ]
        edge_pairs.extend(((left, right), (right, left)))
        edge_features.extend((features, features))

    return atom_features, edge_pairs, edge_features


def _label_values(
    csv_path: Path,
    task_names: list[str],
    row_indices: set[int],
) -> dict[int, dict[str, str | None]]:
    if not row_indices:
        return {}
    return _read_training_labels(csv_path, task_names, row_indices)


def _class_query_audit(
    dataset: list[Any],
    task_id: int,
    task_name: str,
    *,
    minimum_examples_per_class: int,
    minimum_groups_per_class: int,
) -> dict:
    labels = np.asarray([
        float(graph.y.reshape(-1)[task_id]) for graph in dataset
    ], dtype=np.float64)
    groups = np.asarray([
        int(graph.domain_id.reshape(-1)[0]) for graph in dataset
    ], dtype=np.int64)
    result = {"task": task_name, "classes": {}, "feasible": True}
    for class_value, class_name in ((1.0, "positive"), (0.0, "negative")):
        mask = np.isfinite(labels) & (labels == class_value)
        count = int(mask.sum())
        group_count = int(np.unique(groups[mask]).size)
        feasible = (
            count >= minimum_examples_per_class
            and group_count >= minimum_groups_per_class
        )
        result["classes"][class_name] = {
            "query_examples": count,
            "query_scaffold_groups": group_count,
            "feasible": feasible,
        }
        result["feasible"] = bool(result["feasible"] and feasible)
    return result


def load_toxcast_development_bundle(
    csv_path: str | Path,
    manifest_path: str | Path,
    task_group_map_path: str | Path,
    *,
    max_training_graphs: int | None = None,
    max_development_tasks: int | None = None,
    seed: int = 2026,
    minimum_query_examples_per_class: int = 2,
    minimum_query_groups_per_class: int = 2,
) -> ToxCastDevelopmentBundle:
    """Load only meta-train labels and development query labels.

    Confirmatory task labels and confirmatory compound labels are never
    selected from the CSV. This loader is development-only; it deliberately
    returns no confirmatory query dataset.
    """
    import torch
    from torch_geometric.data import Data

    source = Path(csv_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    task_group_map = json.loads(
        Path(task_group_map_path).read_text(encoding="utf-8")
    )
    if not isinstance(task_group_map, dict):
        raise ValueError("task group map must be a JSON object")

    actual_sha = _sha256(source)
    expected_sha = manifest["dataset"]["sha256"]
    if actual_sha != expected_sha:
        raise ValueError("ToxCast source SHA-256 does not match the preflight manifest")

    map_sha = hashlib.sha256(
        json.dumps(task_group_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected_map_sha = manifest["allocation"].get("task_group_mapping_sha256")
    if map_sha != expected_map_sha:
        raise ValueError("task-group mapping SHA-256 does not match the preflight manifest")
    if manifest["allocation"].get("task_grouping_policy") != "provided_task_group_mapping":
        raise ValueError("development runner requires a task-grouped preflight manifest")

    headers, metadata_rows = _read_metadata(
        source, ["smiles", "compound_id", "scaffold_id"]
    )
    task_names = [
        name for name in headers
        if name in manifest["allocation"]["task_identity_roles"]
    ]
    task_roles = manifest["allocation"]["task_identity_roles"]
    if set(task_names) != set(task_roles) or set(task_group_map) != set(task_names):
        raise ValueError("CSV task columns, preflight task roles, and group map do not match")

    smiles = [str(row["smiles"] or "").strip() for row in metadata_rows]
    canonical_all, scaffold_all, invalid = _rdkit_scaffolds(smiles)
    invalid_expected = manifest["dataset"].get("invalid_smiles_exclusions", [])
    invalid_indices = {int(item["row_index"]) for item in invalid}
    expected_invalid_indices = {
        int(item["row_index"]) for item in invalid_expected
    }
    if invalid_indices != expected_invalid_indices:
        raise ValueError("RDKit invalid-SMILES exclusions differ from the frozen preflight")

    valid_source_indices = [
        index for index, scaffold in enumerate(scaffold_all)
        if scaffold is not None
    ]
    if len(valid_source_indices) != manifest["dataset"]["valid_compound_count"]:
        raise ValueError("valid compound count differs from the preflight manifest")

    valid_rows = [metadata_rows[index] for index in valid_source_indices]
    valid_smiles = [smiles[index] for index in valid_source_indices]
    canonical = [str(canonical_all[index]) for index in valid_source_indices]
    scaffolds = [str(scaffold_all[index]) for index in valid_source_indices]

    if "compound_id" in headers and all(
        (row.get("compound_id") or "").strip() for row in valid_rows
    ):
        row_ids = [(row.get("compound_id") or "").strip() for row in valid_rows]
    else:
        row_ids = canonical
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("valid compound identifiers are not unique")

    scaffold_roles = manifest["allocation"]["compound_scaffold_roles"]
    if any(scaffold not in scaffold_roles for scaffold in scaffolds):
        raise ValueError("a valid molecule has a scaffold absent from the preflight manifest")
    row_roles = [scaffold_roles[scaffold] for scaffold in scaffolds]
    source_to_local = {
        source_index: local_index
        for local_index, source_index in enumerate(valid_source_indices)
    }
    row_id_to_local = {row_id: index for index, row_id in enumerate(row_ids)}
    if len(row_id_to_local) != len(row_ids):
        raise ValueError("compound IDs are not unique after canonicalization")

    task_to_id = {name: index for index, name in enumerate(task_names)}
    meta_train_names = [name for name in task_names if task_roles[name] == "meta_train"]
    development_names = [name for name in task_names if task_roles[name] == "development"]
    meta_train_ids = [task_to_id[name] for name in meta_train_names]
    all_development_ids = [task_to_id[name] for name in development_names]

    train_source_indices = {
        valid_source_indices[index]
        for index, role in enumerate(row_roles) if role == "train"
    }
    development_query_source_indices = {
        valid_source_indices[index]
        for index, role in enumerate(row_roles)
        if role in {"discovery", "validation"}
    }
    train_labels = _label_values(
        source, meta_train_names + development_names, train_source_indices
    )
    development_query_labels = _label_values(
        source, development_names, development_query_source_indices
    )

    label_matrix = np.full((len(valid_rows), len(task_names)), np.nan, dtype=np.float32)
    for source_index, values in train_labels.items():
        local_index = source_to_local[source_index]
        for task_name, value in values.items():
            parsed = _parse_training_label(
                value, row_id=row_ids[local_index], task=task_name
            )
            if parsed is not None:
                label_matrix[local_index, task_to_id[task_name]] = float(parsed)

    for source_index, values in development_query_labels.items():
        local_index = source_to_local[source_index]
        for task_name, value in values.items():
            parsed = _parse_training_label(
                value, row_id=row_ids[local_index], task=task_name
            )
            if parsed is not None:
                label_matrix[local_index, task_to_id[task_name]] = float(parsed)

    unique_scaffolds = sorted(set(scaffolds))
    scaffold_to_int = {value: index for index, value in enumerate(unique_scaffolds)}
    graphs: list[Any] = []
    for index, smiles_value in enumerate(valid_smiles):
        atom_features, edge_pairs, edge_features = _mol_to_graph_features(smiles_value)
        x = torch.tensor(atom_features, dtype=torch.long)
        if edge_pairs:
            edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_features, dtype=torch.long)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 4), dtype=torch.long)
        y = torch.tensor(label_matrix[index].reshape(1, -1), dtype=torch.float32)
        domain_id = torch.tensor([scaffold_to_int[scaffolds[index]]], dtype=torch.long)
        graphs.append(Data(
            x=x, edge_index=edge_index, edge_attr=edge_attr,
            y=y, domain_id=domain_id,
        ))

    train_indices = [i for i, role in enumerate(row_roles) if role == "train"]
    discovery_indices = [i for i, role in enumerate(row_roles) if role == "discovery"]
    validation_indices = [i for i, role in enumerate(row_roles) if role == "validation"]

    if max_training_graphs is not None:
        if max_training_graphs < 1:
            raise ValueError("max_training_graphs must be positive")
        if len(train_indices) > max_training_graphs:
            rng = np.random.default_rng(seed)
            train_indices = sorted(
                rng.choice(train_indices, size=max_training_graphs, replace=False).tolist()
            )

    train_dataset = [graphs[index] for index in train_indices]
    discovery_dataset = [graphs[index] for index in discovery_indices]
    validation_dataset = [graphs[index] for index in validation_indices]
    if not train_dataset or not discovery_dataset or not validation_dataset:
        raise ValueError("preflight manifest produced an empty train/discovery/validation split")

    atom_matrix = torch.cat([graph.x for graph in train_dataset], dim=0)
    bond_matrix = torch.cat([
        graph.edge_attr for graph in train_dataset if graph.edge_attr.numel() > 0
    ], dim=0)
    atom_cardinalities = tuple(
        int(atom_matrix[:, column].max().item()) + 2
        for column in range(atom_matrix.shape[1])
    )
    bond_cardinalities = tuple(
        int(bond_matrix[:, column].max().item()) + 2
        for column in range(bond_matrix.shape[1])
    )
    metadata = {
        "atom_feature_cardinalities": atom_cardinalities,
        "bond_feature_cardinalities": bond_cardinalities,
    }

    support_sets = manifest["few_shot"]["development_support_sets"]
    support: dict[int, list[Any]] = {}
    for task_name in development_names:
        task_id = task_to_id[task_name]
        support_ids = support_sets.get(task_name)
        if support_ids is None:
            continue
        selected = []
        for compound_id in support_ids:
            local_index = row_id_to_local.get(compound_id)
            if local_index is None or row_roles[local_index] != "train":
                raise ValueError("frozen development support ID is missing or not in training split")
            selected.append(graphs[local_index])
        if len(selected) != 10:
            raise ValueError("frozen development support set must contain ten compounds")
        support[task_id] = selected

    development_query_audit = {}
    eligible_ids = []
    for task_name in development_names:
        task_id = task_to_id[task_name]
        discovery_audit = _class_query_audit(
            discovery_dataset, task_id, task_name,
            minimum_examples_per_class=minimum_query_examples_per_class,
            minimum_groups_per_class=minimum_query_groups_per_class,
        )
        validation_audit = _class_query_audit(
            validation_dataset, task_id, task_name,
            minimum_examples_per_class=minimum_query_examples_per_class,
            minimum_groups_per_class=minimum_query_groups_per_class,
        )
        feasible = (
            discovery_audit["feasible"]
            and validation_audit["feasible"]
            and task_id in support
        )
        development_query_audit[task_name] = {
            "support_feasible": task_id in support,
            "discovery": discovery_audit,
            "validation": validation_audit,
            "eligible_for_development_analysis": bool(feasible),
        }
        if feasible:
            eligible_ids.append(task_id)

    if max_development_tasks is not None:
        if max_development_tasks < 1:
            raise ValueError("max_development_tasks must be positive")
        eligible_ids = eligible_ids[:max_development_tasks]
    if not eligible_ids:
        raise ValueError("no development tasks have feasible discovery and validation queries")

    task_to_group = manifest["allocation"]["task_to_group"]
    task_splits = {
        "meta_train_task_ids": meta_train_ids,
        "development_task_ids": eligible_ids,
        "confirmatory_task_ids": [
            task_to_id[name] for name in task_names if task_roles[name] == "confirmatory"
        ],
    }
    support = {task_id: support[task_id] for task_id in eligible_ids}

    return ToxCastDevelopmentBundle(
        train_dataset=train_dataset,
        discovery_dataset=discovery_dataset,
        validation_dataset=validation_dataset,
        support=support,
        metadata=metadata,
        task_splits=task_splits,
        task_names=task_names,
        task_to_group=task_to_group,
        development_query_audit=development_query_audit,
        source_sha256=actual_sha,
        task_group_mapping_sha256=map_sha,
        confirmatory_query_labels_accessed=False,
    )
