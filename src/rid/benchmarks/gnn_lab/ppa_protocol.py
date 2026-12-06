"""Species-aware partition utilities for the OGB ogbg-ppa protocol."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


def load_species_mapping(path: str | Path, *, graph_count: int) -> np.ndarray:
    """Load complete graph_index,species_id CSV; provenance must be audited separately."""
    if graph_count < 1:
        raise ValueError("graph_count must be positive")
    mapping: list[str | None] = [None] * graph_count
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"graph_index", "species_id"}.issubset(reader.fieldnames):
            raise ValueError("species map must contain graph_index,species_id columns")
        for row in reader:
            try:
                index = int(row["graph_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError("graph_index must be an integer") from exc
            species = (row.get("species_id") or "").strip()
            if not 0 <= index < graph_count:
                raise ValueError(f"graph_index {index} is outside the dataset")
            if not species:
                raise ValueError(f"species_id is empty for graph_index {index}")
            if mapping[index] is not None:
                raise ValueError(f"duplicate graph_index {index}")
            mapping[index] = species
    if any(value is None for value in mapping):
        raise ValueError("species map is incomplete")
    return np.asarray(mapping, dtype=str)


def species_disjoint_partition(labels, species_ids, proportions, *, seed: int = 0):
    """Create label-stratified partitions with no species shared across partitions.

    Proportions determine approximate graph counts. Groups are indivisible, so
    exact sizes are not guaranteed. Every supplied graph is assigned once.
    """
    y = np.asarray(labels).reshape(-1)
    groups = np.asarray(species_ids).reshape(-1)
    weights = np.asarray(proportions, dtype=float)
    if y.size == 0 or y.size != groups.size:
        raise ValueError("labels and species_ids must have equal non-zero length")
    if np.any(groups.astype(str) == ""):
        raise ValueError("species_ids cannot be empty")
    if weights.ndim != 1 or weights.size < 2:
        raise ValueError("at least two partition proportions are required")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("partition proportions must be finite and positive")
    for species in np.unique(groups):
        if len(np.unique(y[groups == species])) != 1:
            raise ValueError(f"species {species!r} has inconsistent class labels")

    rng = np.random.default_rng(seed)
    partitions: list[list[int]] = [[] for _ in weights]
    for label in np.unique(y):
        class_indices = np.flatnonzero(y == label)
        class_groups = np.unique(groups[class_indices])
        if len(class_groups) < len(weights):
            raise ValueError(
                f"class {label!r} has {len(class_groups)} species groups; "
                f"{len(weights)} are required"
            )
        members = {
            group: class_indices[groups[class_indices] == group].tolist()
            for group in class_groups
        }
        shuffled = list(class_groups)
        rng.shuffle(shuffled)
        shuffled.sort(key=lambda group: len(members[group]), reverse=True)
        targets = weights / weights.sum() * len(class_indices)
        counts = np.zeros(len(weights), dtype=float)
        for group in shuffled:
            deficits = (targets - counts) / np.maximum(targets, 1.0)
            destination = int(np.argmax(deficits))
            partitions[destination].extend(members[group])
            counts[destination] += len(members[group])

    result = [np.asarray(sorted(part), dtype=np.int64) for part in partitions]
    if any(len(part) == 0 for part in result):
        raise ValueError("species grouping produced an empty partition")
    combined = np.concatenate(result)
    if len(combined) != len(y) or len(np.unique(combined)) != len(y):
        raise RuntimeError("partition is not a disjoint full cover")
    species_sets = [set(groups[part].tolist()) for part in result]
    for i in range(len(species_sets)):
        for j in range(i + 1, len(species_sets)):
            if species_sets[i] & species_sets[j]:
                raise RuntimeError("species leakage across partitions")
    return result
