import numpy as np
import pytest

from rid.benchmarks.gnn_lab.ppa_protocol import load_species_mapping, species_disjoint_partition


def test_species_partition_is_disjoint_complete_and_deterministic():
    labels, species = [], []
    for label in range(3):
        for number in range(8):
            size = 3 + number
            labels.extend([label] * size)
            species.extend([f"{label}:{number}"] * size)
    first = species_disjoint_partition(labels, species, [1, 1, 1, 1], seed=17)
    second = species_disjoint_partition(labels, species, [1, 1, 1, 1], seed=17)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert sorted(np.concatenate(first).tolist()) == list(range(len(labels)))
    species_array, label_array = np.asarray(species), np.asarray(labels)
    sets = [set(species_array[p].tolist()) for p in first]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert all(set(label_array[p].tolist()) == {0, 1, 2} for p in first)


def test_species_partition_rejects_species_with_multiple_labels():
    with pytest.raises(ValueError, match="inconsistent class labels"):
        species_disjoint_partition([0, 1, 0, 1], ["s1", "s1", "s2", "s2"], [1, 1])


def test_species_partition_rejects_too_few_species_per_class():
    with pytest.raises(ValueError, match="species groups"):
        species_disjoint_partition([0, 0, 1, 1], ["a", "a", "b", "c"], [1, 1])


def test_species_partition_rejects_invalid_proportions():
    with pytest.raises(ValueError, match="finite and positive"):
        species_disjoint_partition([0, 0, 1, 1], ["a", "b", "c", "d"], [1, 0])


def test_species_mapping_loads_complete_unique_indices(tmp_path):
    path = tmp_path / "species.csv"
    path.write_text("graph_index,species_id\n0,species-a\n1,species-b\n2,species-a\n")
    assert load_species_mapping(path, graph_count=3).tolist() == ["species-a", "species-b", "species-a"]


def test_species_mapping_rejects_missing_rows(tmp_path):
    path = tmp_path / "species.csv"
    path.write_text("graph_index,species_id\n0,species-a\n")
    with pytest.raises(ValueError, match="incomplete"):
        load_species_mapping(path, graph_count=2)


def test_species_mapping_rejects_duplicate_indices(tmp_path):
    path = tmp_path / "species.csv"
    path.write_text("graph_index,species_id\n0,species-a\n0,species-b\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_species_mapping(path, graph_count=1)
