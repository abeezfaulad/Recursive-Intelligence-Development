import csv
import hashlib

import pytest

from rid.benchmarks.s1_toxcast_preflight import (
    _allocate_scaffolds,
    _allocate_tasks,
    build_toxcast_preflight,
)


def _write_fixture(path, *, query_labels=None):
    fields = ["compound_id", "smiles", "scaffold_id"] + [f"assay_{i:02d}" for i in range(40)]
    rows = []
    # 100 scaffold groups, two compounds each; alternating labels ensure each
    # assay has at least five distinct positive and negative training scaffolds.
    for scaffold in range(100):
        for member in range(2):
            row = {
                "compound_id": f"cmp-{scaffold}-{member}",
                "smiles": f"C{scaffold}{member}",
                "scaffold_id": f"scaffold-{scaffold}",
            }
            for task in range(40):
                label = (scaffold + task + member) % 2
                row[f"assay_{task:02d}"] = str(label)
            rows.append(row)
    if query_labels is not None:
        # Mutate only non-training compound rows. A correct preflight must not
        # change its task support feasibility or support-set identities.
        for row in rows:
            if row["scaffold_id"] not in query_labels:
                continue
            for task in range(40):
                row[f"assay_{task:02d}"] = query_labels[row["scaffold_id"]]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preflight_is_deterministic_and_splits_tasks_and_scaffolds(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    first = build_toxcast_preflight(path, expected_sha256=digest, minimum_confirmatory_support_tasks=5)
    second = build_toxcast_preflight(path, expected_sha256=digest, minimum_confirmatory_support_tasks=5)
    assert first == second
    assert first["status"] == "preflight_passed_task_identity_only_not_preregistered"
    assert first["allocation"]["task_role_counts"] == {
        "meta_train": 20, "development": 10, "confirmatory": 10
    }
    assert first["allocation"]["compound_scaffold_group_counts"] == {
        "train": 70, "discovery": 10, "validation": 10, "confirmatory": 10
    }
    assert first["leakage_controls"]["only_training_partition_label_values_parsed"]


def test_query_label_changes_do_not_change_support_feasibility_or_support_ids(tmp_path):
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"
    digest = _write_fixture(first_path)
    # Mutate only non-training scaffolds. The labels are deliberately invalid
    # strings there: parsing any query value must make this regression fail.
    roles = _allocate_scaffolds([f"scaffold-{i}" for i in range(100)], 20261209)
    query_groups = {group for group, role in roles.items() if role != "train"}
    changed_digest = _write_fixture(
        second_path,
        query_labels={group: "not-a-label" for group in query_groups},
    )
    first = build_toxcast_preflight(
        first_path, expected_sha256=digest, minimum_confirmatory_support_tasks=5
    )
    second = build_toxcast_preflight(
        second_path, expected_sha256=changed_digest, minimum_confirmatory_support_tasks=5
    )
    assert first["allocation"]["task_identity_roles"] == second["allocation"]["task_identity_roles"]
    assert first["few_shot"]["confirmatory_support_sets"] == second["few_shot"]["confirmatory_support_sets"]
    assert first["few_shot"]["support_audit"] == second["few_shot"]["support_audit"]
    for audit in first["few_shot"]["support_audit"].values():
        assert not set(audit["selected_positive_scaffold_ids"]).intersection(
            audit["selected_negative_scaffold_ids"]
        )
        if audit["support_feasible"]:
            assert len(audit["selected_positive_scaffold_ids"]) == 5
            assert len(audit["selected_negative_scaffold_ids"]) == 5


def test_wrong_dataset_hash_fails_closed(tmp_path):
    path = tmp_path / "toxcast.csv"
    _write_fixture(path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_toxcast_preflight(path, expected_sha256="0" * 64)


def test_duplicate_compound_identifiers_are_rejected(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    text = path.read_text()
    lines = text.splitlines()
    fields = lines[1].split(",")
    fields[0] = lines[2].split(",")[0]
    lines[1] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="identifiers are not unique"):
        build_toxcast_preflight(path, expected_sha256=digest)


def test_missing_training_labels_are_preserved_and_not_counted_as_negative(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    rows = list(csv.DictReader(path.open()))
    # Make the first assay missing for all but four distinct training compounds.
    # This should make the task's support infeasible rather than treating blanks as negatives.
    for row in rows:
        row["assay_00"] = ""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = build_toxcast_preflight(
        path, expected_sha256=digest, minimum_confirmatory_support_tasks=11
    )
    assert not manifest["few_shot"]["support_audit"]["assay_00"]["support_feasible"]
    assert manifest["few_shot"]["support_audit"]["assay_01"]["support_feasible"]
    assert manifest["status"] == "preflight_failed_insufficient_confirmatory_support_tasks"


def test_invalid_training_label_is_rejected(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    rows = list(csv.DictReader(path.open()))
    roles = _allocate_scaffolds(
        [f"scaffold-{i}" for i in range(100)], 20261209
    )
    train_scaffold = next(
        group for group, role in roles.items() if role == "train"
    )
    target_row = next(row for row in rows if row["scaffold_id"] == train_scaffold)
    target_row["assay_00"] = "0.5"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="must be 0 or 1"):
        build_toxcast_preflight(path, expected_sha256=digest)


def test_task_group_mapping_keeps_related_assays_in_the_same_role(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    mapping = {
        f"assay_{task:02d}": f"family_{task // 2:02d}"
        for task in range(40)
    }
    manifest = build_toxcast_preflight(
        path,
        expected_sha256=digest,
        task_group_mapping=mapping,
        minimum_confirmatory_support_tasks=5,
    )
    roles = manifest["allocation"]["task_identity_roles"]
    for task in range(0, 40, 2):
        assert roles[f"assay_{task:02d}"] == roles[f"assay_{task + 1:02d}"]
    assert manifest["allocation"]["task_grouping_policy"] == "provided_task_group_mapping"
    assert manifest["allocation"]["task_group_role_counts"] == {
        "meta_train": 10, "development": 5, "confirmatory": 5
    }
    assert len(manifest["allocation"]["task_group_mapping_sha256"]) == 64
    assert manifest["status"] == "preflight_passed_task_family_grouped_not_preregistered"


def test_task_group_mapping_must_cover_exactly_all_tasks(tmp_path):
    path = tmp_path / "toxcast.csv"
    digest = _write_fixture(path)
    with pytest.raises(ValueError, match="cover exactly"):
        build_toxcast_preflight(
            path,
            expected_sha256=digest,
            task_group_mapping={"assay_00": "family_0"},
        )


def test_invalid_smiles_are_excluded_before_any_label_access(tmp_path):
    pytest.importorskip("rdkit")
    path = tmp_path / "toxcast-invalid-smiles.csv"
    task_names = [f"assay_{index:02d}" for index in range(40)]
    fields = ["compound_id", "smiles", *task_names]
    rows = []
    invalid_index = 50
    for index in range(200):
        row = {
            "compound_id": f"compound-{index}",
            "smiles": "F(F)(F)(F)(F)F" if index == invalid_index else "C" * (index + 1),
        }
        for task_index, task in enumerate(task_names):
            row[task] = (
                "not-a-label" if index == invalid_index
                else str((index + task_index) % 2)
            )
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = build_toxcast_preflight(
        path,
        expected_sha256=digest,
        minimum_confirmatory_support_tasks=5,
    )
    assert manifest["dataset"]["row_count"] == 200
    assert manifest["dataset"]["valid_compound_count"] == 199
    assert manifest["dataset"]["invalid_smiles_exclusion_count"] == 1
    exclusion = manifest["dataset"]["invalid_smiles_exclusions"][0]
    assert exclusion["csv_row_number"] == invalid_index + 2
    assert exclusion["compound_id"] == f"compound-{invalid_index}"
    assert manifest["status"] == "preflight_passed_task_identity_only_not_preregistered"



def test_task_group_allocation_balances_task_counts_without_splitting_groups():
    group_sizes = [9, 8, 7, 6, 5, 4, 3, 2] + [1] * 12
    mapping = {}
    for group_index, size in enumerate(group_sizes):
        for member_index in range(size):
            mapping[f"task_{group_index}_{member_index}"] = f"EPA_AID_{group_index}"

    task_roles, group_roles, task_to_group = _allocate_tasks(
        list(mapping), 20261209, mapping
    )
    counts = {
        role: sum(value == role for value in task_roles.values())
        for role in ("meta_train", "development", "confirmatory")
    }
    assert counts == {
        "meta_train": 28,
        "development": 14,
        "confirmatory": 14,
    }
    for group in set(task_to_group.values()):
        assigned = {
            task_roles[task]
            for task, mapped_group in task_to_group.items()
            if mapped_group == group
        }
        assert len(assigned) == 1
        assert group_roles[group] in assigned


def test_task_group_allocation_is_deterministic_for_unequal_groups():
    mapping = {}
    sizes = [9, 8, 7, 6, 5, 4, 3, 2] + [1] * 12
    for group_index, size in enumerate(sizes):
        for member_index in range(size):
            mapping[f"task_{group_index}_{member_index}"] = f"EPA_AID_{group_index}"
    first = _allocate_tasks(list(mapping), 20261209, mapping)
    second = _allocate_tasks(list(mapping), 20261209, mapping)
    assert first == second
