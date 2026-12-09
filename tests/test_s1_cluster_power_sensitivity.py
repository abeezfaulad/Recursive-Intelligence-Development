import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("scipy.stats")

_module_path = Path(__file__).resolve().parents[1] / "scripts" / "s1_cluster_power_sensitivity.py"
_spec = importlib.util.spec_from_file_location("s1_cluster_power_sensitivity", _module_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError("could not load S1 cluster sensitivity script")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
analyze_manifest = _module.analyze_manifest


def test_cluster_sensitivity_uses_manifest_allocation_and_no_labels():
    manifest = {
        "allocation": {
            "task_to_group": {
                "task-a1": "family-a",
                "task-a2": "family-a",
                "task-b1": "family-b",
            },
            "task_identity_roles": {
                "task-a1": "confirmatory",
                "task-a2": "confirmatory",
                "task-b1": "confirmatory",
            },
        }
    }
    result = analyze_manifest(manifest)
    confirmatory = result["partitions"]["confirmatory"]
    assert confirmatory["task_count"] == 3
    assert confirmatory["family_group_count"] == 2
    assert confirmatory["singleton_group_count"] == 1
    assert confirmatory["multi_task_group_count"] == 1
    assert confirmatory["family_size_distribution"] == {"1": 1, "2": 1}
    assert result["confirmatory_unequal_cluster_design"]["sum_squared_family_sizes"] == 5
    assert result["uses_outcome_labels"] is False
    for scenario in result["paired_cluster_power_sensitivity"]:
        assert scenario["observed_provisional_cluster_count"] == 2
        assert 0.0 <= scenario["power_at_observed_provisional_cluster_count"] <= 1.0


def test_cluster_mapping_and_role_keys_must_match():
    manifest = {
        "allocation": {
            "task_to_group": {"task-a": "family-a"},
            "task_identity_roles": {"task-b": "confirmatory"},
        }
    }
    with pytest.raises(ValueError, match="keys do not match"):
        analyze_manifest(manifest)
