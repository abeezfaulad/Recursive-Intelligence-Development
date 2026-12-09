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
analyze_development_pilot = _module.analyze_development_pilot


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



def test_development_pilot_power_uses_aid_cluster_means_without_confirmatory_labels():
    manifest = {
        "dataset": {"task_names": ["a", "b", "c", "d", "e", "f"]},
        "allocation": {
            "task_to_group": {
                "a": "aid-1",
                "b": "aid-1",
                "c": "aid-2",
                "d": "aid-3",
                "e": "aid-4",
                "f": "aid-5",
            },
            "task_identity_roles": {
                "a": "development",
                "b": "development",
                "c": "development",
                "d": "development",
                "e": "confirmatory",
                "f": "confirmatory",
            },
        },
        "leakage_controls": {
            "confirmatory_query_label_values_parsed": False,
        },
    }
    pilot = {
        "confirmatory_query_labels_accessed": False,
        "primary_parameter_match_passed": True,
        "per_seed": {
            "1": {
                "paired_differences_by_task": {
                    "learned_rid_minus_matched_adapter_control": {
                        "0": -1.0,
                        "1": 0.0,
                        "2": 1.0,
                        "3": -2.0,
                    }
                }
            },
            "2": {
                "paired_differences_by_task": {
                    "learned_rid_minus_matched_adapter_control": {
                        "0": -3.0,
                        "1": 2.0,
                        "2": 3.0,
                        "3": -4.0,
                    }
                }
            },
        },
    }
    result = analyze_development_pilot(
        manifest, pilot, bootstrap_replicates=200, bootstrap_seed=17
    )
    assert result["development_task_count"] == 4
    assert result["development_AID_cluster_count"] == 3
    assert result["confirmatory_AID_cluster_count"] == 2
    assert result["equal_AID_weighted_mean"] == pytest.approx(-0.5)
    assert result["task_weighted_mean"] == pytest.approx(-0.5)
    assert result["minimum_detectable_absolute_effect_for_80pct_power"] > 0
    assert result["status"] == "development_only_power_sensitivity_not_confirmatory"


def test_development_power_rejects_any_confirmatory_label_access():
    manifest = {
        "dataset": {"task_names": ["a", "b", "c"]},
        "allocation": {
            "task_to_group": {"a": "g1", "b": "g2", "c": "g3"},
            "task_identity_roles": {
                "a": "development",
                "b": "development",
                "c": "confirmatory",
            },
        },
        "leakage_controls": {
            "confirmatory_query_label_values_parsed": False,
        },
    }
    pilot = {
        "confirmatory_query_labels_accessed": True,
        "primary_parameter_match_passed": True,
        "per_seed": {},
    }
    with pytest.raises(ValueError, match="must not have accessed"):
        analyze_development_pilot(manifest, pilot)
