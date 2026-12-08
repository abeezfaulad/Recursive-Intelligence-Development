import json

import pytest

from rid.benchmarks.s1_goodpcba_confirmatory import (
    _calibration_gate,
    _load_frozen_protocol,
    _paired_contrast,
    _primary_contrast_spec,
)


def _arm_result(offset, status="evaluable"):
    if status != "evaluable":
        return {"status": status, "reason": "test task has only one observed class"}
    return {
        "status": "evaluable",
        "query_class_balanced_log_loss_by_scaffold_and_class": {
            "positive": {"10": 0.2 + offset, "20": 0.3 + offset},
            "negative": {"10": 0.4 + offset, "20": 0.5 + offset},
        },
    }


def test_confirmatory_pairing_uses_same_scaffold_class_cells():
    per_seed = {}
    for seed in (1, 2):
        per_seed[str(seed)] = {
            "candidate": {"confirmatory_by_task": {
                "0": _arm_result(0.0), "1": _arm_result(0.0),
            }},
            "control": {"confirmatory_by_task": {
                "0": _arm_result(0.1), "1": _arm_result(0.1),
            }},
        }
    result = _paired_contrast(per_seed, (1, 2), (0, 1), "candidate", "control")
    assert result["evaluable_task_count"] == 2
    assert result["mean_across_evaluable_tasks"] == pytest.approx(-0.1)
    assert result["task_scaffold_class_cell_count"] == 8
    assert result["primary_two_way_cluster_robust_interval"]["one_sided_upper_confidence_bound"] == pytest.approx(-0.1)


def test_confirmatory_pairing_never_reselects_unevaluable_tasks():
    per_seed = {}
    for seed in (1, 2):
        per_seed[str(seed)] = {
            "candidate": {"confirmatory_by_task": {
                "0": _arm_result(0.0),
                "1": _arm_result(0.0, status="not_evaluable" if seed == 1 else "evaluable"),
            }},
            "control": {"confirmatory_by_task": {
                "0": _arm_result(0.1),
                "1": _arm_result(0.1, status="not_evaluable" if seed == 1 else "evaluable"),
            }},
        }
    result = _paired_contrast(per_seed, (1, 2), (0, 1), "candidate", "control")
    assert result["evaluable_task_ids"] == [0]
    assert "1" in result["unevaluable_tasks"]
    assert result["primary_two_way_cluster_robust_interval"] is None


def test_confirmatory_calibration_gate_requires_every_mcar_scenario(tmp_path):
    artifact = {
        "results": [
            {"missingness_rate_mcar": rate, "empirical_coverage": 0.95,
             "valid_replicates": 500}
            for rate in (0.1, 0.3, 0.5, 0.7)
        ]
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(artifact))
    assert _calibration_gate(path)["status"] == "passed"
    artifact["results"][2]["empirical_coverage"] = 0.85
    path.write_text(json.dumps(artifact))
    assert _calibration_gate(path)["status"] == "failed"


def test_primary_contrast_is_read_from_frozen_model_section():
    protocol = {
        "model": {
            "primary_contrast": {
                "candidate": "learned_rid_relational_gine",
                "control": "learned_rid_matched_adapter_control",
            }
        }
    }
    result = _primary_contrast_spec(protocol)
    assert result["candidate"] == "learned_rid_relational_gine"
    assert result["control"] == "learned_rid_matched_adapter_control"


def test_primary_contrast_rejects_stale_top_level_schema():
    protocol = {
        "primary_contrast": {
            "candidate": "candidate",
            "control": "control",
        }
    }
    with pytest.raises(ValueError, match="model.primary_contrast"):
        _primary_contrast_spec(protocol)


def test_protocol_loader_rejects_bad_contrast_schema_before_archive_check(tmp_path):
    protocol = {
        "protocol_id": "RID-S1-GOODPCBA-CONFIRMATORY-v1",
        "status": "frozen_before_confirmatory_ood_test_label_access",
        "dataset": {"archive_sha256": "not-the-pinned-hash"},
        "primary_contrast": {"candidate": "candidate", "control": "control"},
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="model.primary_contrast"):
        _load_frozen_protocol(path)
