import math

import pytest

from rid.benchmarks.paired_cluster_analysis import analyze_cluster_rows, hoeffding_radius


def _rows():
    return [
        {"cluster_id": "c1", "comparator_loss": "0.8", "rid_loss": "0.4", "retention_damage": "0.02"},
        {"cluster_id": "c2", "comparator_loss": "0.7", "rid_loss": "0.3", "retention_damage": "0.01"},
        {"cluster_id": "c3", "comparator_loss": "0.9", "rid_loss": "0.5", "retention_damage": "0.03"},
    ]


def test_joint_decision_fails_closed_when_bounds_are_too_wide():
    result = analyze_cluster_rows(
        _rows(), superiority_margin=0.05, retention_margin=0.20,
        alpha=0.05, benefit_bounds=(-1, 1), retention_bounds=(0, 1),
    )
    assert result["n_independent_clusters"] == 3
    assert result["joint_decision"] == "NOT_ESTABLISHED"


def test_duplicate_cluster_rejected():
    rows = _rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate cluster_id"):
        analyze_cluster_rows(rows, superiority_margin=0.0, retention_margin=0.5)


def test_out_of_bounds_benefit_rejected():
    rows = _rows()
    rows[0]["comparator_loss"] = "3"
    with pytest.raises(ValueError, match="outside declared bounds"):
        analyze_cluster_rows(rows, superiority_margin=0.0, retention_margin=0.5)


def test_nonfinite_values_rejected():
    rows = _rows()
    rows[0]["rid_loss"] = "nan"
    with pytest.raises(ValueError, match="finite"):
        analyze_cluster_rows(rows, superiority_margin=0.0, retention_margin=0.5)


def test_requires_two_clusters():
    with pytest.raises(ValueError, match="at least two"):
        analyze_cluster_rows(_rows()[:1], superiority_margin=0.0, retention_margin=0.5)


def test_cluster_ids_are_normalized_before_duplicate_check():
    rows = _rows()
    rows[0]["cluster_id"] = "Café"
    rows[1]["cluster_id"] = "cafe\u0301 "
    with pytest.raises(ValueError, match="normalization"):
        analyze_cluster_rows(rows, superiority_margin=0.0, retention_margin=0.5)


def test_cluster_ids_are_casefolded():
    rows = _rows()
    rows[0]["cluster_id"] = "Cluster-A"
    rows[1]["cluster_id"] = "cluster-a"
    with pytest.raises(ValueError, match="normalization"):
        analyze_cluster_rows(rows, superiority_margin=0.0, retention_margin=0.5)


def test_csv_rejects_extra_columns(tmp_path):
    from rid.benchmarks.paired_cluster_analysis import analyze_csv
    path = tmp_path / "outcomes.csv"
    path.write_text(
        "cluster_id,comparator_loss,rid_loss,retention_damage,extra\n"
        "c1,0.8,0.4,0.02,x\n"
        "c2,0.7,0.3,0.01,y\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly"):
        analyze_csv(path, superiority_margin=0.0, retention_margin=0.5)


def test_csv_rejects_ragged_rows(tmp_path):
    from rid.benchmarks.paired_cluster_analysis import analyze_csv
    path = tmp_path / "outcomes.csv"
    path.write_text(
        "cluster_id,comparator_loss,rid_loss,retention_damage\n"
        "c1,0.8,0.4,0.02,extra\n"
        "c2,0.7,0.3,0.01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing or extra"):
        analyze_csv(path, superiority_margin=0.0, retention_margin=0.5)


def test_paired_cluster_hoeffding_radius_handles_subnormal_alpha():
    assert math.isfinite(hoeffding_radius(3, 1e-309, (-1.0, 1.0)))


def test_paired_cluster_analysis_fails_closed_when_bonferroni_alpha_underflows():
    with pytest.raises(ValueError, match="allocation underflowed"):
        analyze_cluster_rows(
            _rows(), superiority_margin=0.0, retention_margin=0.5,
            alpha=float.fromhex("0x0.0000000000001p-1022"),
        )
