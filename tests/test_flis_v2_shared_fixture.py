import json
from pathlib import Path

from rid.core import compute_flis


def test_python_reference_matches_shared_v2_flis_fixture():
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "spec"
        / "v2"
        / "fixtures"
        / "flis-pair.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    losses = {
        frozenset(row["coalition"]): row["loss"]
        for row in fixture["coalition_losses"]
    }

    result = compute_flis(losses, fixture["interventions"])
    tolerance = fixture["comparison_tolerance"]
    expected = fixture["expected"]

    assert abs(result.baseline_loss - expected["baseline_loss"]) <= tolerance
    for row in expected["improvements"]:
        coalition = frozenset(row["coalition"])
        assert abs(result.improvements[coalition] - row["value"]) <= tolerance
    for row in expected["interactions"]:
        coalition = frozenset(row["coalition"])
        assert abs(result.interactions[coalition] - row["value"]) <= tolerance

    # Shapley values are the equal-share allocation of every Möbius dividend.
    actual_shapley = {item: 0.0 for item in fixture["interventions"]}
    for coalition, dividend in result.interactions.items():
        share = dividend / len(coalition)
        for item in coalition:
            actual_shapley[item] += share
    for row in expected["shapley_values"]:
        assert abs(actual_shapley[row["intervention"]] - row["value"]) <= tolerance
