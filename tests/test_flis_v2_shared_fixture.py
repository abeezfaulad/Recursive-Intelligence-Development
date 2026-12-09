import json
from pathlib import Path

from rid.core import compute_flis


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "spec" / "v2" / "fixtures"


def _close(actual: float, expected: float, tolerance: dict[str, float]) -> bool:
    absolute = tolerance["absolute"]
    relative = tolerance["relative"]
    return abs(actual - expected) <= absolute + relative * max(
        abs(actual), abs(expected)
    )


def test_python_reference_matches_every_shared_v2_flis_fixture():
    fixture_paths = sorted(FIXTURE_DIR.glob("flis-*.json"))
    assert fixture_paths, "the shared FLIS fixture directory must not be empty"

    for fixture_path in fixture_paths:
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        assert fixture["spec_version"] == "2.0"
        assert fixture["operation"] == "compute_flis"
        # Error-only corpora are exercised by the dedicated adapter tests.
        if "coalition_losses" not in fixture:
            continue

        losses = {
            frozenset(row["coalition"]): row["loss"]
            for row in fixture["coalition_losses"]
        }
        result = compute_flis(losses, fixture["interventions"])
        tolerance = fixture["comparison_tolerance"]
        expected = fixture["expected"]

        assert _close(result.baseline_loss, expected["baseline_loss"], tolerance)

        # The Python reference intentionally returns mappings, not wire rows.
        for row in expected["improvements"]:
            coalition = frozenset(row["coalition"])
            assert _close(result.improvements[coalition], row["value"], tolerance)

        for row in expected["interactions"]:
            coalition = frozenset(row["coalition"])
            assert _close(result.interactions[coalition], row["value"], tolerance)

        # Shapley allocation is derived from the exact Möbius dividends.
        actual_shapley = {item: 0.0 for item in fixture["interventions"]}
        for coalition, dividend in result.interactions.items():
            share = dividend / len(coalition)
            for item in fixture["interventions"]:
                if item in coalition:
                    actual_shapley[item] += share

        for row in expected["shapley_values"]:
            assert _close(
                actual_shapley[row["intervention"]], row["value"], tolerance
            )
