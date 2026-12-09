import json
from pathlib import Path

import pytest

from rid.core import FLISV2Error, compute_flis_v2


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "spec" / "v2" / "fixtures"


def _close(actual: float, expected: float, tolerance: dict[str, float]) -> bool:
    return abs(actual - expected) <= tolerance["absolute"] + tolerance["relative"] * max(
        abs(actual), abs(expected)
    )


def test_python_v2_adapter_matches_every_shared_fixture():
    for path in sorted(FIXTURE_DIR.glob("flis-*.json")):
        fixture = json.loads(path.read_text(encoding="utf-8"))
        # Invalid-request fixtures have a "cases" array and are tested below.
        if "coalition_losses" not in fixture:
            continue
        actual = compute_flis_v2({key: fixture[key] for key in (
            "spec_version", "operation", "interventions", "coalition_losses"
        )})["result"]
        expected = fixture["expected"]
        tolerance = fixture["comparison_tolerance"]
        assert actual["interventions"] == fixture["interventions"]
        assert _close(actual["baseline_loss"], expected["baseline_loss"], tolerance)
        for key in ("improvements", "interactions"):
            assert len(actual[key]) == len(expected[key])
            for got, want in zip(actual[key], expected[key], strict=True):
                assert got["coalition"] == want["coalition"]
                assert _close(got["value"], want["value"], tolerance)
        assert len(actual["shapley_values"]) == len(expected["shapley_values"])
        for got, want in zip(actual["shapley_values"], expected["shapley_values"], strict=True):
            assert got["intervention"] == want["intervention"]
            assert _close(got["value"], want["value"], tolerance)


def test_v2_adapter_rejects_duplicate_set_valued_rows_before_mapping():
    request = {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "interventions": ["a"],
        "coalition_losses": [
            {"coalition": [], "loss": 1.0},
            {"coalition": ["a"], "loss": 0.5},
            {"coalition": ["a"], "loss": 0.5},
        ],
    }
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2(request)
    assert error.value.code == "DUPLICATE_COALITION"


def test_v2_adapter_rejects_nonfinite_arithmetic_results():
    request = {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "interventions": ["a"],
        "coalition_losses": [
            {"coalition": [], "loss": 1.0e308},
            {"coalition": ["a"], "loss": -1.0e308},
        ],
    }
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2(request)
    assert error.value.code == "NONFINITE_RESULT"


def test_v2_adapter_rejects_surrogates_and_bool_losses():
    base = {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "interventions": ["a"],
        "coalition_losses": [
            {"coalition": [], "loss": 1.0},
            {"coalition": ["a"], "loss": 0.5},
        ],
    }
    invalid_identifier = {**base, "interventions": ["\ud800"]}
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2(invalid_identifier)
    assert error.value.code == "EMPTY_OR_INVALID_IDENTIFIER"

    invalid_loss = {**base, "coalition_losses": [
        {"coalition": [], "loss": True},
        {"coalition": ["a"], "loss": 0.5},
    ]}
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2(invalid_loss)
    assert error.value.code == "INVALID_ARGUMENT"


def test_v2_adapter_uses_normative_error_categories():
    base = {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "interventions": ["a"],
        "coalition_losses": [
            {"coalition": [], "loss": 1.0},
            {"coalition": ["a"], "loss": 0.5},
        ],
    }
    cases = [
        ({**base, "interventions": ["a", "a"]}, "DUPLICATE_INTERVENTION"),
        ({**base, "interventions": [" "]}, "EMPTY_OR_INVALID_IDENTIFIER"),
        ({**base, "interventions": list(map(str, range(21)))}, "LIMIT_EXCEEDED"),
        ({**base, "coalition_losses": [
            {"coalition": [], "loss": 1.0},
            {"coalition": ["a"], "loss": "0.5"},
        ]}, "INVALID_ARGUMENT"),
    ]
    for request, expected_code in cases:
        with pytest.raises(FLISV2Error) as error:
            compute_flis_v2(request)
        assert error.value.code == expected_code


@pytest.mark.parametrize("whitespace", ["\u0085", "\u00a0", "\u3000"])
def test_v2_adapter_rejects_unicode_white_space_only_identifiers(whitespace):
    request = {
        "spec_version": "2.0", "operation": "compute_flis",
        "interventions": [whitespace], "coalition_losses": [],
    }
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2(request)
    assert error.value.code == "EMPTY_OR_INVALID_IDENTIFIER"


def test_v2_adapter_does_not_use_python_specific_isspace_membership():
    request = {
        "spec_version": "2.0", "operation": "compute_flis",
        "interventions": ["\u001c"],
        "coalition_losses": [
            {"coalition": [], "loss": 1.0},
            {"coalition": ["\u001c"], "loss": 0.5},
        ],
    }
    assert compute_flis_v2(request)["result"]["interventions"] == ["\u001c"]


def test_v2_adapter_is_available_from_canonical_public_facade():
    import rid
    from rid.api import FLISV2Error as PublicFLISV2Error
    from rid.api import MAX_INTERVENTIONS as PublicMaxInterventions
    from rid.api import compute_flis_v2 as public_compute_flis_v2

    assert rid.compute_flis_v2 is public_compute_flis_v2
    assert rid.FLISV2Error is PublicFLISV2Error
    assert PublicMaxInterventions == 20


def test_python_adapter_matches_shared_invalid_request_error_corpus():
    fixture = json.loads(
        (FIXTURE_DIR.parent / "invalid" / "flis-invalid-cases.json").read_text(encoding="utf-8")
    )
    assert fixture["spec_version"] == "2.0"
    assert fixture["operation"] == "compute_flis"

    for case in fixture["cases"]:
        with pytest.raises(FLISV2Error) as error:
            compute_flis_v2(case["request"])
        assert error.value.code == case["expected_error_code"], case["id"]
