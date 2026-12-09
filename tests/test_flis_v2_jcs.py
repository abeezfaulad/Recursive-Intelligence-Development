import json
from pathlib import Path

import pytest

from rid.core import (
    FLISV2Error,
    compute_flis_v2_json,
    serialize_flis_v2_error,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "spec" / "v2" / "fixtures"


def test_pair_result_has_exact_shared_jcs_bytes():
    fixture = json.loads((FIXTURES / "flis-pair.json").read_text(encoding="utf-8"))
    request = {
        key: fixture[key]
        for key in ("spec_version", "operation", "interventions", "coalition_losses")
    }
    actual = compute_flis_v2_json(json.dumps(request, ensure_ascii=False))
    expected = (FIXTURES / "flis-pair.jcs").read_bytes().rstrip(b"\n")
    assert actual == expected


def test_jcs_result_preserves_non_ascii_identifiers_without_normalization():
    request = {
        "spec_version": "2.0",
        "operation": "compute_flis",
        "interventions": ["é", "e\u0301"],
        "coalition_losses": [
            {"coalition": [], "loss": 3},
            {"coalition": ["é"], "loss": 2},
            {"coalition": ["e\u0301"], "loss": 1},
            {"coalition": ["é", "e\u0301"], "loss": 0},
        ],
    }
    wire = compute_flis_v2_json(json.dumps(request, ensure_ascii=False))
    decoded = json.loads(wire)
    assert decoded["result"]["interventions"] == ["é", "e\u0301"]
    assert b"é".decode("utf-8").encode("utf-8") in wire


def test_raw_json_duplicate_member_names_are_rejected():
    raw = (
        '{"spec_version":"2.0","spec_version":"2.0",'
        '"operation":"compute_flis","interventions":[],"coalition_losses":[{"coalition":[],"loss":1}]}'
    )
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2_json(raw)
    assert error.value.code == "INVALID_ARGUMENT"


def test_nonstandard_nonfinite_json_tokens_are_rejected():
    raw = (
        '{"spec_version":"2.0","operation":"compute_flis","interventions":["a"],'
        '"coalition_losses":[{"coalition":[],"loss":NaN},{"coalition":["a"],"loss":0}]}'
    )
    with pytest.raises(FLISV2Error) as error:
        compute_flis_v2_json(raw)
    assert error.value.code == "NONFINITE_INPUT"


def test_error_envelope_uses_shared_codes_and_canonical_bytes():
    error = FLISV2Error("DUPLICATE_INTERVENTION", "duplicate intervention identifiers are invalid")
    wire = serialize_flis_v2_error(error)
    assert wire == (
        b'{"error":{"code":"DUPLICATE_INTERVENTION",'
        b'"message":"duplicate intervention identifiers are invalid"},'
        b'"operation":"compute_flis","spec_version":"2.0"}'
    )
