use rid_core::{
    compute_flis_v2_json,
    serialize_flis_v2_error,
    FlisWireError,
};
use serde_json::{json, Value};

const PAIR_FIXTURE: &str = include_str!("../../../spec/v2/fixtures/flis-pair.json");
const PAIR_JCS: &str = include_str!("../../../spec/v2/fixtures/flis-pair.jcs");

#[test]
fn rust_wire_adapter_matches_shared_jcs_bytes_exactly() {
    let fixture: Value = serde_json::from_str(PAIR_FIXTURE).unwrap();
    let request = json!({
        "spec_version": fixture["spec_version"],
        "operation": fixture["operation"],
        "interventions": fixture["interventions"],
        "coalition_losses": fixture["coalition_losses"],
    });
    let raw = serde_json::to_string(&request).unwrap();
    let actual = compute_flis_v2_json(&raw).unwrap();
    assert_eq!(actual, PAIR_JCS.trim_end());
}

#[test]
fn rust_wire_adapter_rejects_duplicate_json_object_members() {
    let raw = r#"{"spec_version":"2.0","spec_version":"2.0","operation":"compute_flis","interventions":[],"coalition_losses":[{"coalition":[],"loss":1}]}"#;
    let error = compute_flis_v2_json(raw).unwrap_err();
    assert_eq!(error.code, "INVALID_ARGUMENT");
}

#[test]
fn rust_wire_error_uses_the_shared_canonical_envelope() {
    let error = FlisWireError {
        code: "DUPLICATE_INTERVENTION",
        message: "duplicate intervention identifiers are invalid".to_string(),
    };
    let actual = serialize_flis_v2_error(&error).unwrap();
    assert_eq!(
        actual,
        r#"{"error":{"code":"DUPLICATE_INTERVENTION","message":"duplicate intervention identifiers are invalid"},"operation":"compute_flis","spec_version":"2.0"}"#
    );
}


const INVALID_FIXTURES: &str =
    include_str!("../../../spec/v2/fixtures/flis-invalid-cases.json");

#[test]
fn rust_wire_adapter_matches_shared_invalid_request_error_corpus() {
    let fixture: Value = serde_json::from_str(INVALID_FIXTURES).unwrap();
    assert_eq!(fixture["spec_version"], "2.0");
    assert_eq!(fixture["operation"], "compute_flis");

    for case in fixture["cases"].as_array().unwrap() {
        let raw = serde_json::to_string(&case["request"]).unwrap();
        let error = compute_flis_v2_json(&raw).unwrap_err();
        assert_eq!(
            error.code,
            case["expected_error_code"].as_str().unwrap(),
            "shared invalid fixture {}",
            case["id"].as_str().unwrap(),
        );
    }
}
