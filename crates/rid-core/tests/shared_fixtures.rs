use rid_core::{compute_flis, CoalitionLoss, CoalitionValue};
use serde_json::Value;

const FIXTURES: &[&str] = &[
    include_str!("../../../spec/v2/fixtures/flis-empty.json"),
    include_str!("../../../spec/v2/fixtures/flis-singleton.json"),
    include_str!("../../../spec/v2/fixtures/flis-pair.json"),
    include_str!("../../../spec/v2/fixtures/flis-triple.json"),
    include_str!("../../../spec/v2/fixtures/flis-unicode-order.json"),
];

fn close(actual: f64, expected: f64, absolute: f64, relative: f64) {
    let tolerance = absolute + relative * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
    );
}

fn expected_rows(value: &Value) -> Vec<CoalitionValue> {
    value
        .as_array()
        .expect("expected rows must be an array")
        .iter()
        .map(|row| CoalitionValue {
            coalition: row["coalition"]
                .as_array()
                .expect("coalition must be an array")
                .iter()
                .map(|member| member.as_str().expect("member must be a string").to_string())
                .collect(),
            value: row["value"].as_f64().expect("value must be numeric"),
        })
        .collect()
}

fn assert_rows(actual: &[CoalitionValue], expected: &[CoalitionValue], abs: f64, rel: f64) {
    assert_eq!(actual.len(), expected.len(), "row count differs");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.coalition, expected.coalition, "coalition/order differs");
        close(actual.value, expected.value, abs, rel);
    }
}

fn check_fixture(raw: &str) {
    let fixture: Value = serde_json::from_str(raw).expect("fixture JSON must parse");
    assert_eq!(fixture["spec_version"], "2.0");
    assert_eq!(fixture["operation"], "compute_flis");

    let interventions: Vec<String> = fixture["interventions"]
        .as_array()
        .expect("interventions must be an array")
        .iter()
        .map(|value| value.as_str().expect("ID must be a string").to_string())
        .collect();

    let coalition_losses: Vec<CoalitionLoss> = fixture["coalition_losses"]
        .as_array()
        .expect("coalition_losses must be an array")
        .iter()
        .map(|row| CoalitionLoss {
            coalition: row["coalition"]
                .as_array()
                .expect("coalition must be an array")
                .iter()
                .map(|member| member.as_str().expect("member must be a string").to_string())
                .collect(),
            loss: row["loss"].as_f64().expect("loss must be numeric"),
        })
        .collect();

    let actual = compute_flis(&interventions, &coalition_losses)
        .expect("fixture input must be valid");
    let expected = &fixture["expected"];
    let absolute = fixture["comparison_tolerance"]["absolute"].as_f64().unwrap();
    let relative = fixture["comparison_tolerance"]["relative"].as_f64().unwrap();

    assert_eq!(actual.interventions, interventions);
    close(
        actual.baseline_loss,
        expected["baseline_loss"].as_f64().unwrap(),
        absolute,
        relative,
    );

    let expected_improvements = expected_rows(&expected["improvements"]);
    let expected_interactions = expected_rows(&expected["interactions"]);
    assert_rows(&actual.improvements, &expected_improvements, absolute, relative);
    assert_rows(&actual.interactions, &expected_interactions, absolute, relative);

    let shapley = expected["shapley_values"].as_array().unwrap();
    assert_eq!(actual.shapley_values.len(), shapley.len());
    for ((actual_id, actual_value), expected_row) in actual.shapley_values.iter().zip(shapley) {
        assert_eq!(actual_id, expected_row["intervention"].as_str().unwrap());
        close(
            *actual_value,
            expected_row["value"].as_f64().unwrap(),
            absolute,
            relative,
        );
    }
}

#[test]
fn every_shared_v2_fixture_matches() {
    for fixture in FIXTURES {
        check_fixture(fixture);
    }
}
