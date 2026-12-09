import test from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { computeFlis } from "../src/index.js";

const fixtureDirectory = fileURLToPath(new URL("../../../spec/v2/fixtures/", import.meta.url));
const fixtureNames = readdirSync(fixtureDirectory)
  .filter((name) => name.startsWith("flis-") && name.endsWith(".json"))
  .filter((name) => {
    const url = new URL("../../../spec/v2/fixtures/" + name, import.meta.url);
    const fixture = JSON.parse(readFileSync(url, "utf8"));
    return Array.isArray(fixture.interventions)
      && Array.isArray(fixture.coalition_losses)
      && fixture.expected !== undefined
      && fixture.comparison_tolerance !== undefined;
  })
  .sort();

function close(actual, expected, tolerance) {
  return Math.abs(actual - expected) <= tolerance.absolute
    + tolerance.relative * Math.max(Math.abs(actual), Math.abs(expected));
}

for (const fixtureName of fixtureNames) {
  test("matches shared RID v2 fixture: " + fixtureName, () => {
    const fixtureUrl = new URL("../../../spec/v2/fixtures/" + fixtureName, import.meta.url);
    const fixture = JSON.parse(readFileSync(fixtureUrl, "utf8"));
    assert.equal(fixture.spec_version, "2.0");
    assert.equal(fixture.operation, "compute_flis");

    const actual = computeFlis(fixture.interventions, fixture.coalition_losses);
    const expected = fixture.expected;
    const tolerance = fixture.comparison_tolerance;

    assert.ok(close(actual.baselineLoss, expected.baseline_loss, tolerance));
    assert.deepEqual(actual.interventions, fixture.interventions);
    assert.deepEqual(
      actual.improvements.map((row) => row.coalition),
      expected.improvements.map((row) => row.coalition),
    );
    actual.improvements.forEach((row, index) => {
      assert.ok(close(row.value, expected.improvements[index].value, tolerance));
    });
    assert.deepEqual(
      actual.interactions.map((row) => row.coalition),
      expected.interactions.map((row) => row.coalition),
    );
    actual.interactions.forEach((row, index) => {
      assert.ok(close(row.value, expected.interactions[index].value, tolerance));
    });
    assert.deepEqual(
      actual.shapleyValues.map((row) => row.intervention),
      expected.shapley_values.map((row) => row.intervention),
    );
    actual.shapleyValues.forEach((row, index) => {
      assert.ok(close(row.value, expected.shapley_values[index].value, tolerance));
    });
  });
}

test("the shared fixture corpus is not empty", () => {
  assert.ok(fixtureNames.length > 0);
});


test("rejects Shapley overflow from finite coalition losses", () => {
  const interventions = ["a", "b"];
  const losses = [
    { coalition: [], loss: 0 },
    { coalition: ["a"], loss: -1.7e308 },
    { coalition: ["b"], loss: 1.7e308 },
    { coalition: ["a", "b"], loss: -1.7e308 },
  ];
  assert.throws(
    () => computeFlis(interventions, losses),
    { name: "RangeError", message: "FLIS arithmetic produced a non-finite result" },
  );
});
