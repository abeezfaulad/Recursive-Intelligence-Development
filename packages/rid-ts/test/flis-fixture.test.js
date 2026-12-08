import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computeFlis } from "../src/index.js";

const fixtureUrl = new URL("../../../spec/v2/fixtures/flis-pair.json", import.meta.url);
const fixture = JSON.parse(readFileSync(fixtureUrl, "utf8"));

test("matches the shared RID v2 FLIS fixture", () => {
  const actual = computeFlis(fixture.interventions, fixture.coalition_losses);
  const tolerance = fixture.comparison_tolerance;
  const close = (a, b) => Math.abs(a - b) <= tolerance;
  assert.ok(close(actual.baselineLoss, fixture.expected.baseline_loss));
  assert.deepEqual(actual.improvements.map((x) => x.coalition), fixture.expected.improvements.map((x) => x.coalition));
  actual.improvements.forEach((x, i) => assert.ok(close(x.value, fixture.expected.improvements[i].value)));
  assert.deepEqual(actual.interactions.map((x) => x.coalition), fixture.expected.interactions.map((x) => x.coalition));
  actual.interactions.forEach((x, i) => assert.ok(close(x.value, fixture.expected.interactions[i].value)));
  actual.shapleyValues.forEach((x, i) => {
    assert.equal(x.intervention, fixture.expected.shapley_values[i].intervention);
    assert.ok(close(x.value, fixture.expected.shapley_values[i].value));
  });
});
