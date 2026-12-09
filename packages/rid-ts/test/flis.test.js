import test from "node:test";
import assert from "node:assert/strict";
import { computeFlis, flisLimits } from "../src/index.js";

const interventions = ["a", "b"];
const rows = [
  { coalition: [], loss: 10 },
  { coalition: ["a"], loss: 8 },
  { coalition: ["b"], loss: 7 },
  { coalition: ["a", "b"], loss: 4 },
];

test("computes the pair dividend and Shapley allocation", () => {
  const result = computeFlis(interventions, rows);
  const pair = result.interactions.find((row) => row.coalition.length === 2);
  assert.equal(pair.value, 1);
  assert.equal(result.shapleyValues[0].value, 2.5);
  assert.equal(result.shapleyValues[1].value, 3.5);
});

test("rejects incomplete and non-finite tables", () => {
  assert.throws(() => computeFlis(["a"], [{ coalition: [], loss: 1 }]), /incomplete/);
  assert.throws(() => computeFlis(["a"], [
    { coalition: [], loss: Number.NaN },
    { coalition: ["a"], loss: 0 },
  ]), /finite/);
});

test("rejects duplicate and unknown identifiers", () => {
  assert.throws(() => computeFlis(["a", "a"], []), /duplicate intervention/);
  assert.throws(() => computeFlis(["a"], [
    { coalition: [], loss: 1 },
    { coalition: ["x"], loss: 0 },
  ]), /unknown intervention/);
});

test("publishes the explicit exponential-compute cap", () => {
  assert.equal(flisLimits.maxInterventions, 20);
});


test("uses the normative Unicode White_Space set", () => {
  assert.throws(() => computeFlis(["\u0085"], []), /non-empty well-formed Unicode/);
  const result = computeFlis(["\u001c"], [
    { coalition: [], loss: 1 },
    { coalition: ["\u001c"], loss: 0.5 },
  ]);
  assert.equal(result.interactions.length, 1);
});
