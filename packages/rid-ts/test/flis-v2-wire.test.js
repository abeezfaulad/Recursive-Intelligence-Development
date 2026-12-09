import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  FlisV2Error,
  computeFlisV2,
  computeFlisV2Json,
  flisV2ErrorEnvelope,
  serializeFlisV2Error,
} from "../src/index.js";

const fixtureUrl = new URL("../../../spec/v2/fixtures/flis-pair.json", import.meta.url);
const canonicalUrl = new URL("../../../spec/v2/fixtures/flis-pair.jcs", import.meta.url);
const fixture = JSON.parse(readFileSync(fixtureUrl, "utf8"));
const request = {
  spec_version: fixture.spec_version,
  operation: fixture.operation,
  interventions: fixture.interventions,
  coalition_losses: fixture.coalition_losses,
};

test("TypeScript FLIS v2 wire result matches the exact cross-language JCS fixture", () => {
  const actual = computeFlisV2Json(request);
  const expected = readFileSync(canonicalUrl, "utf8").trimEnd();
  assert.equal(actual, expected);
  assert.deepEqual(computeFlisV2(request), JSON.parse(expected));
});

test("TypeScript FLIS v2 response preserves Unicode identifiers without normalization", () => {
  const input = {
    spec_version: "2.0",
    operation: "compute_flis",
    interventions: ["é", "e\u0301"],
    coalition_losses: [
      { coalition: [], loss: 3 },
      { coalition: ["é"], loss: 2 },
      { coalition: ["e\u0301"], loss: 1 },
      { coalition: ["é", "e\u0301"], loss: 0 },
    ],
  };
  const output = JSON.parse(computeFlisV2Json(input));
  assert.deepEqual(output.result.interventions, ["é", "e\u0301"]);
});

test("TypeScript FLIS v2 emits the shared structured error envelope", () => {
  const error = new FlisV2Error("DUPLICATE_INTERVENTION", "duplicate intervention identifiers are invalid");
  assert.deepEqual(flisV2ErrorEnvelope(error), {
    spec_version: "2.0",
    operation: "compute_flis",
    error: {
      code: "DUPLICATE_INTERVENTION",
      message: "duplicate intervention identifiers are invalid",
    },
  });
  assert.equal(
    serializeFlisV2Error(error),
    '{"error":{"code":"DUPLICATE_INTERVENTION","message":"duplicate intervention identifiers are invalid"},"operation":"compute_flis","spec_version":"2.0"}',
  );
});

test("TypeScript FLIS v2 uses normative error categories", () => {
  const cases = [
    [{ ...request, interventions: ["a", "a"] }, "DUPLICATE_INTERVENTION"],
    [{ ...request, interventions: [" "] }, "EMPTY_OR_INVALID_IDENTIFIER"],
    [{ ...request, interventions: Array.from({ length: 21 }, (_, i) => String(i)) }, "LIMIT_EXCEEDED"],
    [{
      ...request,
      coalition_losses: request.coalition_losses.map((row, index) =>
        index === 0 ? { ...row, loss: "10" } : row),
    }, "INVALID_ARGUMENT"],
    [{
      ...request,
      coalition_losses: request.coalition_losses.map((row, index) =>
        index === 0 ? { ...row, loss: Number.POSITIVE_INFINITY } : row),
    }, "NONFINITE_INPUT"],
  ];
  for (const [input, code] of cases) {
    assert.throws(() => computeFlisV2(input), (error) =>
      error instanceof FlisV2Error && error.code === code);
  }
});

test("TypeScript FLIS v2 rejects duplicate coalition rows and non-finite results", () => {
  const duplicate = {
    spec_version: "2.0",
    operation: "compute_flis",
    interventions: ["a"],
    coalition_losses: [
      { coalition: [], loss: 1 },
      { coalition: ["a"], loss: 0.5 },
      { coalition: ["a"], loss: 0.5 },
    ],
  };
  assert.throws(() => computeFlisV2(duplicate), { code: "DUPLICATE_COALITION" });

  const overflow = {
    spec_version: "2.0",
    operation: "compute_flis",
    interventions: ["a", "b"],
    coalition_losses: [
      { coalition: [], loss: 0 },
      { coalition: ["a"], loss: -1.7e308 },
      { coalition: ["b"], loss: 1.7e308 },
      { coalition: ["a", "b"], loss: -1.7e308 },
    ],
  };
  assert.throws(() => computeFlisV2(overflow), { code: "NONFINITE_RESULT" });
});


test("TypeScript adapter matches the shared invalid-request error corpus", () => {
  const invalidUrl = new URL(
    "../../../spec/v2/fixtures/flis-invalid-cases.json",
    import.meta.url,
  );
  const invalidFixture = JSON.parse(readFileSync(invalidUrl, "utf8"));
  assert.equal(invalidFixture.spec_version, "2.0");
  assert.equal(invalidFixture.operation, "compute_flis");

  for (const item of invalidFixture.cases) {
    assert.throws(
      () => computeFlisV2(item.request),
      (error) => error instanceof FlisV2Error
        && error.code === item.expected_error_code,
      `shared invalid fixture: ${item.id}`,
    );
  }
});
