const MAX_INTERVENTIONS = 20;

function compareUnicodeScalarStrings(left, right) {
  const leftPoints = Array.from(left, (character) => character.codePointAt(0));
  const rightPoints = Array.from(right, (character) => character.codePointAt(0));
  const length = Math.min(leftPoints.length, rightPoints.length);
  for (let index = 0; index < length; index += 1) {
    if (leftPoints[index] < rightPoints[index]) return -1;
    if (leftPoints[index] > rightPoints[index]) return 1;
  }
  return leftPoints.length - rightPoints.length;
}

function isWellFormedUnicode(value) {
  for (let index = 0; index < value.length; index += 1) {
    const unit = value.charCodeAt(index);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const next = value.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return false;
      index += 1;
    } else if (unit >= 0xdc00 && unit <= 0xdfff) {
      return false;
    }
  }
  return true;
}

function isUnicodeWhiteSpaceOnly(value) {
  if (value.length === 0) return false;
  for (const character of value) {
    const point = character.codePointAt(0);
    const white = (point >= 0x0009 && point <= 0x000d)
      || point === 0x0020 || point === 0x0085 || point === 0x00a0 || point === 0x1680
      || (point >= 0x2000 && point <= 0x200a)
      || point === 0x2028 || point === 0x2029 || point === 0x202f
      || point === 0x205f || point === 0x3000;
    if (!white) return false;
  }
  return true;
}

function canonicalCoalition(coalition) {
  return [...coalition].sort(compareUnicodeScalarStrings);
}

function coalitionKey(coalition) {
  return JSON.stringify(canonicalCoalition(coalition));
}

/**
 * Compute exact finite-set FLIS from a complete table of coalition losses.
 * Each row is { coalition: string[], loss: number }; include the empty set.
 * No sampling or model training is performed.
 */
export function computeFlis(interventions, coalitionLosses) {
  if (!Array.isArray(interventions) || !Array.isArray(coalitionLosses)) {
    throw new TypeError("interventions and coalitionLosses must be arrays");
  }
  const n = interventions.length;
  if (n > MAX_INTERVENTIONS) throw new RangeError("exact FLIS is limited to " + MAX_INTERVENTIONS + " interventions");
  const known = new Set();
  for (const id of interventions) {
    if (typeof id !== "string" || isUnicodeWhiteSpaceOnly(id) || !isWellFormedUnicode(id)) {
      throw new TypeError("intervention identifiers must be non-empty well-formed Unicode strings");
    }
    if (known.has(id)) throw new TypeError("duplicate intervention: " + id);
    known.add(id);
  }

  const losses = new Map();
  for (const row of coalitionLosses) {
    if (!row || !Array.isArray(row.coalition) || typeof row.loss !== "number" || !Number.isFinite(row.loss)) {
      throw new TypeError("each coalition row must contain coalition:string[] and finite loss:number");
    }
    const members = new Set();
    for (const id of row.coalition) {
      if (typeof id !== "string" || !isWellFormedUnicode(id)) {
        throw new TypeError("coalition members must be well-formed Unicode strings");
      }
      if (!known.has(id)) {
        throw new TypeError("unknown intervention: " + id);
      }
      if (members.has(id)) throw new TypeError("coalition contains duplicate intervention identifiers");
      members.add(id);
    }
    const key = coalitionKey(row.coalition);
    if (losses.has(key)) throw new TypeError("duplicate coalition key");
    losses.set(key, row.loss);
  }

  const total = 2 ** n;
  if (losses.size !== total) throw new TypeError("coalition loss table is incomplete; expected " + total + ", received " + losses.size);
  const baselineLoss = losses.get("[]");
  if (baselineLoss === undefined) throw new TypeError("empty-coalition loss is required");

  const coalitions = new Array(total);
  const values = new Array(total);
  for (let mask = 0; mask < total; mask += 1) {
    const coalition = [];
    for (let bit = 0; bit < n; bit += 1) if ((mask & (1 << bit)) !== 0) coalition.push(interventions[bit]);
    const loss = losses.get(coalitionKey(coalition));
    if (loss === undefined) throw new TypeError("coalition loss table is incomplete");
    coalitions[mask] = coalition;
    values[mask] = baselineLoss - loss;
  }

  // In-place subset Möbius transform: O(n * 2^n).
  for (let bit = 0; bit < n; bit += 1) {
    const bitMask = 1 << bit;
    for (let mask = 0; mask < total; mask += 1) {
      if ((mask & bitMask) !== 0) values[mask] -= values[mask ^ bitMask];
    }
  }
  if (values.some((value) => !Number.isFinite(value))) throw new RangeError("FLIS arithmetic produced a non-finite result");

  const improvements = coalitions.map((coalition) => ({
    coalition: canonicalCoalition(coalition),
    value: baselineLoss - losses.get(coalitionKey(coalition)),
  }));
  const interactions = coalitions.slice(1).map((coalition, index) => ({
    coalition: canonicalCoalition(coalition),
    value: values[index + 1],
  }));
  const shapleyValues = interventions.map((id) => {
    let value = 0;
    for (const row of interactions) if (row.coalition.includes(id)) value += row.value / row.coalition.length;
    return { intervention: id, value };
  });

  if (shapleyValues.some((row) => !Number.isFinite(row.value))) {
    throw new RangeError("FLIS arithmetic produced a non-finite result");
  }

  return { interventions: [...interventions], baselineLoss, improvements, interactions, shapleyValues };
}

export const flisLimits = Object.freeze({ maxInterventions: MAX_INTERVENTIONS });


import canonicalize from "canonicalize";

const V2_ERROR_CODES = new Set([
  "INVALID_ARGUMENT",
  "EMPTY_OR_INVALID_IDENTIFIER",
  "DUPLICATE_INTERVENTION",
  "UNKNOWN_INTERVENTION",
  "DUPLICATE_COALITION",
  "INCOMPLETE_COALITION_TABLE",
  "NONFINITE_INPUT",
  "NONFINITE_RESULT",
  "LIMIT_EXCEEDED",
]);

export class FlisV2Error extends Error {
  constructor(code, message) {
    super(message);
    this.name = "FlisV2Error";
    this.code = code;
  }
}

function v2Fail(code, message) {
  throw new FlisV2Error(code, message);
}

function isRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validateV2Identifier(value, label) {
  if (typeof value !== "string" || value.length === 0
      || isUnicodeWhiteSpaceOnly(value) || !isWellFormedUnicode(value)) {
    v2Fail("EMPTY_OR_INVALID_IDENTIFIER", label + " must be a non-empty Unicode scalar string");
  }
  return value;
}

function exactKeys(value, expected) {
  const actual = Object.keys(value).sort();
  const wanted = [...expected].sort();
  return actual.length === wanted.length && actual.every((key, index) => key === wanted[index]);
}

/**
 * Validate a FLIS v2 request and return its snake_case result envelope.
 * This performs only the exact finite-set transform over supplied losses.
 */
export function computeFlisV2(request) {
  if (!isRecord(request)
      || !exactKeys(request, ["spec_version", "operation", "interventions", "coalition_losses"])) {
    v2Fail("INVALID_ARGUMENT", "request fields do not match the FLIS v2 schema");
  }
  if (request.spec_version !== "2.0" || request.operation !== "compute_flis") {
    v2Fail("INVALID_ARGUMENT", "unsupported FLIS spec version or operation");
  }
  if (!Array.isArray(request.interventions)) {
    v2Fail("INVALID_ARGUMENT", "interventions must be an array");
  }
  if (request.interventions.length > MAX_INTERVENTIONS) {
    v2Fail("LIMIT_EXCEEDED", "interventions must contain at most 20 identifiers");
  }

  const interventions = request.interventions.map((item) =>
    validateV2Identifier(item, "intervention identifier"));
  if (new Set(interventions).size !== interventions.length) {
    v2Fail("DUPLICATE_INTERVENTION", "intervention identifiers must be unique");
  }

  if (!Array.isArray(request.coalition_losses)) {
    v2Fail("INVALID_ARGUMENT", "coalition_losses must be an array");
  }
  const known = new Set(interventions);
  const seen = new Set();
  for (let index = 0; index < request.coalition_losses.length; index += 1) {
    const row = request.coalition_losses[index];
    if (!isRecord(row) || !exactKeys(row, ["coalition", "loss"]) || !Array.isArray(row.coalition)) {
      v2Fail("INVALID_ARGUMENT", "coalition row " + index + " has an invalid shape");
    }
    if (typeof row.loss !== "number") {
      v2Fail("INVALID_ARGUMENT", "coalition row " + index + " loss must be a JSON number");
    }
    if (!Number.isFinite(row.loss)) {
      v2Fail("NONFINITE_INPUT", "coalition row " + index + " loss must be finite");
    }
    const members = row.coalition.map((member) =>
      validateV2Identifier(member, "coalition member"));
    if (new Set(members).size !== members.length) {
      v2Fail("DUPLICATE_COALITION", "coalition row " + index + " contains duplicate members");
    }
    for (const member of members) {
      if (!known.has(member)) {
        v2Fail("UNKNOWN_INTERVENTION", "coalition row " + index + " contains an unknown intervention");
      }
    }
    const key = coalitionKey(members);
    if (seen.has(key)) {
      v2Fail("DUPLICATE_COALITION", "coalition loss table contains duplicate set-valued rows");
    }
    seen.add(key);
  }

  const expectedCount = 2 ** interventions.length;
  if (seen.size !== expectedCount) {
    v2Fail(
      "INCOMPLETE_COALITION_TABLE",
      "coalition loss table is incomplete; expected " + expectedCount + ", received " + seen.size,
    );
  }

  let computed;
  try {
    computed = computeFlis(
      interventions,
      request.coalition_losses.map((row) => ({
        coalition: row.coalition,
        loss: row.loss,
      })),
    );
  } catch (error) {
    if (error instanceof RangeError || /non-finite result/i.test(String(error?.message))) {
      v2Fail("NONFINITE_RESULT", "FLIS arithmetic produced a non-finite result");
    }
    if (error instanceof TypeError) {
      v2Fail("INVALID_ARGUMENT", error.message);
    }
    throw error;
  }

  const finite = (value, label) => {
    if (!Number.isFinite(value)) v2Fail("NONFINITE_RESULT", "FLIS result " + label + " is non-finite");
    return Object.is(value, -0) ? 0 : value;
  };
  return {
    spec_version: "2.0",
    operation: "compute_flis",
    result: {
      interventions: [...computed.interventions],
      baseline_loss: finite(computed.baselineLoss, "baseline_loss"),
      improvements: computed.improvements.map((row) => ({
        coalition: [...row.coalition],
        value: finite(row.value, "improvement"),
      })),
      interactions: computed.interactions.map((row) => ({
        coalition: [...row.coalition],
        value: finite(row.value, "interaction"),
      })),
      shapley_values: computed.shapleyValues.map((row) => ({
        intervention: row.intervention,
        value: finite(row.value, "Shapley allocation"),
      })),
    },
  };
}

/** Return the standard FLIS v2 error response object. */
export function flisV2ErrorEnvelope(error) {
  if (!(error instanceof FlisV2Error) || !V2_ERROR_CODES.has(error.code)) {
    throw new TypeError("error must be a supported FlisV2Error");
  }
  return {
    spec_version: "2.0",
    operation: "compute_flis",
    error: { code: error.code, message: error.message },
  };
}

/** Serialize a validated FLIS v2 request response using RFC 8785 JCS. */
export function computeFlisV2Json(request) {
  const text = canonicalize(computeFlisV2(request));
  if (typeof text !== "string") throw new TypeError("JCS canonicalizer returned no string");
  return text;
}

/** Serialize a FLIS v2 error envelope using RFC 8785 JCS. */
export function serializeFlisV2Error(error) {
  const text = canonicalize(flisV2ErrorEnvelope(error));
  if (typeof text !== "string") throw new TypeError("JCS canonicalizer returned no string");
  return text;
}
