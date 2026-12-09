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
