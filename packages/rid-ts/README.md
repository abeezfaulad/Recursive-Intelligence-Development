# @rid-ai/core

An early TypeScript implementation of RID's deterministic finite-set FLIS kernel.

```js
import { computeFlis } from "@rid-ai/core";

const result = computeFlis(["a", "b"], [
  { coalition: [], loss: 10 },
  { coalition: ["a"], loss: 8 },
  { coalition: ["b"], loss: 7 },
  { coalition: ["a", "b"], loss: 4 },
]);

console.log(result.interactions);
console.log(result.shapleyValues);
```

The complete coalition table, including the empty set, is required. The exact
algorithm uses O(n * 2^n) arithmetic after the coalition measurements are
provided and rejects more than 20 interventions by default. This package does
not train models, sample outcomes, estimate uncertainty, or certify transfer.
It is an initial language port and is not yet declared cross-language conformant.
Run `npm test` with Node.js 20 or newer.
