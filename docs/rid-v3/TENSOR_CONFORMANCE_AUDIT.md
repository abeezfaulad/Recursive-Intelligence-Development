# RID v3 Native Tensor Engine — Independent Conformance Audit

**Status:** Draft independent audit; not a certification  
**Audit branch:** `rid-v3/tensor-conformance-audit`  
**Base:** `99a06c019c0fcb77c9fcd8762a5298ddf1e9b393630831123cb009969175f8d3`  
**Target:** `research/rid-v3-tensor-shape-operations`  
**Scope:** Read-only review of implementation plus new independent tests. No production file or pre-existing test file is changed.

## Executive result

The implementation has substantial built-in coverage, including read-only strided views, right-aligned broadcasting, first-order VJP/JVP rules, graph cleanup, and same-engine locking. The existing test inventory and contract documents were inspected, and two additional test modules were added using independent list/coordinate definitions, `Fraction` references, and directional finite differences.

**No runtime defect is declared confirmed by this pass.** This is deliberate: the available GitHub integration can inspect and commit repository files, but cannot run the repository's Python test process locally. The new tests therefore remain unexecuted until GitHub Actions reports results. Do not interpret this report as a passing test claim.

## Prioritized findings

### P2 — Public operation docstrings contradict supported broadcasting

- **Location:** `prototypes/rid_v3/ops.py`, `add` and `subtract` definitions (immediately after the shared `_binary` implementation; inspect current branch for exact line numbers).
- **Evidence:** `_binary` computes `_broadcast_shape` and converts mismatched operand shapes to read-only broadcast views before computing the result. The numerical-semantics contract also explicitly says all four binary arithmetic operations support right-aligned broadcasting.
- **Issue:** `add` and `subtract` docstrings still state that operands must have identical shapes. This is false for the implemented public behavior and can lead callers to rely on an unnecessarily narrow contract.
- **Recommendation:** Correct the docstrings and document exact rank-alignment/zero-dimension behavior. No implementation change is included in this audit.

### P2 — Tensor module header describes an obsolete storage contract

- **Location:** `prototypes/rid_v3/tensor.py:1-4`.
- **Evidence:** The module header says the first contract supports only dense, contiguous, owning tensors. The same module now implements `_from_view` descriptors retaining allocations, signed/zero strides, storage offsets, and reachable-span validation; public view operations are also documented.
- **Issue:** The header is materially stale and obscures the actual ownership/view model.
- **Recommendation:** Update the module-level contract to distinguish owning tensors from read-only strided aliases.

### P2 — Independent runtime verification remains outstanding

- **Location:** New files `tests/rid_v3/test_independent_tensor_conformance.py` and `tests/rid_v3/test_independent_autodiff_conformance.py`.
- **Issue:** These tests have been committed to the audit branch but have not been executed in this environment. Their outcomes must be read from exact-head CI before classifying any runtime defect or claiming conformance.
- **Recommendation:** Run the commands below and record the actual CI run URL, Python version, counts, and failures. Do not waive failures by editing existing tests.

## Independent test additions

### `test_independent_tensor_conformance.py`

- Exact-rational dot and reduction references using `fractions.Fraction`.
- Shape/broadcast cases including scalar, singleton, zero-sized and rank-expanded operands.
- Allocation-owner retention after deleting the original tensor descriptor; checks engine persistent-byte accounting before and after final alias collection.
- Signed-stride, zero-stride, nonzero-offset and empty-view reachable-span probes.
- Empty sum and undefined empty-mean behavior.
- Rectangular and zero-inner-dimension matrix multiplication against a separately written triple-loop oracle.
- Repeated gather indices, negative-step slicing, permutation and transpose logical order.
- NaN, infinities and signed-zero behavior.

### `test_independent_autodiff_conformance.py`

- Broadcasted multiplication JVP/VJP adjoint identity with independently computed Euclidean pairings.
- Rectangular matrix multiplication JVP against a central directional difference of a separately written scalar-list matrix product.
- Shared-subgraph fan-in, repeated backward accumulation and graph-release behavior.
- Division JVP against its closed-form directional derivative away from singularities.
- Non-finite derivative propagation.

These are adversarial probes, not exhaustive proofs. They complement rather than replace existing tests.

## Unsupported operations and missing contracts

The following remain explicitly outside the documented prototype contract; they must not be inferred from the presence of nearby operations:

- Higher-order derivatives and differentiating through JVP/VJP results.
- Custom derivative registration and user-defined primitives.
- Sparse tensors/gradients.
- Writable views, in-place mutation, overlapping writable aliases, alias version counters, and mutation safety.
- Arbitrary advanced/boolean indexing and boolean/comparison dtype.
- Batched matrix multiplication, vector promotion in matrix multiplication, convolution, normalization, fused kernels.
- Non-CPU devices and non-float64 tensor dtypes.
- Gradient checkpointing.
- A general public storage-sharing reshape contract; current reshape/shape transforms are copy-based.
- A public promise that the engine's logical payload-byte accounting equals total process RSS or all Python object overhead.

The following API semantics should remain explicit in public docs: operation-by-operation differentiability, domain failures (notably `log`, `sqrt`, and division), behavior at non-finite inputs, empty reductions, graph retention/release, and whether each transform copies or aliases.

## Exact test commands

Run from the repository root with the project's supported test environment:

```bash
python -m pytest -q tests/rid_v3/test_independent_tensor_conformance.py
python -m pytest -q tests/rid_v3/test_independent_autodiff_conformance.py
python -m pytest -q tests/rid_v3
```

**Results at audit authoring time:** NOT RUN. This environment did not expose a repository shell/Python test runner. No pass count or failure count is claimed. The draft PR's GitHub Actions checks are the execution authority; attach the exact run results before converting this audit into a final verification report.

## Change boundary

Only the following new files are added by this audit:

- `tests/rid_v3/test_independent_tensor_conformance.py`
- `tests/rid_v3/test_independent_autodiff_conformance.py`
- `docs/rid-v3/TENSOR_CONFORMANCE_AUDIT.md`

No production implementation file, existing test, `main`, or source branch is modified. No merge is performed.
