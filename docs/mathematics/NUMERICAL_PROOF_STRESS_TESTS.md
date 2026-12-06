# RID deterministic proof stress tests

**Status:** seeded numerical regression checks; not an independent proof.

The test module `tests/test_mathematical_stress.py` adds three families of
finite generated checks:

1. Random symmetric cubic loss functions in dimensions 2–4. Their third
   derivative tensor is constant; its Frobenius norm is used as a valid upper
   bound on the Euclidean trilinear operator norm. Exact Boolean-corner FLIS
   coefficients are compared with the second-order estimates and the stated
   Taylor remainder bounds.
2. Random paired ridge problems with common initialization. The observed
   gradient-descent parameter distance is checked against both the finite-step
   perturbation bound and the contractive refinement. The radius parameter is
   set to the maximum norm of the generated iterates, so the bounded-iterate
   premise is satisfied for each test instance.
3. Random finite query matrices and ridge-readout vectors. The observed
   absolute query-MSE gap is checked against the deterministic finite-query
   inequality.

The tests use fixed seeds for reproducibility and run as part of the standard
Python test suite.

## Interpretation limits

Passing these tests only establishes that the implementation and equations
agree on the generated finite cases. It does not prove the theorems, certify a
third-derivative bound for a real model, establish the bounded-iterate premise
for arbitrary training, or imply population/future-task generalization.
The analytic proof review remains the primary mathematical argument; an
independent mathematician's review is still pending.
