# FLIS derivative and certificate construction cost audit

## Purpose

A smaller deterministic remainder bound is not free. A useful comparison must
report the work required to obtain baseline derivatives, a global third
derivative bound, and any tighter domain-labelled face certificates, separately
from the time spent evaluating the approximation and exact reference.

Run the constructed-objective audit with:

~~~bash
python -m rid.benchmarks.flis_certificate_cost --max-interventions 8 --output-dir benchmark-results/flis-certificate-cost
~~~

The script writes CSV and JSON outputs. Timings are machine-dependent; the
operation counts are more portable but still describe this benchmark's
construction, not arbitrary models.

## Synthetic objective and valid certificates

The audit uses a smooth polynomial

\[
L(x)=b+g^\top x+\frac12x^\top Hx+
\sum_{i<j<k}c_{ijk}x_ix_jx_k.
\]

Its Boolean corners define the exact finite coalition-loss table, so the
continuous extension matches every coalition. The gradient and Hessian at
zero are analytic. The only nonzero third partials are the six ordered
permutations of each distinct coordinate triple, with value \(c_{ijk}\).
Consequently,

\[
\|D^3L\|_F=
\sqrt{6\sum_{i<j<k}c_{ijk}^2}
\]

is a valid upper bound on the trilinear Euclidean operator norm. For an
individual triple, the mixed partial is constant over every face, so
\(|c_{ijk}|\) is an exact face supremum for the constructed objective.

For every target face of order at least four, the benchmark creates a typed
FullFaceThirdDerivativeCertificate using the smallest available distinct
third-partial coefficient on that complete face. This demonstrates the
mechanics of the certificate API; the caller-asserted verification state is
metadata and not an independent proof review.

## Separated cost fields

The benchmark measures these categories independently:

- Baseline gradient/Hessian construction.
- Global \(M_3\) Frobenius-certificate construction.
- Complete target-face certificate construction, including the number of
  candidate third partials inspected and the number of records created.
- Global-only P2 approximation processing.
- P2 processing with coordinatewise and typed full-face certificates.
- Exact low-order coalition evaluation through order three.
- Full exact \(2^d\)-corner evaluation.

It also reports the low-order/full coalition-call ratio, the average and
maximum selected deterministic bounds with and without local certificates,
and a bound summary by interaction order. It checks every exact interaction
against both reported deterministic bounds.

These are deliberately separate from a single “speedup” number. A local
certificate may materially tighten the output interval while certificate
construction takes longer. The audit gives the reader the timing and
construction counts needed to judge that tradeoff for this synthetic case.

## Limitations

This is not a learned-model benchmark. The polynomial has analytic derivatives
and known face suprema. The cost of obtaining a neural-network or GNN
certificate may be much higher and may require interval propagation,
activation-region partitioning, adaptive subdivision, or other proof work not
implemented here. The benchmark does not establish that a useful \(M_3\)
exists for a target model, that a certificate is worth its construction cost,
or that a tighter bound improves transfer or intervention selection.

For an actual model, the study must separately account for data/model forward
and backward passes, derivative extraction, range propagation, interval or
region subdivision, certificate verification, and coalition evaluation. It
must also identify the exact extension and the data/protocol used for the
finite table. Sampled derivatives and sampled maxima are diagnostics, not
uniform certificates.
