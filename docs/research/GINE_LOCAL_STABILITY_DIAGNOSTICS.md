# GINE-local stability diagnostics: scope and validation

## Why this milestone exists

The few-shot transfer theorem is conditional. In particular, its contraction
factor and graph-distance-to-gradient-perturbation constant cannot be inferred
from graph similarity alone. RID's optional GOOD-PCBA GINE model contains
message-passing layers, LayerNorm, ReLU, dropout, a graph pooling operation,
and a learned head. The full adaptation map is therefore nonlinear and
parameter-dependent; no global contraction claim is made here.

## What was added

`rid.benchmarks.gnn_lab.stability.quadratic_adaptation_diagnostics` evaluates
an exact local quadratic surrogate with two support objectives sharing a
symmetric Hessian:

```
L_c(theta) = 1/2 theta.T H theta - b_c.T theta
L_d(theta) = 1/2 theta.T H theta - b_d.T theta
```

For this supplied model, the gradient-step map has exact operator norm

```
q = ||I - eta H||_2 = max_i |1 - eta * lambda_i(H)|
```

and the gradient discrepancy is exactly `||b_c-b_d||_2`. The helper simulates
both trajectories, computes the theorem's finite-step recurrence bound, and
reports whether the bound holds. It also reports the observed local ratio
`||b_c-b_d|| / d_G` when that ratio is defined.

## Validation and interpretation

The tests cover:
- a strongly-convex quadratic with a contractive step;
- a noncontractive step, which must be reported as noncontractive rather than
  silently treated as satisfying the theorem;
- zero structural distance with nonzero gradient discrepancy, which makes the
  proposed finite `K_g` ratio impossible;
- rejection of nonsymmetric Hessian inputs.

This is a controlled mathematical diagnostic, not an extractor for the Hessian
of the actual GINE network. A measured `q<1` at one quadratic point does not
establish uniform contraction over a neural model's adaptation region. Likewise,
a local `K_g` ratio is not a uniform bound over all parameters/tasks/graphs.

## What is still required for a GINE theorem instantiation

1. Freeze the architecture, optimizer, dropout mode, support objective, and
   adaptation protocol. For deterministic local diagnostics, disable dropout
   and fix all stochastic layers/seeds.
2. Define the parameter alignment (same architecture and parameter ordering).
3. Compute or rigorously bound the support-loss Hessian/operator norm over a
   stated invariant region. A single-point dense Hessian is only a local
   diagnostic; full Hessians are expensive and do not scale to large networks.
4. Bound the difference between the two structures' support gradients uniformly
   over that same region, not just at the initialization.
5. Bound query-risk sensitivity and the direct structural query-risk term.
6. Validate the bounds on discovery/validation tasks, and reserve query/test
   tasks for final evaluation. Do not tune constants on the confirmatory query set.

## Claim boundary

No claim is made that the current GOOD-PCBA GINE satisfies the theorem's
contraction, perturbation, or query-risk assumptions. No performance
superiority claim is made. The next implementation milestone is a reproducible
GINE-specific local Jacobian/Hessian diagnostic with explicit stochasticity
controls, followed by a separate uniform-bound argument if one is possible.
