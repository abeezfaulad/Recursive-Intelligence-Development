# Architecture

RID is organized around a controlled research loop:

1. Propose a candidate structural intervention.
2. Evaluate it on held-out future tasks.
3. Estimate uncertainty, computational cost, and old-task retention risk.
4. Apply only changes that pass independent validation and governance gates.
5. Record provenance and retain a rollback path.

The five module directories under `src/rid/` are scaffolds, not complete autonomous systems.
