# GOOD-PCBA structural intervention adapter

> **Archived status (2026-12-10):** this describes a historical GOOD-PCBA graph adapter. The adapter module is absent from current `main`; the document is retained as a design/evidence record only, not a supported runtime API.

This adapter translates a PyTorch Geometric molecular `Data` object into RID's
canonical directed graph representation, applies a validated immutable
intervention, and materializes a new `Data` clone.

- Each directed edge is represented separately. Undirected molecular bonds
  therefore require paired forward/reverse operations.
- Existing `edge_attr` rows are encoded into the relationship type and
  reconstructed with the original dtype/device/width.
- Node features, labels, and other cloned graph metadata are preserved.
- The source `Data` object is not mutated; edge order is canonicalized.
- Operations that change bond attributes must supply an encoded attribute row
  with the same width as the source graph.

RID Candidate objects can carry a strict JSON operation payload; the adapter
validates and decodes that payload before executing it. This provides a
candidate-to-graph-edit bridge for caller-supplied discovery/validation/query
callbacks.

This is structural editing only. It does not train a GNN, generate or choose
candidate interventions, construct valid chemistry, or measure future-task
performance.
Chemical validity constraints and a controlled same-initialization adaptation
loop are required before using it in an experiment.
