"""Minimal example: measure interactions between two interventions."""

from rid.core import compute_flis

# Loss values must come from the same evaluation protocol.
losses = {
    frozenset(): 10.0,
    frozenset({"add_relation"}): 8.0,
    frozenset({"refine_embedding"}): 8.0,
    frozenset({"add_relation", "refine_embedding"}): 5.0,
}

result = compute_flis(
    losses,
    interventions=["add_relation", "refine_embedding"],
)

print("Baseline loss:", result.baseline_loss)
print("Joint improvement:", result.improvements[frozenset(losses.keys().__iter__().__next__())]
      if False else result.improvements[frozenset({"add_relation", "refine_embedding"})])
print("Pairwise interaction:",
      result.interactions[frozenset({"add_relation", "refine_embedding"})])
