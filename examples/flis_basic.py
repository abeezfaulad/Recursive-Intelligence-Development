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

joint = frozenset({"add_relation", "refine_embedding"})
print("Baseline loss:", result.baseline_loss)
print("Joint improvement:", result.improvements[joint])
print("Pairwise interaction:", result.interactions[joint])
