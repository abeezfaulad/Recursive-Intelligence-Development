# RID structural model wrapper

The structural bridge now has a direct, backend-neutral model-facing adapter:
`rid.structural_model.RIDStructuralModel`.

## Feature map

For a raw row (x\in\mathbb{R}^{|V|}) and each typed directed relationship
(e=(u,v,r,w)), the current encoder appends

[
z_e(x)=w x_u x_v.
]

It can also append pairwise relationship interactions

[
z_{e,f}(x)=z_e(x)z_f(x).
]

The resulting input width is

[
d_{RID}=|V|+|E|+\mathbf{1}_{pair}\binom{|E|}{2}.
]

This is an explicit feature map, not a graph neural network or a learned
message-passing operator. Relationship direction and type remain present in
the structure metadata and proposal IDs; the scalar product itself is
symmetric in its two endpoint values. Use a directional encoder if the task
requires directional numerical semantics.

## Using the wrapper

The wrapper accepts a model factory and sends transformed features to it:

```python
from rid.nn import RIDModel
from rid.structure import RIDStructure, Relationship
from rid.structural_model import RIDStructuralModel

graph = RIDStructure(
    nodes=("temperature", "pressure", "flow"),
    relationships=(
        Relationship("temperature", "pressure", "coupled", 0.8),
        Relationship("pressure", "flow", "drives", 1.2),
    ),
)
model = RIDStructuralModel(
    graph,
    output_dim=2,
    hidden_dims=(32, 16),
    model_factory=RIDModel,
    seed=7,
)
model.fit(X_support, y_support, epochs=100, batch_size=16)
probabilities = model.predict_proba(X_query)
```

When the optional neural engine is installed, omit `model_factory` and select
the backend with `backend="numpy"` or `backend="torch"`. The wrapper imports
the neural factory lazily, so importing core RID does not require NumPy or
PyTorch.

## Candidate proposals

`propose_relationship_additions` enumerates missing directed node pairs in a
stable order. It is intentionally an exhaustive proposal generator, not an
automatic semantic knowledge-discovery system. It does not infer whether an
edge is true. Use the resulting interventions with discovery and independent
validation callbacks, and commit only through the validated RID bridge.

The default proposal budget is 256. The generator fails closed if the
candidate pool exceeds the caller's explicit budget.

## Structural changes and model state

The number of structural features depends on the graph. Changing the graph can
change both feature width and feature meaning. The wrapper therefore binds one
immutable structure to one estimator. After a structural change, construct a
new wrapper and retrain or explicitly validate a state-transfer mapping. Do
not silently reuse a model trained against a different feature schema.

## Limits

- Pairwise relationship interactions grow as (O(|E|^2)); a configurable
  feature-count cap is enforced before model construction.
- The current endpoint-product feature is symmetric and does not encode
  direction in its numeric value.
- Proposal enumeration is not semantic discovery.
- This wrapper does not itself train a model, discover useful relationships,
  or prove transfer to future tasks.
- The adapter is compatible with the RID MLP API, but the optional neural
  engine remains an experimental baseline rather than a replacement for
  PyTorch or TensorFlow.
