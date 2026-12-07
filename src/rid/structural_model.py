"""Model-facing integration for RID relationship feature structures.

The wrapper deliberately accepts a model factory instead of importing an
optional backend at module import time. It can wrap RIDModel/RIDTorchModel
once the optional neural engine is installed, or any estimator implementing
fit/predict and optionally predict_proba/evaluate.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from rid.structure import RIDStructure, StructuralIntervention, Relationship


def structural_feature_dim(
    structure: RIDStructure,
    *,
    include_relationship_interactions: bool = True,
) -> int:
    """Return the exact width produced by RIDStructure.transform()."""
    count = len(structure.relationships)
    pair_count = count * (count - 1) // 2 if include_relationship_interactions else 0
    return len(structure.nodes) + count + pair_count


def propose_relationship_additions(
    structure: RIDStructure,
    *,
    relation_type: str = "related",
    weight: float = 1.0,
    max_candidates: int = 256,
) -> tuple[StructuralIntervention, ...]:
    """Enumerate deterministic directed additions between currently unlinked nodes.

    This is a bounded candidate *generator*, not a semantic discovery oracle:
    it does not infer that a relationship is true. Candidate validity and
    usefulness must be established by caller-supplied discovery and validation
    evaluators before an edit is committed.
    """
    if not isinstance(structure, RIDStructure):
        raise TypeError("structure must be a RIDStructure")
    if not isinstance(relation_type, str) or not relation_type.strip():
        raise ValueError("relation_type must be a non-empty string")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 0:
        raise ValueError("max_candidates must be a non-negative integer")

    if max_candidates == 0:
        return ()
    existing = {item.key for item in structure.relationships}
    proposals = []
    for source in structure.nodes:
        for target in structure.nodes:
            if source == target or (source, target, relation_type) in existing:
                continue
            relationship = Relationship(source, target, relation_type, weight)
            proposals.append(StructuralIntervention(
                intervention_id=f"add:{source!r}->{target!r}:{relation_type!r}",
                operation="add",
                relationship=relationship,
            ))
            if len(proposals) > max_candidates:
                raise ValueError(
                    f"candidate pool exceeds max_candidates={max_candidates}; "
                    "increase the explicit proposal budget or narrow the node set"
                )
    return tuple(proposals)


class RIDStructuralModel:
    """Apply RID's structural feature map before fitting a neural estimator.

    Parameters
    ----------
    structure:
        Immutable graph defining the raw feature-node order and relationships.
    output_dim:
        Number of output units expected by the wrapped model.
    model_factory:
        Callable accepting input_dim, output_dim, hidden_dims, task, and seed.
        Pass `rid.nn.RIDModel` for the NumPy backend or another compatible
        estimator factory. If omitted, the optional `rid.nn.create_model`
        factory is imported lazily and selected by `backend`.
    include_relationship_interactions:
        Include pairwise products between relationship features.
    max_interaction_features:
        Hard guard for the quadratic relationship-interaction expansion.

    The wrapper does not automatically mutate a fitted model when the graph
    changes: a different graph can change feature width and feature meaning.
    Construct a new wrapper and retrain/revalidate after structural changes.
    """

    def __init__(
        self,
        structure: RIDStructure,
        output_dim: int,
        hidden_dims: Sequence[int] = (64, 32),
        *,
        task: str = "classification",
        seed: int = 0,
        model_factory: Callable[..., Any] | None = None,
        backend: str = "numpy",
        include_relationship_interactions: bool = True,
        max_interaction_features: int = 10_000,
    ) -> None:
        if not isinstance(structure, RIDStructure):
            raise TypeError("structure must be a RIDStructure")
        if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim < 1:
            raise ValueError("output_dim must be a positive integer")
        if not isinstance(include_relationship_interactions, bool):
            raise TypeError("include_relationship_interactions must be a bool")
        if isinstance(max_interaction_features, bool) or not isinstance(max_interaction_features, int) or max_interaction_features < 0:
            raise ValueError("max_interaction_features must be a non-negative integer")
        if not callable(model_factory) and model_factory is not None:
            raise TypeError("model_factory must be callable")

        self.structure = structure
        self.output_dim = output_dim
        self.hidden_dims = tuple(hidden_dims)
        self.task = task
        self.seed = int(seed)
        self.include_relationship_interactions = include_relationship_interactions
        self.max_interaction_features = max_interaction_features
        interaction_count = (
            len(structure.relationships) * (len(structure.relationships) - 1) // 2
            if include_relationship_interactions else 0
        )
        if interaction_count > max_interaction_features:
            raise ValueError(
                f"relationship interaction count {interaction_count} exceeds "
                f"max_interaction_features={max_interaction_features}"
            )
        self.input_dim = structural_feature_dim(
            structure,
            include_relationship_interactions=include_relationship_interactions,
        )

        if model_factory is None:
            try:
                from rid.nn import create_model
            except ImportError as exc:
                raise ImportError(
                    "The optional RID neural engine is required when model_factory "
                    "is omitted. Install the neural extra and retry, or pass a "
                    "compatible model_factory explicitly."
                ) from exc
            self.model = create_model(
                backend=backend,
                input_dim=self.input_dim,
                output_dim=output_dim,
                hidden_dims=self.hidden_dims,
                task=task,
                seed=self.seed,
            )
        else:
            self.model = model_factory(
                input_dim=self.input_dim,
                output_dim=output_dim,
                hidden_dims=self.hidden_dims,
                task=task,
                seed=self.seed,
            )

    def transform(self, rows: Iterable[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
        """Convert raw node features to raw + relation + relation-interaction features."""
        return self.structure.transform(
            rows,
            include_relationship_interactions=self.include_relationship_interactions,
            max_interaction_features=self.max_interaction_features,
        )

    def fit(self, X: Iterable[Sequence[float]], y: Any, **fit_options: Any):
        """Fit the wrapped estimator on RID structural features."""
        return self.model.fit(self.transform(X), y, **fit_options)

    def predict(self, X: Iterable[Sequence[float]]):
        """Predict using RID structural features."""
        return self.model.predict(self.transform(X))

    def predict_proba(self, X: Iterable[Sequence[float]]):
        """Return probabilities when supported by the wrapped estimator."""
        method = getattr(self.model, "predict_proba", None)
        if not callable(method):
            raise AttributeError("wrapped model does not implement predict_proba")
        return method(self.transform(X))

    def evaluate(self, X: Iterable[Sequence[float]], y: Any):
        """Evaluate using RID structural features."""
        method = getattr(self.model, "evaluate", None)
        if not callable(method):
            raise AttributeError("wrapped model does not implement evaluate")
        return method(self.transform(X), y)

    def export_state(self):
        """Delegate portable model-state export when the backend supports it."""
        method = getattr(self.model, "export_state", None)
        if not callable(method):
            raise AttributeError("wrapped model does not implement export_state")
        return method()

    def load_state(self, state) -> None:
        """Delegate model-state loading after the backend checks architecture."""
        method = getattr(self.model, "load_state", None)
        if not callable(method):
            raise AttributeError("wrapped model does not implement load_state")
        method(state)


__all__ = [
    "RIDStructuralModel",
    "propose_relationship_additions",
    "structural_feature_dim",
]
