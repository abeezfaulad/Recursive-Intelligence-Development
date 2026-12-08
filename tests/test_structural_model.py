"""Tests for model-facing RID structural feature integration."""
import builtins

import pytest

from rid.structure import RIDStructure, Relationship
from rid.structural_model import (
    RIDStructuralModel,
    propose_relationship_additions,
    structural_feature_dim,
)


class RecordingEstimator:
    def __init__(self, *, input_dim, output_dim, hidden_dims, task, seed):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = tuple(hidden_dims)
        self.task = task
        self.seed = seed
        self.fit_X = None
        self.fit_y = None

    def fit(self, X, y, **options):
        self.fit_X = tuple(tuple(row) for row in X)
        self.fit_y = tuple(y)
        self.fit_options = options
        return [{"loss": 0.0}]

    def predict(self, X):
        return [0 for _ in X]

    def predict_proba(self, X):
        return [[0.25, 0.75] for _ in X]

    def evaluate(self, X, y):
        return {"loss": 0.0}

    def export_state(self):
        return "portable-state"

    def load_state(self, state):
        self.loaded_state = state


def _structure():
    return RIDStructure(
        ("a", "b", "c"),
        (
            Relationship("a", "b", "cause"),
            Relationship("b", "c", "supports", 0.5),
        ),
    )


def test_structural_feature_dimension_matches_transform():
    graph = _structure()
    assert structural_feature_dim(graph) == 3 + 2 + 1
    assert structural_feature_dim(
        graph, include_relationship_interactions=False
    ) == 3 + 2
    assert len(graph.transform(((1.0, 2.0, 3.0),))[0]) == structural_feature_dim(graph)


def test_wrapper_builds_estimator_with_augmented_input_dimension_and_fits():
    graph = _structure()
    model = RIDStructuralModel(
        graph, output_dim=2, hidden_dims=(8,), model_factory=RecordingEstimator, seed=7
    )
    assert model.input_dim == 6
    assert model.model.input_dim == 6

    history = model.fit(
        ((1.0, 2.0, 3.0), (2.0, 1.0, -1.0)),
        (0, 1),
        epochs=3,
    )

    assert history == [{"loss": 0.0}]
    assert model.model.fit_X == graph.transform(
        ((1.0, 2.0, 3.0), (2.0, 1.0, -1.0))
    )
    assert model.model.fit_y == (0, 1)
    assert model.model.fit_options == {"epochs": 3}


def test_wrapper_delegates_prediction_evaluation_and_state():
    model = RIDStructuralModel(
        _structure(), 2, model_factory=RecordingEstimator
    )
    X = ((0.1, 0.2, 0.3), (0.4, 0.5, 0.6))
    assert model.predict(X) == [0, 0]
    assert model.predict_proba(X) == [[0.25, 0.75], [0.25, 0.75]]
    assert model.evaluate(X, (0, 1)) == {"loss": 0.0}
    assert model.export_state() == "portable-state"
    model.load_state("replacement-state")
    assert model.model.loaded_state == "replacement-state"


def test_wrapper_without_neural_extra_fails_lazily_with_guidance(monkeypatch):
    # The wrapper's module import itself must not load optional NN dependencies.
    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "rid.nn":
            raise ImportError("optional neural module missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(ImportError, match="optional RID neural engine"):
        RIDStructuralModel(_structure(), 2)


def test_relationship_proposals_are_directed_deterministic_and_exclude_existing():
    graph = _structure()
    proposals = propose_relationship_additions(graph, relation_type="cause")
    assert len(proposals) == 5
    keys = [item.relationship.key for item in proposals]
    assert ("a", "b", "cause") not in keys
    assert ("b", "a", "cause") in keys
    assert keys == [
        item.relationship.key
        for item in propose_relationship_additions(graph, relation_type="cause")
    ]
    assert len({item.intervention_id for item in proposals}) == len(proposals)
    assert all(item.operation == "add" for item in proposals)


def test_relationship_proposal_budget_fails_closed():
    with pytest.raises(ValueError, match="exceeds max_candidates"):
        propose_relationship_additions(_structure(), max_candidates=2)
    assert propose_relationship_additions(_structure(), max_candidates=0) == ()


def test_interaction_feature_limit_is_checked_before_model_creation():
    graph = RIDStructure(
        ("a", "b", "c", "d"),
        (
            Relationship("a", "b"),
            Relationship("b", "c"),
            Relationship("c", "d"),
        ),
    )
    with pytest.raises(ValueError, match="max_interaction_features"):
        RIDStructuralModel(
            graph, 2, model_factory=RecordingEstimator, max_interaction_features=2
        )


def test_structural_wrapper_with_concrete_rid_numpy_backend_when_available():
    nn = pytest.importorskip("rid.nn")
    np = pytest.importorskip("numpy")
    graph = RIDStructure(
        ("left", "right"),
        (Relationship("left", "right", "interaction"),),
    )
    rng = np.random.default_rng(23)
    X = rng.normal(size=(48, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(np.int64)
    model = RIDStructuralModel(
        graph,
        output_dim=2,
        hidden_dims=(8,),
        model_factory=nn.RIDModel,
        seed=5,
    )
    model.fit(X, y, epochs=5, batch_size=12, learning_rate=0.03)
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (48, 2)
    assert np.isfinite(probabilities).all()


def test_structural_wrapper_default_factory_uses_rid_backend_registry_when_available():
    nn = pytest.importorskip("rid.nn")
    np = pytest.importorskip("numpy")
    graph = _structure()
    model = RIDStructuralModel(
        graph, output_dim=2, hidden_dims=(8,), backend="numpy", seed=19
    )
    assert isinstance(model.model, nn.RIDModel)
    X = np.asarray(
        ((0.2, 0.5, -0.1), (0.7, -0.3, 0.4), (-0.6, 0.8, 0.2), (0.1, -0.9, 0.3)),
        dtype=np.float64,
    )
    y = np.asarray((0, 1, 1, 0), dtype=np.int64)
    model.fit(X, y, epochs=2, batch_size=2, learning_rate=0.02)
    assert model.predict_proba(X).shape == (4, 2)
