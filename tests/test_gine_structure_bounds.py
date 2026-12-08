import numpy as np
import pytest

from rid.benchmarks.gnn_lab.structure_bounds import (
    rid_aligned_structure_perturbation_bound,
    rid_layernorm_pooled_bound,
    rid_relationship_feature_lipschitz_bound,
)


def test_layernorm_relu_pooling_bound_is_finite_and_conservative():
    gamma = np.array([1.0, 0.5, 2.0, 1.5])
    beta = np.array([0.1, -0.2, 0.0, 0.4])
    bound = rid_layernorm_pooled_bound(gamma, beta)
    assert bound == pytest.approx(max(np.abs(beta) + np.sqrt(3) * np.abs(gamma)))
    assert bound > 0


def test_relationship_and_interaction_feature_lipschitz_bounds():
    result = rid_relationship_feature_lipschitz_bound(
        1.25, [0.5, -0.25, 1.0], include_interactions=True
    )
    assert result["relationship_count"] == 3
    assert result["interaction_count"] == 3
    assert result["relationship_feature_lipschitz"] == pytest.approx(
        2 * 1.25 * np.linalg.norm([0.5, -0.25, 1.0])
    )
    assert result["interaction_feature_lipschitz"] > 0
    assert result["full_feature_map_lipschitz"] >= 1


def test_disabling_interactions_removes_interaction_term():
    result = rid_relationship_feature_lipschitz_bound(
        2.0, [1.0, 2.0], include_interactions=False
    )
    assert result["interaction_count"] == 0
    assert result["interaction_feature_lipschitz"] == 0.0


def test_aligned_structure_perturbation_bounds_logits_and_bce():
    b = 1.5
    ca = np.array([0.2, 0.5])
    cb = np.array([0.1, 0.4])
    # hidden_channels=4, 2 relationship features, 1 pairwise interaction
    head = np.arange(3 * 7, dtype=float).reshape(3, 7) / 10
    result = rid_aligned_structure_perturbation_bound(b, ca, cb, head)
    assert result["aligned_structure_distance"] == pytest.approx(np.sqrt(0.02))
    assert result["logit_difference_bound"] >= 0
    assert result["per_example_masked_bce_difference_bound"] == result["logit_difference_bound"]


def test_rejects_misaligned_relationship_vectors():
    with pytest.raises(ValueError, match="identical aligned shapes"):
        rid_aligned_structure_perturbation_bound(1.0, [1.0], [1.0, 2.0], np.ones((1, 3)))


def test_interaction_free_head_uses_only_base_and_relationship_features():
    result = rid_aligned_structure_perturbation_bound(
        1.0, [0.5, 0.25], [0.4, 0.2], np.ones((2, 6)),
        include_interactions=False,
    )
    assert result["interaction_feature_difference_bound"] == 0.0
    assert result["base_feature_count"] == 4
    assert not result["includes_interactions"]


def test_feature_map_bound_dominates_sampled_finite_differences():
    rng = np.random.default_rng(7)
    pooled_bound = 1.4
    sources = np.array([0, 1, 2, 3])
    targets = np.array([1, 1, 4, 0])  # includes a self-relationship
    coefficients = rng.normal(size=4)
    result = rid_relationship_feature_lipschitz_bound(
        pooled_bound, coefficients, include_interactions=True
    )

    def feature_map(x):
        relationships = coefficients * x[sources] * x[targets]
        interactions = np.array([
            relationships[i] * relationships[j]
            for i in range(4) for j in range(i + 1, 4)
        ])
        return np.concatenate((x, relationships, interactions))

    for _ in range(200):
        x = rng.uniform(0.0, pooled_bound, size=5)
        y = rng.uniform(0.0, pooled_bound, size=5)
        ratio = np.linalg.norm(feature_map(x) - feature_map(y)) / np.linalg.norm(x - y)
        assert ratio <= result["full_feature_map_lipschitz"] + 1e-10


def test_model_adapter_extracts_bounds_from_goodpcba_gine_attributes():
    from types import SimpleNamespace
    from rid.benchmarks.gnn_lab.structure_bounds import goodpcba_gine_relationship_diagnostics

    model = SimpleNamespace(
        norm2=SimpleNamespace(
            weight=np.array([1.0, 0.5, 1.2, 0.8]),
            bias=np.array([0.0, 0.1, -0.1, 0.2]),
        ),
        rid_relationship_weights=np.array([0.5, -0.25]),
        rid_relationship_gates=np.array([1.0, 0.5]),
        include_relationship_interactions=True,
        head=SimpleNamespace(weight=np.ones((3, 7))),
    )
    result = goodpcba_gine_relationship_diagnostics(model)
    assert result["pooled_state_bound"] > 0
    assert result["feature_map"]["relationship_count"] == 2
    assert result["feature_map"]["interaction_count"] == 1
    assert result["pooled_state_to_logit_lipschitz_bound"] > 0
