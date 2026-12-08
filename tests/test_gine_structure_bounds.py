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
