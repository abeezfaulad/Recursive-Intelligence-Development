import numpy as np
import pytest

from rid.benchmarks.gnn_fewshot import graph_feature_perturbation_bound


@pytest.mark.parametrize("seed", range(50))
def test_random_one_layer_graph_feature_perturbation_bound(seed):
    rng = np.random.default_rng(seed + 601)
    nodes = int(rng.integers(4, 20))
    features = int(rng.integers(2, 8))
    hidden = int(rng.integers(2, 7))
    ac = rng.normal(size=(nodes, nodes))
    ad = ac + 0.1 * rng.normal(size=(nodes, nodes))
    x = rng.normal(size=(nodes, features))
    w = rng.normal(size=(features, hidden))

    result = graph_feature_perturbation_bound(ac, ad, x, w)
    assert result["bound_holds"]
    assert (
        result["feature_operator_distance"]
        <= result["feature_perturbation_upper_bound"] + 1e-10
    )


def test_support_row_selection_cannot_increase_the_operator_bound():
    rng = np.random.default_rng(44)
    ac = rng.normal(size=(12, 12))
    ad = rng.normal(size=(12, 12))
    x = rng.normal(size=(12, 5))
    full = graph_feature_perturbation_bound(ac, ad, x)
    support = np.array([0, 2, 5, 8, 11])
    zc = (ac @ x)[support]
    zd = (ad @ x)[support]
    assert np.linalg.norm(zc - zd, 2) <= full["feature_perturbation_upper_bound"] + 1e-10


def test_graph_feature_perturbation_rejects_invalid_shapes_and_nonfinite_data():
    with pytest.raises(ValueError, match="identical 2D shapes"):
        graph_feature_perturbation_bound(
            np.ones((3, 3)), np.ones((4, 4)), np.ones((3, 2))
        )
    with pytest.raises(ValueError, match="finite"):
        graph_feature_perturbation_bound(
            np.eye(3), np.eye(3), np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 0.0]])
        )
    with pytest.raises(ValueError, match="weights must be"):
        graph_feature_perturbation_bound(
            np.eye(3), np.eye(3), np.ones((3, 2)), np.ones((3, 2))
        )
