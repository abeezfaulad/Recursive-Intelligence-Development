import numpy as np
import pytest

from rid.benchmarks.gnn_fewshot import (
    graph_feature_perturbation_bound,
    multilayer_graph_feature_perturbation_bound,
)


@pytest.mark.parametrize("seed", range(100))
def test_multilayer_relu_graph_perturbation_bound(seed):
    rng = np.random.default_rng(seed + 1907)
    nodes = int(rng.integers(4, 15))
    widths = [int(rng.integers(2, 8)) for _ in range(4)]
    ac = rng.normal(size=(nodes, nodes)) / np.sqrt(nodes)
    ad = ac + 0.05 * rng.normal(size=(nodes, nodes)) / np.sqrt(nodes)
    x = rng.normal(size=(nodes, widths[0]))
    weights = [
        rng.normal(size=(widths[index], widths[index + 1]))
        for index in range(len(widths) - 1)
    ]
    result = multilayer_graph_feature_perturbation_bound(ac, ad, x, weights)
    assert result["layers"] == 3
    assert result["bound_holds"]
    assert (
        result["feature_operator_distance"]
        <= result["feature_perturbation_upper_bound"] + 1e-10
    )


def test_one_layer_multilayer_bound_matches_existing_linear_bound():
    rng = np.random.default_rng(191)
    ac = rng.normal(size=(9, 9))
    ad = rng.normal(size=(9, 9))
    x = rng.normal(size=(9, 4))
    weight = rng.normal(size=(4, 3))
    one = graph_feature_perturbation_bound(ac, ad, x, weight)
    multi = multilayer_graph_feature_perturbation_bound(ac, ad, x, [weight])
    assert multi["bound_holds"]
    expected = (
        np.linalg.norm(ac - ad, 2)
        * np.linalg.norm(x, "fro")
        * np.linalg.norm(weight, 2)
    )
    assert multi["feature_perturbation_upper_bound"] == pytest.approx(expected)
    # The nonlinear Frobenius certificate is at least as large as the
    # fixed-linear spectral-norm certificate from the one-layer corollary.
    assert multi["feature_perturbation_upper_bound"] >= one["feature_perturbation_upper_bound"]
    assert multi["feature_operator_distance"] <= multi["feature_perturbation_upper_bound"] + 1e-10


def test_identical_operators_have_zero_multilayer_perturbation():
    rng = np.random.default_rng(22)
    a = rng.normal(size=(7, 7))
    x = rng.normal(size=(7, 3))
    weights = [rng.normal(size=(3, 5)), rng.normal(size=(5, 2))]
    result = multilayer_graph_feature_perturbation_bound(a, a, x, weights)
    assert result["operator_distance"] == 0.0
    assert result["feature_operator_distance"] == 0.0
    assert result["feature_perturbation_upper_bound"] == 0.0
    assert result["bound_holds"]


@pytest.mark.parametrize("bad_weights", [
    [],
    [np.ones((3, 0))],
    [np.ones((2, 4))],
    [np.ones((3, 4)), np.ones((2, 2))],
    [np.ones((3, 4)), np.ones((4, 2, 1))],
])
def test_multilayer_bound_rejects_invalid_layer_weights(bad_weights):
    with pytest.raises(ValueError, match="layer_weights|layer weight"):
        multilayer_graph_feature_perturbation_bound(
            np.eye(5), np.eye(5), np.ones((5, 3)), bad_weights
        )


def test_multilayer_bound_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        multilayer_graph_feature_perturbation_bound(
            np.eye(3), np.eye(3), np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 0.0]]),
            [np.ones((2, 2))],
        )
