from types import SimpleNamespace

import numpy as np
import pytest

from rid.benchmarks.s1_goodpcba_fewshot import (
    _rid_latent_structure,
    _support_sets,
    _task_risk,
)


class FakeTrainDataset:
    def __init__(self, labels, groups):
        self.data = SimpleNamespace(
            y=np.asarray(labels, dtype=float),
            domain_id=np.asarray(groups, dtype=np.int64),
        )
        self._items = [
            SimpleNamespace(
                y=np.asarray([row], dtype=float),
                domain_id=np.asarray([group], dtype=np.int64),
            )
            for row, group in zip(labels, groups)
        ]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        return self._items[index]


def test_rid_latent_structure_is_fixed_sparse_and_valid():
    structure = _rid_latent_structure(64)
    assert len(structure.nodes) == 64
    assert len(structure.relationships) == 8
    assert len({item.key for item in structure.relationships}) == 8
    assert all(item.relation_type == "latent_pair" for item in structure.relationships)
    assert all(item.weight == 1.0 for item in structure.relationships)


def test_five_shot_support_uses_distinct_scaffolds_for_both_classes():
    labels = np.asarray([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    groups = np.arange(10, dtype=np.int64)
    dataset = FakeTrainDataset(labels, groups)
    first = _support_sets(dataset, (0, 1), seed=101)
    second = _support_sets(dataset, (0, 1), seed=101)
    assert len(first[0]) == 10
    assert len(first[1]) == 10
    for task_id in (0, 1):
        values = [float(graph.y.reshape(-1)[task_id]) for graph in first[task_id]]
        assert values.count(1.0) == 5
        assert values.count(0.0) == 5
        assert len({int(graph.domain_id.reshape(-1)[0]) for graph in first[task_id][:5]}) == 5
        assert len({int(graph.domain_id.reshape(-1)[0]) for graph in first[task_id][5:]}) == 5
        assert [
            int(graph.domain_id.reshape(-1)[0]) for graph in first[task_id]
        ] == [
            int(graph.domain_id.reshape(-1)[0]) for graph in second[task_id]
        ]


def test_five_shot_support_rejects_insufficient_distinct_class_scaffolds():
    labels = np.asarray([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    groups = np.asarray([1, 1, 1, 2, 2, 3, 4, 5, 6, 7])
    dataset = FakeTrainDataset(labels, groups)
    with pytest.raises(ValueError, match="ten distinct training scaffolds"):
        _support_sets(dataset, (0,), seed=1)


def test_task_risk_uses_equal_scaffold_weighting():
    sklearn = pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    x_support = np.asarray([[-2.0], [-1.0], [1.0], [2.0]])
    y_support = np.asarray([0, 0, 1, 1])
    estimator = LogisticRegression(solver="liblinear").fit(x_support, y_support)
    query_features = np.asarray([[-2.0], [-1.0], [1.0], [2.0], [2.5]])
    query_labels = np.asarray([[0.0], [0.0], [1.0], [1.0], [1.0]])
    # Scaffold 10 contains three examples, scaffold 20 contains one example.
    query_groups = np.asarray([10, 10, 10, 20, 20])
    risk, natural_risk, ap, observed, clusters, group_losses = _task_risk(
        estimator, query_features, query_labels, query_groups, 0
    )
    assert np.isfinite(risk)
    assert ap == pytest.approx(1.0)
    assert observed == 5
    assert clusters == 2
    assert set(group_losses) == {"positive", "negative"}
    assert set(group_losses["positive"]) == {10, 20}
    assert set(group_losses["negative"]) == {10}
    assert np.isfinite(natural_risk)
    assert risk == pytest.approx(
        0.5 * (
            np.mean(list(group_losses["positive"].values()))
            + np.mean(list(group_losses["negative"].values()))
        )
    )



def test_class_balanced_query_risk_gives_equal_weight_to_positive_and_negative_groups():
    sklearn = pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    estimator = LogisticRegression(solver="liblinear").fit(
        np.asarray([[-2.0], [-1.0], [1.0], [2.0]]),
        np.asarray([0, 0, 1, 1]),
    )
    features = np.asarray([[-2.0], [-1.0], [-0.5], [1.0], [2.0]])
    labels = np.asarray([[0.0], [0.0], [0.0], [1.0], [1.0]])
    groups = np.asarray([10, 10, 20, 30, 30])
    risk, natural, _, _, _, groups_by_class = _task_risk(
        estimator, features, labels, groups, 0
    )
    positive_component = np.mean(list(groups_by_class["positive"].values()))
    negative_component = np.mean(list(groups_by_class["negative"].values()))
    assert risk == pytest.approx(0.5 * (positive_component + negative_component))
    assert risk != pytest.approx(natural)


def test_s1_rid_and_matched_control_have_equal_encoder_parameter_budgets():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.s1_goodpcba_fewshot import _make_model

    metadata = {
        "atom_feature_cardinalities": [5, 6],
        "bond_feature_cardinalities": [4, 5],
    }
    rid_model = _make_model(
        metadata, 3, rid_enabled=True, matched_control=False, hidden_channels=64
    )
    control_model = _make_model(
        metadata, 3, rid_enabled=False, matched_control=True, hidden_channels=64
    )
    assert rid_model.head.in_features == control_model.head.in_features
    assert rid_model.head.in_features == 100
    assert sum(p.numel() for p in rid_model.parameters()) == sum(
        p.numel() for p in control_model.parameters()
    )
    assert rid_model.rid_structural_feature_dim == control_model.rid_structural_feature_dim



def test_s1_learned_relation_arm_matches_low_rank_control_parameter_budget():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.s1_goodpcba_fewshot import _make_model

    metadata = {
        "atom_feature_cardinalities": [5, 6],
        "bond_feature_cardinalities": [4, 5],
    }
    learned = _make_model(
        metadata, 3, rid_enabled=False, learned_relations=True, hidden_channels=64
    )
    control = _make_model(
        metadata, 3, rid_enabled=False, learned_control=True, hidden_channels=64
    )
    assert learned.head.in_features == control.head.in_features == 100
    assert sum(p.numel() for p in learned.parameters()) == sum(
        p.numel() for p in control.parameters()
    )
    assert learned.learned_relation_channels == 8
    assert control.nonrelational_adapter_rank == 4


def test_s1_learned_relation_ablation_feature_dimensions():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from rid.benchmarks.s1_goodpcba_fewshot import _make_model

    metadata = {
        "atom_feature_cardinalities": [5, 6],
        "bond_feature_cardinalities": [4, 5],
    }
    first_order = _make_model(
        metadata, 3, rid_enabled=False, learned_relations=True,
        learned_relation_first_order=True,
        learned_relation_interactions=False, hidden_channels=64,
    )
    interaction_only = _make_model(
        metadata, 3, rid_enabled=False, learned_relations=True,
        learned_relation_first_order=False,
        learned_relation_interactions=True, hidden_channels=64,
    )
    assert first_order.head.in_features == 8
    assert interaction_only.head.in_features == 28
    assert first_order.learned_relation_channels == 8
    assert interaction_only.learned_relation_channels == 8
