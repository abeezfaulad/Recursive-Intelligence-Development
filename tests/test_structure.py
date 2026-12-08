import pytest

from rid import (
    RIDStructure,
    Relationship,
    StructuralIntervention,
    StructuralLearningBridge,
    compute_structural_flis,
)


def test_graph_is_immutable_and_serializable():
    graph = RIDStructure(
        ("a", "b", "c"),
        (Relationship("a", "b", "causes", 0.5),),
    )
    restored = RIDStructure.from_dict(graph.to_dict())
    assert restored == graph
    changed = graph.set_relationship_weight("a", "b", 0.75, "causes")
    assert graph.relationships[0].weight == 0.5
    assert changed.relationships[0].weight == 0.75


def test_graph_rejects_duplicate_nodes_and_unknown_endpoints():
    with pytest.raises(ValueError, match="unique"):
        RIDStructure(("a", "a"))
    with pytest.raises(ValueError, match="endpoints"):
        RIDStructure(("a",), (Relationship("a", "b"),))


def test_graph_transform_exposes_relationship_interaction():
    graph = RIDStructure(
        ("a", "b", "c", "d"),
        (Relationship("a", "b"), Relationship("c", "d")),
    )
    encoded = graph.transform([(2, 3, 5, 7)])
    assert encoded[0] == pytest.approx((2, 3, 5, 7, 6, 35, 210))


def test_graph_transform_can_disable_pairwise_relationship_interactions():
    graph = RIDStructure(
        ("a", "b", "c", "d"),
        (Relationship("a", "b"), Relationship("c", "d")),
    )
    encoded = graph.transform(
        [(2, 3, 5, 7)], include_relationship_interactions=False
    )
    assert encoded[0] == pytest.approx((2, 3, 5, 7, 6, 35))


def test_graph_transform_checks_dimensions_finiteness_and_feature_cap():
    graph = RIDStructure(
        ("a", "b", "c", "d"),
        (Relationship("a", "b"), Relationship("c", "d")),
    )
    with pytest.raises(ValueError, match="one value"):
        graph.transform([(1, 2)])
    with pytest.raises(ValueError, match="finite"):
        graph.transform([(1, 2, float("nan"), 4)])
    with pytest.raises(ValueError, match="exceeds"):
        graph.transform([(1, 2, 3, 4)], max_interaction_features=0)


def test_interventions_add_remove_and_set_weight():
    graph = RIDStructure(("a", "b"))
    rel = Relationship("a", "b", "supports", 0.4)
    added = StructuralIntervention("add-ab", "add", rel).apply(graph)
    assert added.relationships == (rel,)
    weighted = StructuralIntervention(
        "weight-ab", "set_weight", Relationship("a", "b", "supports", 0.9)
    ).apply(added)
    assert weighted.relationships[0].weight == pytest.approx(0.9)
    removed = StructuralIntervention("remove-ab", "remove", rel).apply(weighted)
    assert removed.relationships == ()


def test_bridge_commits_only_after_discovery_and_validation():
    bridge = StructuralLearningBridge(
        RIDStructure(("a", "b")),
        confidence_z=0.0,
        retention_budget=0.1,
    )
    candidate = bridge.register(
        StructuralIntervention("add-ab", "add", Relationship("a", "b"))
    )
    seen = []

    def evaluator(candidate, proposed):
        seen.append((candidate.candidate_id, len(proposed.relationships)))
        return {
            "future_gains": [0.5, 0.6, 0.55],
            "old_task_damages": [0.01, 0.02, 0.01],
        }

    result = bridge.run_validated([candidate], evaluator, evaluator)
    assert result.selected is not None
    assert result.committed_version == 1
    assert len(bridge.current_structure.relationships) == 1
    assert seen == [("add-ab", 1), ("add-ab", 1)]


def test_bridge_does_not_commit_when_fresh_validation_fails():
    bridge = StructuralLearningBridge(
        RIDStructure(("a", "b")),
        confidence_z=0.0,
        retention_budget=0.1,
    )
    candidate = bridge.register(
        StructuralIntervention("add-ab", "add", Relationship("a", "b"))
    )
    discovery = lambda candidate, graph: {
        "future_gains": [0.5, 0.6],
        "old_task_damages": [0.0, 0.0],
    }
    validation = lambda candidate, graph: {
        "future_gains": [-0.2, -0.1],
        "old_task_damages": [0.0, 0.0],
    }
    result = bridge.run_validated([candidate], discovery, validation)
    assert result.selected is None
    assert result.committed_version is None
    assert bridge.current_structure.relationships == ()


def test_bridge_rejects_unregistered_candidates():
    from rid.core.evaluation import Candidate

    bridge = StructuralLearningBridge(RIDStructure(("a", "b")))
    with pytest.raises(ValueError, match="not registered"):
        bridge.run_validated(
            [Candidate("foreign", "foreign")],
            lambda candidate, graph: {},
            lambda candidate, graph: {},
        )


def test_exact_structural_flis_detects_pairwise_synergy_from_same_base():
    base = RIDStructure(("a", "b", "c"))
    interventions = (
        StructuralIntervention("ab", "add", Relationship("a", "b")),
        StructuralIntervention("bc", "add", Relationship("b", "c")),
    )
    seen = []

    def loss(graph):
        keys = {rel.key for rel in graph.relationships}
        seen.append(keys)
        if len(keys) == 2:
            return 5.0
        if len(keys) == 1:
            return 9.8
        return 10.0

    result = compute_structural_flis(base, interventions, loss)
    assert result.interactions[frozenset({"ab", "bc"})] == pytest.approx(4.6)
    assert len(seen) == 4
    assert seen[0] == set()
    assert seen[-1] == {("a", "b", "related"), ("b", "c", "related")}


def test_structural_flis_enforces_exact_evaluation_cap():
    base = RIDStructure(("a", "b"))
    interventions = tuple(
        StructuralIntervention(
            f"edge-{i}", "add",
            Relationship("a", "b", relation_type=f"r-{i}"),
        )
        for i in range(3)
    )
    with pytest.raises(ValueError, match="exceed"):
        compute_structural_flis(
            base, interventions, lambda graph: 1.0, max_interventions=2
        )
