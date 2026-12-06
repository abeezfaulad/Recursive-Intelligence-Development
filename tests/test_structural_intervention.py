import pytest

from rid.benchmarks.structural_intervention import (
    Relationship,
    RelationshipOperation,
    StructuralGraph,
    StructuralIntervention,
    apply_intervention,
    reverse_intervention,
)


def sample_graph():
    return StructuralGraph(
        nodes=("a", "b", "c"),
        relationships=(Relationship("a", "b", "bond", 1.0),),
    )


def test_add_remove_update_and_reversibility():
    graph = sample_graph()
    add = Relationship("b", "c", "bond", 0.5)
    changed = Relationship("a", "c", "bond", 0.8)
    intervention = StructuralIntervention("candidate-1", (
        RelationshipOperation("op-1", "add", add),
        RelationshipOperation(
            "op-2", "update", Relationship("a", "b", "bond", 1.0), changed
        ),
    ))
    result = apply_intervention(graph, intervention)
    assert result.added == 1
    assert result.updated == 1
    assert result.removed == 0
    assert result.before_hash == graph.canonical_hash()
    assert result.after_hash == result.graph.canonical_hash()
    assert result.after_hash != result.before_hash
    restored = apply_intervention(result.graph, reverse_intervention(result))
    assert restored.after_hash == graph.canonical_hash()
    assert graph.relationships == (Relationship("a", "b", "bond", 1.0),)


def test_remove_operation_is_reversible():
    graph = sample_graph()
    edge = graph.relationships[0]
    result = apply_intervention(graph, StructuralIntervention(
        "remove-one", (RelationshipOperation("rm", "remove", edge),)
    ))
    assert result.removed == 1
    restored = apply_intervention(result.graph, reverse_intervention(result))
    assert restored.after_hash == graph.canonical_hash()


@pytest.mark.parametrize("bad_edge", [
    Relationship("missing", "b", "bond"),
])
def test_rejects_unknown_endpoints_without_mutating_input(bad_edge):
    graph = sample_graph()
    before = graph.canonical_hash()
    intervention = StructuralIntervention(
        "bad", (RelationshipOperation("add-bad", "add", bad_edge),)
    )
    with pytest.raises(ValueError, match="endpoints"):
        apply_intervention(graph, intervention)
    assert graph.canonical_hash() == before


def test_rejects_duplicate_add_and_missing_remove():
    graph = sample_graph()
    existing = graph.relationships[0]
    with pytest.raises(ValueError, match="existing"):
        apply_intervention(graph, StructuralIntervention(
            "duplicate", (RelationshipOperation("add", "add", existing),)
        ))
    with pytest.raises(ValueError, match="missing"):
        apply_intervention(graph, StructuralIntervention(
            "missing", (RelationshipOperation(
                "remove", "remove", Relationship("b", "c", "bond")
            ),)
        ))


def test_canonical_hash_ignores_input_order():
    first = sample_graph()
    second = StructuralGraph(
        nodes=("c", "b", "a"),
        relationships=(Relationship("a", "b", "bond", 1.0),),
    )
    assert first.canonical_hash() == second.canonical_hash()


def test_operation_and_intervention_validation():
    with pytest.raises(ValueError, match="unique"):
        StructuralGraph(("a", "a"), ())
    with pytest.raises(ValueError, match="update operations"):
        RelationshipOperation("bad", "update", Relationship("a", "b", "r"))
    with pytest.raises(ValueError, match="unique"):
        StructuralIntervention("bad", (
            RelationshipOperation("x", "add", Relationship("a", "b", "r")),
            RelationshipOperation("x", "remove", Relationship("a", "b", "r")),
        ))



def test_candidate_payload_commit_transform_materializes_graph_and_audit():
    import json
    from rid.core.evaluation import Candidate
    from rid.benchmarks.structural_intervention import (
        serialize_structural_graph, structural_graph_commit_transform,
    )

    original = sample_graph()
    state = {"graph": serialize_structural_graph(original)}
    candidate = Candidate(
        "add-bc", "add a relationship",
        payload=json.dumps({"operations": [
            {"operation_id": "add", "action": "add", "source": "b",
             "target": "c", "relation": "bond", "weight": 0.5}
        ]}),
    )
    transform = structural_graph_commit_transform()
    patch = transform(candidate, state)
    assert len(patch["graph"]["relationships"]) == 2
    audit = patch["last_structural_intervention"]
    assert audit["candidate_id"] == "add-bc"
    assert audit["added_relationships"] == 1
    assert audit["before_graph_sha256"] != audit["after_graph_sha256"]
    assert state["graph"] == serialize_structural_graph(original)


def test_candidate_payload_parser_rejects_unknown_fields_and_bad_actions():
    import json
    from rid.core.evaluation import Candidate
    from rid.benchmarks.structural_intervention import intervention_from_candidate

    with pytest.raises(ValueError, match="only an operations array"):
        intervention_from_candidate(Candidate(
            "extra", "extra", payload=json.dumps({"operations": [], "unsafe": True})
        ))
    with pytest.raises(ValueError, match="action must be"):
        intervention_from_candidate(Candidate(
            "bad-action", "bad action", payload=json.dumps({"operations": [
                {"operation_id": "x", "action": "mutate", "source": "a",
                 "target": "b", "relation": "bond"}
            ]})
        ))


def test_structural_graph_commit_transform_rejects_reserved_keys_and_bad_state():
    from rid.benchmarks.structural_intervention import structural_graph_commit_transform

    with pytest.raises(ValueError, match="reserved"):
        structural_graph_commit_transform(graph_key="last_applied_candidate")
    with pytest.raises(ValueError, match="different"):
        structural_graph_commit_transform(graph_key="graph", audit_key="graph")
    transform = structural_graph_commit_transform()
    with pytest.raises(ValueError, match="nodes and relationships"):
        transform(object(), {"graph": {"nodes": ["a"]}})



def test_candidate_payload_parser_rejects_duplicate_json_object_keys():
    from rid.core.evaluation import Candidate
    from rid.benchmarks.structural_intervention import intervention_from_candidate

    payload = (
        '{"operations":[{"operation_id":"x","action":"add","action":"remove",'
        '"source":"a","target":"b","relation":"bond"}]}'
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        intervention_from_candidate(Candidate("duplicate-json", "duplicate", payload=payload))
